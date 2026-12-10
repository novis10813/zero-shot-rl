"""Stage A conditioning & SVD truncation diagnostics for LoLA + ANFIS on clean Walker.

Two modes:
  - ``--mode conditioning`` (Zero-GPU / CPU-only):
      * Verifies step-0 parity (||ANFIS.compute_z() - z_r||_2) for Walker 4-sensor ANFIS.
      * Computes raw kappa(Z_dict), column-normalized kappa(Z_dict_tilde), and per-task
        tangent-space column-normalized kappa((I - z_hat z_hat^T) Z_dict_tilde).
      * Projects T6.5 clean LoLA (z) and CMA-ES (z) endpoints onto Z_dict left singular
        vectors and computes scale-fixed ||theta*||_2 (at ||u||_2 = sqrt(d_z)).
      * Writes conditioning_summary.json and conditioning_summary.md to --out-dir.
  - ``--mode rollout`` (eval-only, for orchestrator GPU/CPU rollout runs):
      * Evaluates clean Walker rollout returns of truncated-SVD projections z_hat(k) for
        k in {5, 10, 20, 35, 50} (re-projected to sqrt(d_z)-sphere) against a k-dim
        random-subspace control (5 random orthonormal bases).
      * Optionally projects finished LoLA + ANFIS run endpoints (--anfis-runs) onto the
        same SVD basis.
      * Writes rollout_svd_summary.json and rollout_svd_summary.md to --out-dir.

Usage (repo root, CPU-only conditioning):
    PYTHONPATH=. uv run python -m zero_shot_rl.analysis.lola_anfis_stage_a_svd \\
        --mode conditioning \\
        --checkpoint /home/sam/zsrl-artifacts/T4.1.3.1-residual-soft-q/zero-shot-rl-297/660000.pt \\
        --dataset-path /home/sam/zsrl-datasets/walker/rnd/dataset.npz \\
        --out-dir artifacts/lola-anfis-diagnosis/stage_a_conditioning
"""

import copy
import json
import math
from argparse import ArgumentParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from zero_shot_rl.agents.base import load_agent
from zero_shot_rl.envs.sensors import DOMAIN_TASKS
from zero_shot_rl.adapt.common import evaluate_zs
from zero_shot_rl.adapt.latents import DirectZLatent, load_latent_checkpoint
from zero_shot_rl.data.reference import collect_reference_set
from zero_shot_rl.inference.metrics import iqm
from zero_shot_rl.latent.anfis_setup import load_anfis_config, resolve_anfis_sensors, warmstart_anfis
from zero_shot_rl.latent.anfis import ANFIS, fit_consequent_to_z, rule_basis, weighted_z
from zero_shot_rl.provenance import no_clobber

DEFAULT_KS: Tuple[int, ...] = (5, 10, 20, 35, 50)
DEFAULT_T65_ROOT = Path("artifacts/T6.5-more-env/dicos-zsrl-t65/runs")
DEFAULT_ANFIS_CONFIG = Path("configs/anfis/walker.yaml")


def _sphere_project_np(z: np.ndarray) -> np.ndarray:
    z_vec = np.asarray(z, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(z_vec))
    if norm <= 0.0:
        return z_vec
    return z_vec * (math.sqrt(z_vec.shape[0]) / norm)


def spectrum_stats(sigma: np.ndarray, tol: float = 1e-3) -> Dict[str, float]:
    """Numerical rank, entropy effective rank, and condition number from singular values."""
    s = np.asarray(sigma, dtype=np.float64)
    p = s / max(float(s.sum()), 1e-30)
    p = p[p > 0]
    return {
        "numeric_rank": int((s > tol * s[0]).sum()) if s.size > 0 else 0,
        "effective_rank": float(np.exp(-(p * np.log(p)).sum())) if p.size > 0 else 0.0,
        "condition_number": float(s[0] / s[-1]) if (s.size > 0 and s[-1] > 0) else float("inf"),
        "sigma_max": float(s[0]) if s.size > 0 else 0.0,
        "sigma_min": float(s[-1]) if s.size > 0 else 0.0,
    }


def column_normalize(mat: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize nonzero columns of ``mat`` to unit L2 norm."""
    m = np.asarray(mat, dtype=np.float64)
    norms = np.linalg.norm(m, axis=0)
    keep = norms > eps
    return m[:, keep] / norms[keep]


def tangent_project_matrix(mat: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Project columns of ``mat`` onto the tangent space orthogonal to ``z``: (I - z_hat z_hat^T) M."""
    m = np.asarray(mat, dtype=np.float64)
    z_hat = np.asarray(z, dtype=np.float64).reshape(-1)
    z_hat = z_hat / max(float(np.linalg.norm(z_hat)), 1e-30)
    return m - np.outer(z_hat, z_hat @ m)


def conditioning_stats(
    z_dict: np.ndarray,
    z_tasks: Dict[str, np.ndarray],
    tol: float = 1e-3,
    ks: Sequence[int] = DEFAULT_KS,
) -> Dict[str, Any]:
    """Compute raw, column-normalized, and tangent-space column-normalized conditioning of Z_dict."""
    z_mat = np.asarray(z_dict, dtype=np.float64)
    d_z = int(z_mat.shape[0])

    u_raw, s_raw, _ = np.linalg.svd(z_mat, full_matrices=False)
    total_var = float(np.sum(s_raw**2))
    var_fracs = {
        str(k): float(np.sum(s_raw[: min(k, len(s_raw))] ** 2) / max(total_var, 1e-30))
        for k in ks
    }

    z_col = column_normalize(z_mat)
    s_col = np.linalg.svd(z_col, compute_uv=False)

    tangent_by_task: Dict[str, Dict[str, float]] = {}
    for task, z_r in z_tasks.items():
        m_tan = tangent_project_matrix(z_col, z_r)
        s_tan = np.linalg.svd(m_tan, compute_uv=False)
        # Tangent space of S^{d_z-1} has dimension d_z - 1; the d_z-th singular value is identically 0.
        s_tan_eff = s_tan[: d_z - 1]
        tangent_by_task[task] = {
            **spectrum_stats(s_tan_eff, tol=tol),
            "sigma_null": float(s_tan[-1]) if len(s_tan) >= d_z else 0.0,
        }

    return {
        "shape": [int(z_mat.shape[0]), int(z_mat.shape[1])],
        "raw": {
            **spectrum_stats(s_raw, tol=tol),
            "variance_frac_by_k": var_fracs,
            "singular_values": [float(v) for v in s_raw],
        },
        "column_normalized": {
            **spectrum_stats(s_col, tol=tol),
            "num_nonzero_cols": int(z_col.shape[1]),
            "singular_values": [float(v) for v in s_col],
        },
        "tangent_column_normalized": tangent_by_task,
        "_u_raw": u_raw,
    }


def project_onto_svd_basis(z: np.ndarray, u_basis: np.ndarray, ks: Sequence[int]) -> Dict[int, float]:
    """Fraction of squared L2 energy of ``z`` captured by the top-k columns of ``u_basis``."""
    z_vec = np.asarray(z, dtype=np.float64).reshape(-1)
    denom = float(np.dot(z_vec, z_vec))
    if denom <= 1e-30:
        return {int(k): float("nan") for k in ks}
    coeffs = u_basis.T @ z_vec
    cum = np.cumsum(coeffs**2)
    out: Dict[int, float] = {}
    for k in ks:
        idx = min(int(k), len(cum)) - 1
        out[int(k)] = float(cum[idx] / denom) if idx >= 0 else 0.0
    return out


def truncated_svd_z(z: np.ndarray, u_basis: np.ndarray, k: int) -> np.ndarray:
    """Project ``z`` onto the top-k columns of ``u_basis`` and re-project to the sqrt(d_z)-sphere."""
    z_vec = np.asarray(z, dtype=np.float64).reshape(-1)
    u_k = u_basis[:, : min(int(k), u_basis.shape[1])]
    proj = u_k @ (u_k.T @ z_vec)
    return _sphere_project_np(proj)


def random_subspace_zs(z: np.ndarray, k: int, num_bases: int = 5, seed: int = 0) -> List[np.ndarray]:
    """Project ``z`` onto ``num_bases`` random k-dim orthonormal subspaces, re-projected to sqrt(d_z)-sphere."""
    z_vec = np.asarray(z, dtype=np.float64).reshape(-1)
    d_z = z_vec.shape[0]
    k_eff = min(int(k), d_z)
    rng = np.random.default_rng(int(seed))
    results: List[np.ndarray] = []
    for _ in range(int(num_bases)):
        if k_eff == d_z:
            results.append(_sphere_project_np(z_vec))
            continue
        g = rng.standard_normal((d_z, k_eff))
        q, _ = np.linalg.qr(g, mode="reduced")
        proj = q @ (q.T @ z_vec)
        results.append(_sphere_project_np(proj))
    return results


def scale_fixed_theta_norm(z_dict: np.ndarray, z: np.ndarray) -> Dict[str, float]:
    """Compute minimum-norm LS consequent ||theta*||_2 scaled so ||Z_dict theta*||_2 = sqrt(d_z)."""
    z_mat = np.asarray(z_dict, dtype=np.float64)
    z_sphere = _sphere_project_np(z)
    d_z = z_sphere.shape[0]
    theta, *_ = np.linalg.lstsq(z_mat, z_sphere, rcond=None)
    u = z_mat @ theta
    u_norm = float(np.linalg.norm(u))
    if u_norm > 0.0:
        scale = math.sqrt(d_z) / u_norm
        theta = theta * scale
        u = u * scale
        u_norm = math.sqrt(d_z)
    res = float(np.linalg.norm(u - z_sphere) / max(float(np.linalg.norm(z_sphere)), 1e-12))
    return {
        "theta_norm": float(np.linalg.norm(theta)),
        "u_norm": u_norm,
        "ls_residual": res,
    }


def discover_t65_runs(
    t65_root: Path, methods: Sequence[str] = ("lola", "cmaes")
) -> Dict[str, List[Path]]:
    """Discover T6.5 clean Walker Direct-Z run directories containing ``models/``."""
    found: Dict[str, List[Path]] = {m: [] for m in methods}
    if not t65_root.exists():
        return found
    for method in methods:
        prefix = f"{method}_z_walker_clean_ft"
        candidates = sorted(p for p in t65_root.glob(f"{prefix}*") if p.is_dir())
        for cand in candidates:
            nested = cand / "out" / cand.name
            if (nested / "models").is_dir():
                found[method].append(nested)
            elif (cand / "models").is_dir():
                found[method].append(cand)
    return found


def extract_checkpoint_z(
    ckpt_path: Path,
    features: Optional[torch.Tensor] = None,
    backward_repr: Optional[torch.Tensor] = None,
    device: torch.device = torch.device("cpu"),
) -> np.ndarray:
    """Extract latent vector z [d_z] (float64 numpy) from a DirectZLatent or ANFIS checkpoint."""
    loaded, meta = load_latent_checkpoint(ckpt_path, device=device)
    if isinstance(loaded, DirectZLatent):
        with torch.no_grad():
            return loaded.compute_z().detach().double().cpu().numpy()
    if "z" in meta and meta["z"] is not None:
        return meta["z"].detach().double().cpu().numpy().reshape(-1)
    if isinstance(loaded, ANFIS) and features is not None and backward_repr is not None:
        with torch.no_grad():
            return weighted_z(loaded(features), backward_repr).detach().double().cpu().numpy()
    raise ValueError(f"Could not extract latent z from {ckpt_path}")


def _write_text(path: Path, content: str, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite:
        path.write_text(content)
    else:
        with no_clobber(path) as tmp:
            tmp.write_text(content)


def _format_conditioning_md(summary: Dict[str, Any]) -> str:
    cond = summary["conditioning"]
    ks = summary["ks"]
    lines: List[str] = [
        "# Stage A: Conditioning & SVD Projection Summary (Walker 4-Sensor ANFIS)",
        "",
        "## 1. Z_dict Conditioning",
        "",
        f"- Shape: `{cond['shape'][0]} x {cond['shape'][1]}`",
        f"- Raw $\kappa(\mathbf{{Z}}_{{\text{{dict}}}})$: **{cond['raw']['condition_number']:.2f}** "
        f"(rank={cond['raw']['numeric_rank']}, eff_rank={cond['raw']['effective_rank']:.2f})",
        f"- Column-normalized $\kappa(\tilde{{\mathbf{{Z}}}}_{{\text{{dict}}}})$: "
        f"**{cond['column_normalized']['condition_number']:.2f}** "
        f"(rank={cond['column_normalized']['numeric_rank']}, "
        f"eff_rank={cond['column_normalized']['effective_rank']:.2f})",
        "",
        "### Tangent-Space Column-Normalized Conditioning & Step-0 Parity",
        "",
        "| Task | Tangent $\kappa$ | Tangent $\sigma_{\min}$ | LS $\|z - z_r\|_2$ | "
        "WS $\|z - z_r\|_2$ | WS $\cos(z, z_r)$ | Scale-fixed $\|\theta_r\|_2$ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task, tstat in cond["tangent_column_normalized"].items():
        pstat = summary["step0_parity"][task]
        ws_err = f"{pstat['warmstart_z_err']:.4e}" if "warmstart_z_err" in pstat else "—"
        ws_cos = f"{pstat['warmstart_cos']:.6f}" if "warmstart_cos" in pstat else "—"
        lines.append(
            f"| `{task}` | {tstat['condition_number']:.2f} | {tstat['sigma_min']:.4e} | "
            f"{pstat['ls_z_err']:.3e} | {ws_err} | {ws_cos} | {pstat['theta_norm']:.2f} |"
        )

    lines.extend(["", "## 2. T6.5 Clean Endpoint Projections onto Z_dict SVD Basis", ""])
    k_headers = " | ".join(f"E(z*, k={k})" for k in ks)
    dk_headers = " | ".join(f"E(dz, k={k})" for k in ks)
    lines.append(f"| Method | Task | Seeds | Scale-fixed $\|\theta^*\|_2$ | {k_headers} | {dk_headers} |")
    lines.append("|---|---|---:|---:|" + "---:|" * (2 * len(ks)))
    for method, by_task in summary["t65_projections"].items():
        for task, stats in by_task.items():
            if stats["num_seeds"] == 0:
                continue
            ez = " | ".join(f"{stats['energy_z_mean'][str(k)]:.3f}" for k in ks)
            edz = " | ".join(f"{stats['energy_dz_mean'][str(k)]:.3f}" for k in ks)
            lines.append(
                f"| `{method}` | `{task}` | {stats['num_seeds']} | "
                f"{stats['theta_norm_mean']:.2f} ± {stats['theta_norm_std']:.2f} | {ez} | {edz} |"
            )
    lines.append("")
    return "\n".join(lines)


def _format_rollout_md(summary: Dict[str, Any]) -> str:
    ks = summary["ks"]
    lines: List[str] = [
        "# Stage A: SVD Truncation Rollout Summary (Clean Walker)",
        "",
        "| Method | Task | Baseline $z_r$ | "
        + " | ".join(f"SVD k={k}" for k in ks)
        + " | "
        + " | ".join(f"Rand k={k}" for k in ks)
        + " |",
        "|---|---|---:|" + "---:|" * (2 * len(ks)),
    ]
    for method, by_task in summary["rollouts"].items():
        for task, stats in by_task.items():
            base = summary["baseline_zr_iqm"][task]
            svd_cols = " | ".join(f"{stats['svd_iqm_mean'][str(k)]:.1f}" for k in ks)
            rnd_cols = " | ".join(f"{stats['rand_iqm_mean'][str(k)]:.1f}" for k in ks)
            lines.append(f"| `{method}` | `{task}` | {base:.1f} | {svd_cols} | {rnd_cols} |")

    if summary.get("anfis_projections"):
        lines.extend(["", "## Finished ANFIS Endpoint Projections", ""])
        lines.append(
            "| Run | Task | Scale-fixed $\|\theta^*\|_2$ | "
            + " | ".join(f"E(z, k={k})" for k in ks)
            + " |"
        )
        lines.append("|---|---|---:|" + "---:|" * len(ks))
        for run_name, by_task in summary["anfis_projections"].items():
            for task, pstat in by_task.items():
                ez = " | ".join(f"{pstat['energy_z'][str(k)]:.3f}" for k in ks)
                lines.append(f"| `{run_name}` | `{task}` | {pstat['theta_norm']:.2f} | {ez} |")
    lines.append("")
    return "\n".join(lines)


def _build_walker_context(
    args, device: torch.device
) -> Tuple[Any, ANFIS, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], Dict[str, Any], Dict[str, torch.Tensor], np.ndarray]:
    anfis_cfg = load_anfis_config(args.anfis_config)
    domain, _, sensor_names = resolve_anfis_sensors(anfis_cfg)
    tasks = list(args.tasks) if args.tasks else list(DOMAIN_TASKS[domain])

    observations, features, rewards, reward_fns = collect_reference_set(
        dataset_path=Path(args.dataset_path),
        domain=domain,
        sensor_names=sensor_names,
        tasks=tasks,
        dataset_transitions=int(args.dataset_transitions),
        z_inference_steps=int(args.z_inference_steps),
        seed=int(args.reference_seed),
        discount=float(args.discount),
        device=device,
    )
    agent = load_agent(Path(args.checkpoint), device)
    agent.eval()
    with torch.no_grad():
        backward_repr = agent.FB.backward_representation(observations).detach()
    z_tasks = {task: weighted_z(rewards[task], backward_repr).detach() for task in tasks}

    model = ANFIS.from_config(anfis_cfg, out_dim=1).to(device)
    model.init_from_data(features, seed=int(args.anfis_init_seed))
    psi = rule_basis(model, features)
    z_dict = (backward_repr.T.double() @ psi.double() / float(features.shape[0])).cpu().numpy()
    return agent, model, features, backward_repr, rewards, reward_fns, z_tasks, z_dict


def run_conditioning_mode(args) -> None:
    device = torch.device(args.device or "cpu")
    _, model, features, backward_repr, rewards, _, z_tasks, z_dict = _build_walker_context(args, device)
    tasks = list(z_tasks.keys())
    ks = [int(k) for k in args.ks]

    z_tasks_np = {t: z.double().cpu().numpy() for t, z in z_tasks.items()}
    cond = conditioning_stats(z_dict, z_tasks_np, tol=float(args.tol), ks=ks)
    u_raw = cond.pop("_u_raw")

    step0_parity: Dict[str, Dict[str, float]] = {}
    for task in tasks:
        m_ls = copy.deepcopy(model)
        fit_info = fit_consequent_to_z(m_ls, features, backward_repr, z_tasks[task])
        entry: Dict[str, float] = {
            "ls_z_err": fit_info["z_err"],
            "ls_cos": fit_info["warmstart_cos"],
            "ls_residual": fit_info["ls_residual"],
            "u_norm": fit_info["u_norm"],
            "theta_norm": fit_info["theta_norm"],
        }
        if args.check_warmstart:
            torch.manual_seed(int(args.anfis_init_seed))
            m_ws = copy.deepcopy(model)
            ws_info = warmstart_anfis(
                m_ws,
                features,
                rewards[task],
                backward_repr,
                z_tasks[task],
                steps=500,
                lr=1e-2,
            )
            with torch.no_grad():
                z_ws = weighted_z(m_ws(features), backward_repr)
                ws_z_err = float((z_ws - z_tasks[task]).norm().item())
            entry["warmstart_z_err"] = ws_z_err
            entry["warmstart_cos"] = float(ws_info["warmstart_cos"])
            entry["warmstart_mse"] = float(ws_info["warmstart_mse"])
        step0_parity[task] = entry

    t65_runs = discover_t65_runs(Path(args.t65_root))
    t65_projections: Dict[str, Dict[str, Any]] = {}
    for method, run_dirs in t65_runs.items():
        if args.max_seeds is not None:
            run_dirs = run_dirs[: int(args.max_seeds)]
        t65_projections[method] = {}
        for task in tasks:
            per_seed: List[Dict[str, Any]] = []
            for rdir in run_dirs:
                ckpt = rdir / "models" / f"{task}_{args.ckpt_tag}.pt"
                if not ckpt.exists():
                    continue
                z_star = extract_checkpoint_z(ckpt, device=device)
                dz = z_star - z_tasks_np[task]
                ez = project_onto_svd_basis(z_star, u_raw, ks)
                edz = project_onto_svd_basis(dz, u_raw, ks)
                tnorm = scale_fixed_theta_norm(z_dict, z_star)
                per_seed.append({
                    "run": rdir.name,
                    "ckpt": str(ckpt),
                    "theta_norm": tnorm["theta_norm"],
                    "ls_residual": tnorm["ls_residual"],
                    "cos_to_zr": float(
                        np.dot(z_star, z_tasks_np[task])
                        / max(float(np.linalg.norm(z_star) * np.linalg.norm(z_tasks_np[task])), 1e-30)
                    ),
                    "energy_z": {str(k): ez[k] for k in ks},
                    "energy_dz": {str(k): edz[k] for k in ks},
                })
            if per_seed:
                t_norms = [r["theta_norm"] for r in per_seed]
                t65_projections[method][task] = {
                    "num_seeds": len(per_seed),
                    "theta_norm_mean": float(np.mean(t_norms)),
                    "theta_norm_std": float(np.std(t_norms)),
                    "energy_z_mean": {
                        str(k): float(np.mean([r["energy_z"][str(k)] for r in per_seed])) for k in ks
                    },
                    "energy_dz_mean": {
                        str(k): float(np.mean([r["energy_dz"][str(k)] for r in per_seed])) for k in ks
                    },
                    "per_seed": per_seed,
                }
            else:
                t65_projections[method][task] = {"num_seeds": 0, "per_seed": []}

    summary: Dict[str, Any] = {
        "mode": "conditioning",
        "anfis_config": str(args.anfis_config),
        "checkpoint": str(args.checkpoint),
        "dataset_path": str(args.dataset_path),
        "t65_root": str(args.t65_root),
        "ckpt_tag": args.ckpt_tag,
        "ks": ks,
        "conditioning": cond,
        "step0_parity": step0_parity,
        "t65_projections": t65_projections,
    }
    out_dir = Path(args.out_dir)
    _write_text(out_dir / "conditioning_summary.json", json.dumps(summary, indent=2), args.overwrite)
    _write_text(out_dir / "conditioning_summary.md", _format_conditioning_md(summary), args.overwrite)
    print(f"Wrote conditioning summary to {out_dir}", flush=True)


def run_rollout_mode(args) -> None:
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    agent, _, features, backward_repr, _, reward_fns, z_tasks, z_dict = _build_walker_context(args, device)
    tasks = list(z_tasks.keys())
    ks = [int(k) for k in args.ks]
    u_raw, _, _ = np.linalg.svd(z_dict, full_matrices=False)

    eval_seeds = [int(args.eval_seed_start) + i for i in range(int(args.eval_episodes))]
    baseline_zr_iqm: Dict[str, float] = {}
    for task in tasks:
        rets = evaluate_zs(agent, z_tasks[task].unsqueeze(0), eval_seeds, reward_fns[task], domain="walker")[0]
        baseline_zr_iqm[task] = float(iqm(rets))
        print(f"[{task}] baseline z_r IQM={baseline_zr_iqm[task]:.1f}", flush=True)

    t65_runs = discover_t65_runs(Path(args.t65_root))
    rollouts: Dict[str, Dict[str, Any]] = {}
    for method, run_dirs in t65_runs.items():
        if args.max_seeds is not None:
            run_dirs = run_dirs[: int(args.max_seeds)]
        rollouts[method] = {}
        for task in tasks:
            svd_by_k: Dict[str, List[float]] = {str(k): [] for k in ks}
            rand_by_k: Dict[str, List[float]] = {str(k): [] for k in ks}
            for s_idx, rdir in enumerate(run_dirs):
                ckpt = rdir / "models" / f"{task}_{args.ckpt_tag}.pt"
                if not ckpt.exists():
                    continue
                z_star = extract_checkpoint_z(ckpt, device=device)
                z_list: List[np.ndarray] = []
                tags: List[Tuple[str, int]] = []
                for k in ks:
                    z_list.append(truncated_svd_z(z_star, u_raw, k))
                    tags.append(("svd", k))
                    r_zs = random_subspace_zs(
                        z_star,
                        k,
                        num_bases=int(args.num_random_bases),
                        seed=int(args.random_seed) + s_idx * 1000 + k,
                    )
                    for rz in r_zs:
                        z_list.append(rz)
                        tags.append(("rand", k))

                z_batch = torch.as_tensor(np.stack(z_list, axis=0), dtype=torch.float32, device=device)
                ret_mat = evaluate_zs(agent, z_batch, eval_seeds, reward_fns[task], domain="walker")
                per_k_rand: Dict[int, List[float]] = {k: [] for k in ks}
                for row_idx, (kind, k) in enumerate(tags):
                    score = float(iqm(ret_mat[row_idx]))
                    if kind == "svd":
                        svd_by_k[str(k)].append(score)
                    else:
                        per_k_rand[k].append(score)
                for k in ks:
                    rand_by_k[str(k)].append(float(np.mean(per_k_rand[k])))
                print(
                    f"[{method}/{task}] {rdir.name} done  "
                    + "  ".join(f"k={k}:{svd_by_k[str(k)][-1]:.1f}" for k in ks),
                    flush=True,
                )

            rollouts[method][task] = {
                "num_seeds": len(svd_by_k[str(ks[0])]),
                "svd_iqm_mean": {str(k): float(np.mean(v)) if v else float("nan") for k, v in svd_by_k.items()},
                "svd_iqm_per_seed": svd_by_k,
                "rand_iqm_mean": {str(k): float(np.mean(v)) if v else float("nan") for k, v in rand_by_k.items()},
                "rand_iqm_per_seed": rand_by_k,
            }

    anfis_projections: Dict[str, Dict[str, Any]] = {}
    for run_str in args.anfis_runs or []:
        rdir = Path(run_str)
        anfis_projections[rdir.name] = {}
        for task in tasks:
            ckpt = rdir / "models" / f"{task}_{args.ckpt_tag}.pt"
            if not ckpt.exists():
                continue
            z_end = extract_checkpoint_z(ckpt, features=features, backward_repr=backward_repr, device=device)
            ez = project_onto_svd_basis(z_end, u_raw, ks)
            tnorm = scale_fixed_theta_norm(z_dict, z_end)
            anfis_projections[rdir.name][task] = {
                "ckpt": str(ckpt),
                "theta_norm": tnorm["theta_norm"],
                "ls_residual": tnorm["ls_residual"],
                "energy_z": {str(k): ez[k] for k in ks},
            }

    summary: Dict[str, Any] = {
        "mode": "rollout",
        "anfis_config": str(args.anfis_config),
        "checkpoint": str(args.checkpoint),
        "dataset_path": str(args.dataset_path),
        "t65_root": str(args.t65_root),
        "ckpt_tag": args.ckpt_tag,
        "eval_seed_start": int(args.eval_seed_start),
        "eval_episodes": int(args.eval_episodes),
        "num_random_bases": int(args.num_random_bases),
        "ks": ks,
        "baseline_zr_iqm": baseline_zr_iqm,
        "rollouts": rollouts,
        "anfis_projections": anfis_projections,
    }
    out_dir = Path(args.out_dir)
    _write_text(out_dir / "rollout_svd_summary.json", json.dumps(summary, indent=2), args.overwrite)
    _write_text(out_dir / "rollout_svd_summary.md", _format_rollout_md(summary), args.overwrite)
    print(f"Wrote rollout summary to {out_dir}", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = ArgumentParser(description="Stage A conditioning & SVD truncation diagnostics for LoLA + ANFIS")
    parser.add_argument("--mode", choices=["conditioning", "rollout"], required=True)
    parser.add_argument("--checkpoint", type=str, required=True, help="Frozen FB checkpoint (.pt)")
    parser.add_argument("--dataset-path", "--dataset_path", dest="dataset_path", type=str, required=True)
    parser.add_argument(
        "--anfis-config", "--anfis_config", dest="anfis_config", type=str, default=str(DEFAULT_ANFIS_CONFIG)
    )
    parser.add_argument("--out-dir", "--out_dir", dest="out_dir", type=str, required=True)
    parser.add_argument("--t65-root", type=str, default=str(DEFAULT_T65_ROOT))
    parser.add_argument("--ckpt-tag", choices=["best", "final"], default="best")
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--ks", nargs="+", type=int, default=list(DEFAULT_KS))
    parser.add_argument("--max-seeds", type=int, default=None)
    parser.add_argument("--dataset-transitions", type=int, default=100000)
    parser.add_argument("--z-inference-steps", type=int, default=10000)
    parser.add_argument("--reference-seed", type=int, default=42)
    parser.add_argument("--anfis-init-seed", type=int, default=0)
    parser.add_argument("--discount", type=float, default=0.98)
    parser.add_argument("--tol", type=float, default=1e-3)
    parser.add_argument("--no-check-warmstart", dest="check_warmstart", action="store_false", default=True)
    parser.add_argument("--eval-seed-start", type=int, default=25)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--num-random-bases", type=int, default=5)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--anfis-runs", nargs="*", default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    if args.mode == "conditioning":
        run_conditioning_mode(args)
    else:
        run_rollout_mode(args)


if __name__ == "__main__":
    main()
