"""Pre-registered interpretability evaluation for LoLA + ANFIS runs.

Computes the four pre-registered interpretability metrics from
``docs/lola-anfis-diagnosis/lola-anfis-plan.md`` on a frozen reference dataset
(e.g., 100k Walker RND transitions):

  1. ``implied_reward_r2`` (and ``pearson_r2`` / ``pearson_r``):
     Optimal affine-fit R^2 and Pearson r^2 between ANFIS output r_phi(s) and
     true task reward r_true(s) on the reference set.
  2. ``theta_norm_fixed_u``:
     Scale-fixed consequent norm ||theta||_2 * (sqrt(d_z) / ||u||_2), where
     u = (r_phi^T B) / N (invariant to positive scaling of r_phi).
  3. ``top5_rule_conc``:
     Fraction of total Delta-z attribution in the top-5 rules:
     sum_{k in top-5} c_k / sum_k c_k, where
     c_k = || E_rho[ w_bar_k(s) (r_k(s) - r_{k,init}(s)) B(s) ] ||_2.
  4. ``sensor_smoothness``:
     E_rho[ || grad_s r_hat_phi(s) ||_2 ], where r_hat_phi(s) is zero-mean,
     unit-std normalized on rho (invariant to positive scaling of r_phi).

Usage (repo root):
    PYTHONPATH=. uv run python -m zero_shot_rl.analysis.lola_anfis_interpretability \
        --anfis-runs path/to/run_a path/to/run_b \
        --checkpoint /home/sam/zsrl-artifacts/T4.1.3.1-residual-soft-q/zero-shot-rl-297/660000.pt \
        --dataset-path /home/sam/zsrl-datasets/walker/rnd/dataset.npz \
        --out-dir artifacts/lola-anfis-diagnosis/stage_b_interpretability
"""

import json
import math
from argparse import ArgumentParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from zero_shot_rl.agents.base import load_agent
from zero_shot_rl.envs.sensors import DOMAIN_TASKS
from zero_shot_rl.data.reference import collect_reference_set
from zero_shot_rl.latent.anfis_setup import load_anfis_config, resolve_anfis_sensors, warmstart_anfis
from zero_shot_rl.latent.anfis import ANFIS, get_consequent_theta, load_anfis, weighted_z
from zero_shot_rl.provenance import no_clobber

DEFAULT_ANFIS_CONFIG = Path("configs/anfis/walker.yaml")


def _consequent_norm(model: ANFIS) -> float:
    """Return L2 norm of linear consequent parameters (falls back to all consequent params)."""
    try:
        theta = get_consequent_theta(model).detach().to(dtype=torch.float64)
        return float(theta.norm().item())
    except ValueError:
        sq = sum(float(p.detach().to(dtype=torch.float64).pow(2).sum().item()) for p in model.consequent.parameters())
        return float(math.sqrt(sq))


def _affine_and_pearson_r2(r_pred: np.ndarray, r_true: np.ndarray) -> Tuple[float, float, float]:
    """Compute (affine_r2, pearson_r2, pearson_r) in float64."""
    x = np.asarray(r_pred, dtype=np.float64).reshape(-1)
    y = np.asarray(r_true, dtype=np.float64).reshape(-1)
    if x.shape != y.shape or x.size == 0:
        raise ValueError(f"Mismatched or empty reward arrays: {x.shape} vs {y.shape}")

    x_c = x - float(np.mean(x))
    y_c = y - float(np.mean(y))
    x_ss = float(np.dot(x_c, x_c))
    y_ss = float(np.dot(y_c, y_c))
    if y_ss <= 1e-24:
        return float("nan"), float("nan"), float("nan")
    if x_ss <= 1e-24:
        return 0.0, 0.0, 0.0

    xy = float(np.dot(x_c, y_c))
    pearson_r = xy / math.sqrt(x_ss * y_ss)
    pearson_r = max(-1.0, min(1.0, pearson_r))
    pearson_r2 = pearson_r * pearson_r

    slope = xy / x_ss
    intercept = float(np.mean(y)) - slope * float(np.mean(x))
    y_hat = slope * x + intercept
    sse = float(np.sum((y - y_hat) ** 2))
    affine_r2 = 1.0 - sse / y_ss
    return float(affine_r2), float(pearson_r2), float(pearson_r)


def compute_interpretability_metrics(
    model: ANFIS,
    features: torch.Tensor,
    backward_repr: torch.Tensor,
    target_rewards: torch.Tensor,
    warmstart_model: Optional[ANFIS] = None,
    *,
    top_k: int = 5,
    grad_batch_size: int = 8192,
) -> Dict[str, Any]:
    """Compute the four pre-registered interpretability metrics on a reference batch.

    Args:
        model: Trained ``ANFIS`` model with ``out_dim == 1``.
        features: Sensor features ``[N, in_dim]`` on ``rho``.
        backward_repr: Frozen FB backward representations ``B(s) [N, d_z]`` on ``rho``.
        target_rewards: True task rewards ``r_true(s) [N]`` or ``[N, 1]`` on ``rho``.
        warmstart_model: Optional warm-start ``ANFIS`` baseline for ``top5_rule_conc``.
            If ``None``, compares rule outputs against a zero baseline (``r_{k,init} = 0``).
        top_k: Number of top rules for concentration metric (default: 5).
        grad_batch_size: Chunk size for ``grad_s r_phi(s)`` evaluation.

    Returns:
        Dict with ``implied_reward_r2``, ``pearson_r2``, ``pearson_r``,
        ``theta_norm_fixed_u``, ``theta_norm_raw``, ``u_norm``,
        ``top5_rule_conc``, ``top5_rule_indices``, ``sensor_smoothness``, and ``cos_to_zr``.
    """
    model.eval()
    n_samples = int(features.shape[0])
    d_z = int(backward_repr.shape[1])

    with torch.no_grad():
        xn = model.normalize(features)
        w_bar = model._weights_from_normalised(xn)  # [N, R]
        rule_outputs = model.consequent(xn).squeeze(-1)  # [N, R]
        r_pred = model(features).reshape(-1)  # [N]

        r_pred_np = r_pred.detach().to(device="cpu", dtype=torch.float64).numpy()
        r_true_np = target_rewards.detach().to(device="cpu", dtype=torch.float64).reshape(-1).numpy()
        affine_r2, pearson_r2, pearson_r = _affine_and_pearson_r2(r_pred_np, r_true_np)

        b_64 = backward_repr.detach().to(dtype=torch.float64)
        u_vec = (r_pred.detach().to(dtype=torch.float64).unsqueeze(0) @ b_64) / float(n_samples)
        u_norm = float(u_vec.norm().item())
        theta_norm_raw = _consequent_norm(model)
        if u_norm > 1e-12:
            theta_norm_fixed_u = theta_norm_raw * (math.sqrt(d_z) / u_norm)
        else:
            theta_norm_fixed_u = float("nan")

        if warmstart_model is not None:
            warmstart_model.eval()
            xn_init = warmstart_model.normalize(features)
            r_k_init = warmstart_model.consequent(xn_init).squeeze(-1)
            delta_r_k = rule_outputs - r_k_init
        else:
            delta_r_k = rule_outputs

        weighted_delta = (w_bar * delta_r_k).to(dtype=torch.float64)  # [N, R]
        contrib = (weighted_delta.T @ b_64) / float(n_samples)  # [R, d_z]
        c_k = contrib.norm(dim=1)  # [R]
        total_c = float(c_k.sum().item())
        k_eff = min(int(top_k), int(c_k.numel()))
        if total_c > 1e-12 and k_eff > 0:
            top_vals, top_idx = torch.topk(c_k, k=k_eff)
            top5_rule_conc = float(top_vals.sum().item() / total_c)
            top5_rule_indices = [int(i) for i in top_idx.tolist()]
        else:
            top5_rule_conc = 0.0
            top5_rule_indices = []

        z_model = weighted_z(r_pred, backward_repr)
        z_true = weighted_z(target_rewards.reshape(-1), backward_repr)
        cos_to_zr = float(F.cosine_similarity(z_model.unsqueeze(0), z_true.unsqueeze(0)).item())

        r_std = float(r_pred.detach().to(dtype=torch.float64).std(unbiased=False).item())

    if r_std <= 1e-12:
        sensor_smoothness = 0.0
    else:
        grad_norm_sum = 0.0
        bs = max(1, int(grad_batch_size))
        for start in range(0, n_samples, bs):
            x_chunk = features[start : start + bs].detach().clone().requires_grad_(True)
            y_chunk = model(x_chunk).reshape(-1)
            (g_chunk,) = torch.autograd.grad(y_chunk.sum(), x_chunk, create_graph=False)
            grad_norm_sum += float(g_chunk.detach().to(dtype=torch.float64).norm(dim=-1).sum().item())
        sensor_smoothness = (grad_norm_sum / float(n_samples)) / r_std

    return {
        "implied_reward_r2": affine_r2,
        "pearson_r2": pearson_r2,
        "pearson_r": pearson_r,
        "theta_norm_fixed_u": float(theta_norm_fixed_u),
        "theta_norm_raw": float(theta_norm_raw),
        "u_norm": float(u_norm),
        "top5_rule_conc": float(top5_rule_conc),
        "top5_rule_indices": top5_rule_indices,
        "sensor_smoothness": float(sensor_smoothness),
        "cos_to_zr": float(cos_to_zr),
    }


def _resolve_run_spec(spec: str) -> Tuple[str, Path]:
    """Parse ``[label=]/path/to/run_or_models_dir`` into ``(label, path)``."""
    if "=" in spec and not Path(spec).exists():
        label, raw_path = spec.split("=", 1)
        return label.strip(), Path(raw_path.strip())
    path = Path(spec)
    label = path.parent.name if path.name == "models" else path.name
    return label, path


def _find_task_checkpoint(run_dir: Path, task: str, ckpt_tag: str) -> Optional[Path]:
    """Locate ``<run_dir>/models/<task>_<tag>.pt`` or ``<run_dir>/<task>_<tag>.pt``."""
    candidates = [
        run_dir / "models" / f"{task}_{ckpt_tag}.pt",
        run_dir / f"{task}_{ckpt_tag}.pt",
    ]
    if ckpt_tag == "best":
        candidates.extend([
            run_dir / "models" / f"{task}_final.pt",
            run_dir / f"{task}_final.pt",
        ])
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def _write_text(path: Path, text: str, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite:
        path.write_text(text)
    else:
        with no_clobber(path) as tmp:
            Path(tmp).write_text(text)


def _format_interpretability_md(summary: Dict[str, Any]) -> str:
    tasks: List[str] = list(summary["tasks"])
    runs: Dict[str, Dict[str, Any]] = summary["runs"]

    lines: List[str] = [
        "# LoLA + ANFIS Interpretability Evaluation",
        "",
        f"- **ANFIS config:** `{summary['anfis_config']}`",
        f"- **Checkpoint:** `{summary['checkpoint']}`",
        f"- **Dataset:** `{summary['dataset_path']}` (N={summary['num_samples']})",
        f"- **Model tag:** `{summary['ckpt_tag']}`",
        f"- **Warm-start baseline:** `{summary['warmstart_ref']}`",
        "",
        "## Per-Run Mean Across Tasks",
        "",
        "| Run | Tasks | Implied Reward R^2 | Scale-Fixed ||theta||_2 | Top-5 Rule Conc. | Sensor Smoothness | cos(z, z_r) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for label, entry in runs.items():
        agg = entry.get("mean_across_tasks", {})
        n_tasks = int(agg.get("num_tasks", 0))
        lines.append(
            f"| `{label}` | {n_tasks} | "
            f"{agg.get('implied_reward_r2', float('nan')):.4f} | "
            f"{agg.get('theta_norm_fixed_u', float('nan')):.2f} | "
            f"{agg.get('top5_rule_conc', float('nan')):.4f} | "
            f"{agg.get('sensor_smoothness', float('nan')):.4f} | "
            f"{agg.get('cos_to_zr', float('nan')):.4f} |"
        )

    lines.extend([
        "",
        "## Per-Task Breakdown",
        "",
        "| Run | Task | Implied Reward R^2 | Pearson r^2 | Scale-Fixed ||theta||_2 | Top-5 Rule Conc. | Sensor Smoothness | cos(z, z_r) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for label, entry in runs.items():
        per_task = entry.get("per_task", {})
        for task in tasks:
            m = per_task.get(task)
            if m is None:
                continue
            lines.append(
                f"| `{label}` | `{task}` | "
                f"{m['implied_reward_r2']:.4f} | "
                f"{m['pearson_r2']:.4f} | "
                f"{m['theta_norm_fixed_u']:.2f} | "
                f"{m['top5_rule_conc']:.4f} | "
                f"{m['sensor_smoothness']:.4f} | "
                f"{m['cos_to_zr']:.4f} |"
            )

    return "\n".join(lines) + "\n"


def _aggregate_task_metrics(per_task: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    keys = (
        "implied_reward_r2",
        "pearson_r2",
        "pearson_r",
        "theta_norm_fixed_u",
        "theta_norm_raw",
        "u_norm",
        "top5_rule_conc",
        "sensor_smoothness",
        "cos_to_zr",
    )
    out: Dict[str, Any] = {"num_tasks": len(per_task)}
    for k in keys:
        vals = [float(m[k]) for m in per_task.values() if k in m and math.isfinite(float(m[k]))]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = ArgumentParser(description="Compute pre-registered interpretability metrics for LoLA + ANFIS runs")
    parser.add_argument(
        "--anfis-runs",
        "--anfis_runs",
        dest="anfis_runs",
        nargs="+",
        required=True,
        help="List of ANFIS run or models directories (optional label=path syntax)",
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Frozen FB checkpoint (.pt)")
    parser.add_argument("--dataset-path", "--dataset_path", dest="dataset_path", type=str, required=True)
    parser.add_argument(
        "--anfis-config",
        "--anfis_config",
        dest="anfis_config",
        type=str,
        default=str(DEFAULT_ANFIS_CONFIG),
    )
    parser.add_argument("--out-dir", "--out_dir", dest="out_dir", type=str, required=True)
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--ckpt-tag", "--model-tag", dest="ckpt_tag", choices=["best", "final"], default="best")
    parser.add_argument(
        "--warmstart-ref",
        "--warmstart_ref",
        dest="warmstart_ref",
        type=str,
        default=None,
        help="Optional warm-start ANFIS dir, 'none' for zero baseline, or omit to auto-compute warm-start",
    )
    parser.add_argument("--dataset-transitions", type=int, default=100000)
    parser.add_argument("--z-inference-steps", type=int, default=10000)
    parser.add_argument("--reference-seed", type=int, default=42)
    parser.add_argument("--warmstart-seed", type=int, default=0)
    parser.add_argument("--warmstart-steps", type=int, default=1000)
    parser.add_argument("--warmstart-lr", type=float, default=1e-2)
    parser.add_argument("--discount", type=float, default=0.98)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--grad-batch-size", type=int, default=8192)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    anfis_cfg = load_anfis_config(args.anfis_config)
    domain, _, sensor_names = resolve_anfis_sensors(anfis_cfg)
    tasks = list(args.tasks) if args.tasks else list(DOMAIN_TASKS[domain])

    observations, features, target_rewards_by_task, _ = collect_reference_set(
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
    assert features is not None
    agent = load_agent(Path(args.checkpoint), device=device)
    agent.eval()
    with torch.no_grad():
        backward_repr = agent.FB.backward_representation(observations).detach()

    warmstart_models: Dict[str, Optional[ANFIS]] = {}
    ws_ref_desc: str
    if args.warmstart_ref is not None and str(args.warmstart_ref).strip().lower() in ("none", "zero"):
        ws_ref_desc = "zero"
        for task in tasks:
            warmstart_models[task] = None
    elif args.warmstart_ref is not None:
        ws_dir = Path(args.warmstart_ref)
        ws_ref_desc = str(ws_dir)
        for task in tasks:
            ckpt = _find_task_checkpoint(ws_dir, task, "final")
            if ckpt is None:
                ckpt = _find_task_checkpoint(ws_dir, task, "best")
            if ckpt is None:
                warmstart_models[task] = None
            else:
                ws_model, _ = load_anfis(ckpt, device=device)
                warmstart_models[task] = ws_model
    else:
        ws_ref_desc = f"auto_warmstart(steps={args.warmstart_steps},lr={args.warmstart_lr},seed={args.warmstart_seed})"
        for task_idx, task in enumerate(tasks):
            ws_model = ANFIS.from_config(anfis_cfg, out_dim=1).to(device)
            ws_seed = int(args.warmstart_seed) + task_idx * 100
            if anfis_cfg.get("init_from_data", True):
                ws_model.init_from_data(features, seed=ws_seed)
            z_r = weighted_z(target_rewards_by_task[task], backward_repr).detach()
            warmstart_anfis(
                ws_model,
                features,
                target_rewards_by_task[task],
                backward_repr,
                z_r,
                steps=int(args.warmstart_steps),
                lr=float(args.warmstart_lr),
            )
            warmstart_models[task] = ws_model

    runs_summary: Dict[str, Dict[str, Any]] = {}
    for run_spec in args.anfis_runs:
        label, run_dir = _resolve_run_spec(run_spec)
        per_task: Dict[str, Dict[str, Any]] = {}
        for task in tasks:
            ckpt = _find_task_checkpoint(run_dir, task, args.ckpt_tag)
            if ckpt is None:
                continue
            model, _ = load_anfis(ckpt, device=device)
            metrics = compute_interpretability_metrics(
                model=model,
                features=features,
                backward_repr=backward_repr,
                target_rewards=target_rewards_by_task[task],
                warmstart_model=warmstart_models.get(task),
                top_k=int(args.top_k),
                grad_batch_size=int(args.grad_batch_size),
            )
            metrics["ckpt"] = str(ckpt)
            per_task[task] = metrics
            print(
                f"[{label}/{task}] R^2={metrics['implied_reward_r2']:.4f}  "
                f"||theta||_fixed={metrics['theta_norm_fixed_u']:.2f}  "
                f"top5={metrics['top5_rule_conc']:.4f}  "
                f"smooth={metrics['sensor_smoothness']:.4f}",
                flush=True,
            )
        runs_summary[label] = {
            "run_dir": str(run_dir),
            "per_task": per_task,
            "mean_across_tasks": _aggregate_task_metrics(per_task),
        }

    summary: Dict[str, Any] = {
        "domain": domain,
        "anfis_config": str(args.anfis_config),
        "checkpoint": str(args.checkpoint),
        "dataset_path": str(args.dataset_path),
        "num_samples": int(features.shape[0]),
        "ckpt_tag": args.ckpt_tag,
        "warmstart_ref": ws_ref_desc,
        "tasks": tasks,
        "runs": runs_summary,
    }

    out_dir = Path(args.out_dir)
    _write_text(out_dir / "interpretability_summary.json", json.dumps(summary, indent=2), args.overwrite)
    _write_text(out_dir / "interpretability_summary.md", _format_interpretability_md(summary), args.overwrite)
    print(f"Wrote interpretability summary to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
