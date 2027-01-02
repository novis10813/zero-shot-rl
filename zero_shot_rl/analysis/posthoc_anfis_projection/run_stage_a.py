"""Post-hoc ANFIS projection of frozen latents (docs/posthoc-anfis-projection: Walker Stage A and Task 2.1 Quadruped).

    uv run python -m zero_shot_rl.analysis.posthoc_anfis_projection.run_stage_a --stage linear --device cuda:0
    uv run python -m zero_shot_rl.analysis.posthoc_anfis_projection.run_stage_a --stage all --resume --device cuda:0
    uv run python -m zero_shot_rl.analysis.posthoc_anfis_projection.run_stage_a --domain quadruped --skip-rq2b --skip-view-a --resume --device cuda:0
    uv run python -m zero_shot_rl.analysis.posthoc_anfis_projection.run_stage_a --preset constrained_t3 --stage all --resume --device cuda:0

Rollouts and baseline returns use env seeds 25..34; ``--eval-seeds-start 45 --num-eval-seeds 20`` changes
them, which needs a ``--latents-dir`` evaluated on those seeds and a new ``--out-dir``.

``--stage linear`` is CPU linear algebra and prints the exact eligible RQ2B pairs and episode counts. Every
rollout goes through ``zero_shot_rl.inference``; nothing is trained. Row tables are resumable (atomic rewrite),
write-once files go through ``provenance.no_clobber``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import spearmanr

from zero_shot_rl.adapt.common import evaluate_zs
from zero_shot_rl.analysis.posthoc_anfis_projection import config as C
from zero_shot_rl.analysis.posthoc_anfis_projection import plots
from zero_shot_rl.analysis.posthoc_anfis_projection import reference as R
from zero_shot_rl.analysis.posthoc_anfis_projection import solvers as S
from zero_shot_rl.envs.sensors import extract_sensors
from zero_shot_rl.inference.loop import make_envs, rollout
from zero_shot_rl.provenance import no_clobber, sha256

STAGES = ("linear", "rq1", "rq2", "rq3", "plots")
SOLVER_KINDS = ("elastic_net", "group_lasso")
REPO = Path(__file__).resolve().parents[3]


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def slug(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name).strip("_")


# ---------------------------------------------------------------------------------------------
# Resume-safe and write-once outputs
# ---------------------------------------------------------------------------------------------


class RowStore:
    """A CSV of result rows with a key, rewritten atomically after each flush. Refuses an existing file without ``resume``."""

    def __init__(self, path: Path, keys: Sequence[str], resume: bool):
        if path.exists() and not resume:
            raise FileExistsError(f"Refusing to overwrite: {path} (use --resume to continue it)")
        self.path, self.keys = path, tuple(keys)
        self.frame = pd.read_csv(path) if path.exists() else pd.DataFrame()
        self.done = {tuple(str(v) for v in row) for row in self.frame[list(keys)].itertuples(index=False)} if len(self.frame) else set()

    def has(self, *key) -> bool:
        return tuple(str(v) for v in key) in self.done

    def add(self, rows: List[dict], *key) -> None:
        self.frame = pd.concat([self.frame, pd.DataFrame(rows)], ignore_index=True)
        self.done.add(tuple(str(v) for v in key))
        self.flush()

    def flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f"{self.path.stem}.tmp{self.path.suffix}")
        self.frame.to_csv(tmp, index=False)
        os.replace(tmp, self.path)


def publish(path: Path, write: Callable[[Path], None], resume: bool) -> None:
    """Write ``path`` once (``no_clobber``); with ``resume`` an existing file is replaced atomically instead."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if resume:
        tmp = path.with_name(f"{path.stem}.partial{path.suffix}")
        write(tmp)
        os.replace(tmp, path)
    else:
        with no_clobber(path) as tmp:
            write(tmp)


def read_optional(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def publish_csv(df: pd.DataFrame, path: Path, resume: bool) -> None:
    publish(path, lambda tmp: df.to_csv(tmp, index=False), resume)


def publish_json(obj, path: Path, resume: bool) -> None:
    publish(path, lambda tmp: tmp.write_text(json.dumps(obj, indent=2, default=float) + "\n"), resume)


# ---------------------------------------------------------------------------------------------
# Shared context
# ---------------------------------------------------------------------------------------------


@dataclass
class Context:
    out: Path
    resume: bool
    device: torch.device
    tasks: Tuple[str, ...]
    spec: C.DomainSpec
    ref: R.Reference
    model: object
    phi: np.ndarray
    oracle: S.OracleR2
    m_standard: np.ndarray
    m_soft: np.ndarray
    latents: Dict[Tuple[str, str], R.Latents]
    baseline: pd.DataFrame
    learned: Dict[str, List[R.LearnedBasis]]
    reference_check: dict
    eval_seeds: Tuple[int, ...] = C.EVAL_SEEDS
    _agents: dict = field(default_factory=dict)
    _rewards: object = None

    def backbone(self, method: str) -> Tuple[np.ndarray, np.ndarray]:
        """``(M, B)`` of the backbone that produced ``method``'s latents."""
        return (self.m_soft, self.ref.backward_soft) if method == C.SOFT_METHOD else (self.m_standard, self.ref.backward)

    def agent(self, method: str):
        key = "soft" if method == C.SOFT_METHOD else "standard"
        if key not in self._agents:
            self._agents[key] = (
                R.load_soft_agent(self.device, self.spec.soft_fb_ckpt, self.spec.soft_fb_sha256) if key == "soft" else R.load_fb_agent(self.spec, self.device)
            )
        return self._agents[key]

    def reward_fn(self, task: str):
        if self._rewards is None:
            from zero_shot_rl.envs.rewards import RewardFunctionConstructor

            self._rewards = RewardFunctionConstructor(domain_name=self.spec.domain, task_names=list(self.spec.tasks), seed=C.REFERENCE["seed"], device=torch.device("cpu"))
        return self._rewards.reward_functions[task]

    def rho(self, task: str) -> float:
        return float(np.median([b.norm for b in self.learned[task]]))

    def baseline_j(self, method: str, task: str) -> np.ndarray:
        """J(z_base) [10 latents, 10 env seeds]."""
        return R.baseline_matrix(self.baseline, method, task, self.latents[(method, task)].ids, self.eval_seeds)

    def eval_zs(self, method: str, task: str, zs: np.ndarray, chunk: int = 10) -> np.ndarray:
        """Returns [n, len(eval_seeds)] of latents ``zs [n, 50]`` with the backbone of ``method``."""
        agent, reward_fn = self.agent(method), self.reward_fn(task)
        out = []
        for start in range(0, len(zs), chunk):
            batch = torch.as_tensor(zs[start : start + chunk], dtype=torch.float32, device=self.device)
            out.append(evaluate_zs(agent, batch, self.eval_seeds, reward_fn, domain=self.spec.domain))
        return np.concatenate(out)


def provenance(spec: C.DomainSpec) -> Dict[str, str]:
    """The inputs that the cached reference set and the result rows of an out dir depend on."""
    paths = {name: str(getattr(spec, name).resolve()) for name in ("fb_ckpt", "soft_fb_ckpt", "rnd_dataset")}
    return {"domain": spec.domain, "preset": spec.preset, **paths}


def check_provenance(out: Path, spec: C.DomainSpec, eval_seeds: Sequence[int] = C.EVAL_SEEDS) -> None:
    """Refuse an out dir whose cached reference or manifest records other inputs; unrecorded keys (older runs) pass."""
    recorded = []
    cache, check, manifest = out / "reference.npz", out / "reference_check.json", out / "manifest.json"
    if cache.exists():
        # out dirs older than --eval-seeds-start always ran C.EVAL_SEEDS
        recorded.append((check, {"preset": "legacy", "env_seeds": list(C.EVAL_SEEDS), **json.loads(check.read_text())}))
    if manifest.exists():
        old = json.loads(manifest.read_text())
        ckpts = old.get("checkpoints", {})
        paths = {f"{name}_ckpt": ckpts.get(name, {}).get("path") for name in ("fb", "soft_fb")}
        recorded.append((manifest, {"domain": old.get("domain"), "preset": old.get("preset", "legacy"), "rnd_dataset": old.get("rnd_dataset"), "env_seeds": old.get("env_seeds"), **paths}))
    for source, values in recorded:
        seeds = values.get("env_seeds")
        if seeds is not None and list(seeds) != list(eval_seeds):
            raise ValueError(f"{source}: env_seeds are {seeds}, this run uses {list(eval_seeds)}; use a new --out-dir")
        for key, want in provenance(spec).items():
            got = values.get(key)
            if got is not None and (got if key in ("domain", "preset") else str(Path(got).resolve())) != want:
                raise ValueError(f"{source}: {key} is {got}, this run uses {want}; use a new --out-dir")


def build_context(out: Path, resume: bool, device: torch.device, tasks: Sequence[str], spec: C.DomainSpec,
                  eval_seeds: Tuple[int, ...] = C.EVAL_SEEDS) -> Context:
    check_provenance(out, spec, eval_seeds)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "reference.npz"
    if cache.exists():
        ref = R.Reference.load(cache)
        check = json.loads((out / "reference_check.json").read_text())
        print(f"[reference] loaded {cache.resolve()} (built from {check.get('rnd_dataset', 'an unrecorded dataset')})", flush=True)
    else:
        print(f"[reference] building {cache.resolve()} from {spec.rnd_dataset.resolve()}", flush=True)
        ref = R.regenerate_reference(spec)
        check = {**R.verify_reference(ref, spec), **provenance(spec), "env_seeds": list(eval_seeds)}
        publish(cache, ref.save, resume)
        publish_json(check, out / "reference_check.json", resume)
    model = S.quantile_model(torch.as_tensor(ref.sensors), spec.anfis_config())
    phi = S.feature_matrix(model, torch.as_tensor(ref.sensors))
    learned = {t: [R.load_learned_basis(online, ref, spec) for online in R.online_anfis_specs(t, spec)] for t in tasks}
    return Context(
        out, resume, device, tuple(tasks), spec, ref, model, phi, S.OracleR2(phi),
        S.mapping_matrix(ref.backward, phi), S.mapping_matrix(ref.backward_soft, phi),
        R.load_latents(spec=spec), R.load_baseline_returns(spec=spec, eval_seeds=eval_seeds), learned, check, eval_seeds,
    )


# ---------------------------------------------------------------------------------------------
# Linear stage (RQ1 linear algebra, no rollouts)
# ---------------------------------------------------------------------------------------------


def rho_rows(ctx: Context, task: str) -> List[dict]:
    stored = ctx.latents[(C.ANFIS_METHOD, task)]
    return [
        {
            "task": task, "latent_id": b.spec.latent_id, "checkpoint": str(b.spec.source_path), "sha256": sha256(b.spec.source_path),
            "selected_step": b.spec.selected_step, "scale_fixed_norm": b.norm, "rho_task": ctx.rho(task),
            "stored_latent_cosine": S.cosine(b.latent, stored.z[i]),
        }
        for i, b in enumerate(ctx.learned[task])
    ]


def metric_row(ctx: Context, task: str, method: str, latent_id: str, z: np.ndarray, theta: np.ndarray, solver: str, point: str, extra: dict) -> dict:
    m, b = ctx.backbone(method if method != "null:soft" else C.SOFT_METHOD)
    r_true = b @ z
    pred = ctx.phi @ theta
    return {
        "task": task, "method": method, "latent_id": latent_id, "solver": solver, "point": point,
        "norm": float(np.linalg.norm(theta)), "cosine": S.cosine(m @ theta, z), "r2": S.pearson_r2(pred, r_true),
        "oracle_r2": ctx.oracle(r_true), "offset_norm": S.mean_offset_norm(pred, r_true, b.mean(0)),
        "active_rules": int((np.linalg.norm(theta.reshape(ctx.spec.n_rules, -1), axis=1) > 1e-9 * np.linalg.norm(theta)).sum()), **extra,
    }


def ridge_rows(ctx: Context, task: str, method: str, latent_id: str, z: np.ndarray, rho: float, sparse: bool) -> List[dict]:
    m, _ = ctx.backbone(method if method != "null:soft" else C.SOFT_METHOD)
    path = S.RidgePath(m, z)
    row = lambda theta, solver, point, **extra: metric_row(ctx, task, method, latent_id, z, theta, solver, point, extra)  # noqa: E731
    rows = [row(path.solution(a), "ridge", f"alpha{a:g}", alpha=a, feasible=True, binding=True) for a in C.ALPHAS]
    for mult, label in zip(C.RHO_MULTIPLIERS, ("rho", "2rho")):
        tr = S.trust_region(path, mult * rho)
        rows.append(row(tr.theta, "trust", label, alpha=tr.alpha, feasible=tr.feasible, binding=tr.binding))
    if sparse:
        for kind in SOLVER_KINDS:
            for beta, theta in S.sparse_path(m, z, C.EN_BETAS, kind, group_size=ctx.spec.params_per_rule).items():
                rows.append(row(theta, kind, f"beta{beta:g}", alpha=float("nan"), feasible=True, binding=True))
    return rows


def view_b_row(ctx: Context, task: str, method: str, latent_id: str, i: int, z: np.ndarray, rho: float) -> dict:
    m, _ = ctx.backbone(method)
    theta = S.trust_region(S.RidgePath(m, z), rho).theta
    g = S.expected_physical_gradient(ctx.model, torch.as_tensor(ctx.ref.sensors), theta)
    return {"task": task, "method": method, "latent_id": latent_id, **{f"g_{s}": float(v) for s, v in zip(ctx.spec.sensors, g)}, "J_base": float(ctx.baseline_j(method, task)[i].mean())}


def baseline_pairs(ctx: Context) -> pd.DataFrame:
    """RQ2B pre-check on unprojected returns: does the target beat the source with a paired-bootstrap CI above 0?"""
    rows = []
    per_pair = C.N_LATENTS * len(C.KS) * (1 + C.N_UNIFORM + C.N_MASS_MATCHED + C.N_SVD) * len(ctx.eval_seeds)
    for task in ctx.tasks:
        for source in C.SOURCES:
            for target in C.TARGETS:
                est, lo, hi = S.paired_bootstrap(S.mean_diff, ctx.baseline_j(target, task).mean(0), ctx.baseline_j(source, task).mean(0))
                eligible = lo > 0.0
                rows.append({"task": task, "source": source, "target": target, "gap": est, "ci_lo": lo, "ci_hi": hi, "eligible": eligible, "episodes": per_pair if eligible else 0})
    return pd.DataFrame(rows)


def stage_linear(ctx: Context, args) -> None:
    probe = RowStore(ctx.out / "linear_probe.csv", ("task", "method"), ctx.resume)
    null = RowStore(ctx.out / "null_linear.csv", ("task", "method"), ctx.resume)
    views = RowStore(ctx.out / "view_b_gradients.csv", ("task", "method"), ctx.resume)
    publish_csv(pd.DataFrame([r for t in ctx.tasks for r in rho_rows(ctx, t)]), ctx.out / "rho_task.csv", ctx.resume)
    for task in ctx.tasks:
        rho = ctx.rho(task)
        print(f"[linear] {task}: rho_task = {rho:.2f}", flush=True)
        for method in C.METHODS:
            lat = ctx.latents[(method, task)]
            if not probe.has(task, method):
                rows = [r for i, z in enumerate(lat.z) for r in ridge_rows(ctx, task, method, lat.ids[i], z, rho, sparse=True)]
                probe.add(rows, task, method)
            if not views.has(task, method):
                views.add([view_b_row(ctx, task, method, lat.ids[i], i, z, rho) for i, z in enumerate(lat.z)], task, method)
        nulls = S.sphere_samples(C.N_NULL, C.Z_DIM, C.NULL_SEED + ctx.spec.tasks.index(task))
        for backbone in ("standard", "soft"):
            name = f"null:{backbone}"
            if null.has(task, name):
                continue
            rows = [r for j, z in enumerate(nulls) for r in ridge_rows(ctx, task, name, f"n{j}", z, rho, sparse=False)]
            null.add(rows, task, name)
    pairs = baseline_pairs(ctx)
    publish_csv(pairs, ctx.out / "eligible_pairs_baseline.csv", ctx.resume)
    if not args.skip_rq2b:
        print_eligible(pairs)


def print_eligible(pairs: pd.DataFrame) -> None:
    print("\nRQ2B eligible source -> target pairs (unprojected paired gap, bootstrap CI above 0):")
    for row in pairs.itertuples():
        mark = "ELIGIBLE" if row.eligible else "-"
        print(f"  {row.task:5s} {row.source:20s} -> {row.target:12s} gap {row.gap:8.1f} [{row.ci_lo:8.1f}, {row.ci_hi:8.1f}]  {mark:8s} {row.episodes:6d} episodes")
    print(f"  eligible pairs: {int(pairs['eligible'].sum())} of {len(pairs)}; RQ2B episodes: {int(pairs['episodes'].sum())} (upper bound; rq2 keeps best target per task)")


# ---------------------------------------------------------------------------------------------
# RQ1 rollouts and verdicts
# ---------------------------------------------------------------------------------------------


def point_latents(ctx: Context, task: str, method: str) -> Dict[str, np.ndarray]:
    """The three rolled-out Ridge points of every latent: ``{point: z [10, 50]}``."""
    m, _ = ctx.backbone(method)
    rho = ctx.rho(task)
    paths = [S.RidgePath(m, z) for z in ctx.latents[(method, task)].z]
    out = {
        "rho": np.stack([m @ S.trust_region(p, rho).theta for p in paths]),
        "2rho": np.stack([m @ S.trust_region(p, 2 * rho).theta for p in paths]),
        f"alpha{C.ALPHA_REFERENCE:g}": np.stack([m @ p.solution(C.ALPHA_REFERENCE) for p in paths]),
    }
    return out


def stage_rq1(ctx: Context, args) -> None:
    store = RowStore(ctx.out / "rq1_rollouts.csv", ("task", "method"), ctx.resume)
    for task in ctx.tasks:
        for method in C.METHODS:
            if store.has(task, method):
                continue
            t0 = time.time()
            ids = ctx.latents[(method, task)].ids
            pts = point_latents(ctx, task, method)
            rows = []
            for point, zs in pts.items():
                for i, rets in enumerate(ctx.eval_zs(method, task, zs)):
                    rows += [{"task": task, "method": method, "latent_id": ids[i], "point": point, "env_seed": s, "ret": float(r)} for s, r in zip(ctx.eval_seeds, rets)]
            store.add(rows, task, method)
            print(f"[rq1] {task} {method}: {len(rows)} episodes in {time.time() - t0:.0f}s", flush=True)
    summarize_rq1(ctx)


def proj_j(ctx: Context, rollouts: pd.DataFrame, task: str, method: str, point: str) -> np.ndarray:
    """J of the projected latents [10 latents, 10 env seeds] from rq1_rollouts."""
    sub = rollouts[(rollouts["task"] == task) & (rollouts["method"] == method) & (rollouts["point"] == point)]
    wide = sub.pivot(index="latent_id", columns="env_seed", values="ret")
    return wide.loc[ctx.latents[(method, task)].ids, list(ctx.eval_seeds)].to_numpy()


def summarize_rq1(ctx: Context) -> pd.DataFrame:
    probe, null = pd.read_csv(ctx.out / "linear_probe.csv"), pd.read_csv(ctx.out / "null_linear.csv")
    rollouts = pd.read_csv(ctx.out / "rq1_rollouts.csv")
    rows = []
    for task in ctx.tasks:
        for method in C.METHODS:
            backbone = "null:soft" if method == C.SOFT_METHOD else "null:standard"
            for point in ("rho", "2rho", f"alpha{C.ALPHA_REFERENCE:g}"):
                sel = (probe["task"] == task) & (probe["method"] == method) & (probe["point"] == point) & probe["solver"].isin(["ridge", "trust"])
                nsel = (null["task"] == task) & (null["method"] == backbone) & (null["point"] == point) & null["solver"].isin(["ridge", "trust"])
                j_proj, j_base = proj_j(ctx, rollouts, task, method, point).mean(0), ctx.baseline_j(method, task).mean(0)
                ret, lo, hi = S.paired_bootstrap(S.retention, j_proj, j_base)
                row = {
                    "task": task, "method": method, "point": point, "cos_median": probe[sel]["cosine"].median(), "cos_null_p95": np.percentile(null[nsel]["cosine"], C.NULL_PERCENTILE),
                    "r2_median": probe[sel]["r2"].median(), "r2_null_p95": np.percentile(null[nsel]["r2"], C.NULL_PERCENTILE), "oracle_r2_median": probe[sel]["oracle_r2"].median(),
                    "norm_median": probe[sel]["norm"].median(), "feasible_frac": float(probe[sel]["feasible"].mean()), "binding_frac": float(probe[sel]["binding"].mean()), "retention": ret, "retention_ci_lo": lo, "retention_ci_hi": hi, "J_base": float(j_base.mean()), "J_proj": float(j_proj.mean()),
                }
                row["verdict"] = "infeasible" if row["feasible_frac"] < 1.0 else S.rq1_verdict(row["cos_median"], row["cos_null_p95"], row["r2_median"], row["r2_null_p95"], ret, lo)
                rows.append(row)
    summary = pd.DataFrame(rows)
    publish_csv(summary, ctx.out / "rq1_summary.csv", True)
    return summary


def stage_b_gate(summary: pd.DataFrame, eligible_tasks: int, rq2b_passes: Optional[int]) -> dict:
    """Stage A -> B gate (§4): RQ1 beats null on the primary methods and RQ2B beats both random-k and SVD controls."""
    rho = summary[summary["point"] == "rho"]
    beats = rho.assign(beats=(rho["cos_median"] > rho["cos_null_p95"]) & (rho["r2_median"] > rho["r2_null_p95"]) & (rho["verdict"] != "infeasible"))
    per_method = beats.groupby("method")["beats"].sum().to_dict()
    rq1_ok = all(per_method.get(m, 0) >= C.STAGE_B_TASKS_REQUIRED for m in C.GATE_PRIMARY_METHODS)
    need = C.STAGE_B_TASKS_REQUIRED if eligible_tasks >= len(C.TASKS) else eligible_tasks
    rq2b_ok = None if rq2b_passes is None else (eligible_tasks > 0 and rq2b_passes >= need)
    return {"rq1_tasks_beating_null": per_method, "rq1_primary_ok": rq1_ok, "rq2b_eligible_tasks": eligible_tasks, "rq2b_tasks_passing": rq2b_passes, "rq2b_ok": rq2b_ok, "proceed_to_stage_b": None if rq2b_ok is None else bool(rq1_ok and rq2b_ok)}


# ---------------------------------------------------------------------------------------------
# RQ2A reachability and dispersion, RQ2B rule transplant
# ---------------------------------------------------------------------------------------------


def reach_rows(ctx: Context, task: str, target: str, j_learned: np.ndarray, j_fixed: np.ndarray) -> List[dict]:
    j_tgt, j_src = ctx.baseline_j(target, task).mean(0), ctx.baseline_j(C.ANFIS_METHOD, task).mean(0)
    total = S.paired_bootstrap(S.mean_diff, j_tgt, j_src)
    rows = []
    for basis, j in (("fixed_quantile", j_fixed.mean(0)), ("learned_per_seed", j_learned.mean(0))):
        unreached = S.mean_diff(j_tgt, j)
        choice = S.mean_diff(j, j_src)
        recovery = float(choice / total[0]) if total[0] != 0 else float("nan")
        gap_ok = S.ci_excludes_zero(total[1], total[2])
        reportable = S.shares_reportable(unreached, choice, total[1:])
        rows.append({
            "task": task, "target": target, "source": C.ANFIS_METHOD, "basis": basis, "J_source": float(j_src.mean()), "J_target": float(j_tgt.mean()), "J_proj": float(j.mean()),
            "gap": total[0], "gap_ci_lo": total[1], "gap_ci_hi": total[2], "unreached": unreached, "rule_choice": choice, "recovery": recovery,
            "unreached_share": unreached / total[0] if reportable else float("nan"), "rule_choice_share": choice / total[0] if reportable else float("nan"),
            "verdict": S.rq2a_verdict(recovery) if gap_ok and total[0] > 0 else "no_significant_gap",
        })
    return rows


def rollout_sensors(ctx: Context, method: str, task: str, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Held-out rollouts of one latent on env seeds 25..34: returns ``[10]`` and sensor traces ``[10, T, 4]``."""
    envs = make_envs(ctx.spec.domain, ctx.eval_seeds)
    try:
        ep = rollout(
            ctx.agent(method), envs, torch.as_tensor(z, dtype=torch.float32, device=ctx.device), reward_fn=ctx.reward_fn(task),
            probes={"sensors": lambda physics: extract_sensors(physics, ctx.spec.domain, ctx.spec.sensors)},
        )
    finally:
        for env in envs:
            env.close()
    return ep.returns, ep.probes["sensors"]


def dispersion_rows(ctx: Context, task: str, method: str) -> List[dict]:
    path = ctx.out / "dispersion" / f"{task}__{slug(method)}.npz"
    if not path.exists():
        lat = ctx.latents[(method, task)]
        runs = [rollout_sensors(ctx, method, task, z) for z in lat.z]
        publish(path, lambda tmp: np.savez_compressed(tmp, returns=np.stack([r for r, _ in runs]), sensors=np.stack([s for _, s in runs]).astype(np.float32)), ctx.resume)
    with np.load(path) as data:
        returns, sensors = data["returns"], data["sensors"]
    z = ctx.latents[(method, task)].z
    pooled = [s.reshape(-1, s.shape[-1]) for s in sensors]
    pairs = [(i, j) for i in range(len(z)) for j in range(i + 1, len(z))]
    d_j = np.array([abs(returns[i].mean() - returns[j].mean()) for i, j in pairs])
    return [
        {"task": task, "method": method, "i": i, "j": j, "cosine": S.cosine(z[i], z[j]), "wasserstein": S.mean_sensor_wasserstein(pooled[i], pooled[j]), "delta_J": float(d), "matched_return": bool(d <= np.median(d_j))}
        for (i, j), d in zip(pairs, d_j)
    ]


def stage_rq2a(ctx: Context) -> None:
    rollouts = pd.read_csv(ctx.out / "rq1_rollouts.csv")
    learned = RowStore(ctx.out / "rq2a_learned_rollouts.csv", ("task", "target"), ctx.resume)
    disp = RowStore(ctx.out / "rq2a_dispersion.csv", ("task", "method"), ctx.resume)
    reach = []
    for task in ctx.tasks:
        rho = ctx.rho(task)
        for target in C.TARGETS:
            if not learned.has(task, target):
                zs = np.stack([b.m @ S.trust_region(S.RidgePath(b.m, z), rho).theta for b, z in zip(ctx.learned[task], ctx.latents[(target, task)].z)])
                rets = ctx.eval_zs(C.ANFIS_METHOD, task, zs)
                learned.add([{"task": task, "target": target, "latent_idx": i, "env_seed": s, "ret": float(r)} for i, row in enumerate(rets) for s, r in zip(ctx.eval_seeds, row)], task, target)
            sub = learned.frame[(learned.frame["task"] == task) & (learned.frame["target"] == target)]
            j_learned = sub.pivot(index="latent_idx", columns="env_seed", values="ret").to_numpy()
            reach += reach_rows(ctx, task, target, j_learned, proj_j(ctx, rollouts, task, target, "rho"))
        for method in C.DISPERSION_METHODS:
            if not disp.has(task, method):
                disp.add(dispersion_rows(ctx, task, method), task, method)
        print(f"[rq2a] {task} done", flush=True)
    publish_csv(pd.DataFrame(reach), ctx.out / "rq2a_reach.csv", True)
    d = disp.frame
    summary = [
        {"task": t, "method": m, "spearman_cos_vs_wasserstein": float(spearmanr(g["cosine"], g["wasserstein"])[0]), "wasserstein_matched_return": g[g["matched_return"]]["wasserstein"].mean(),
         "wasserstein_unmatched": g[~g["matched_return"]]["wasserstein"].mean(), "mean_cosine": g["cosine"].mean(), "note": ""}
        for (t, m), g in d.groupby(["task", "method"])
    ]
    for t in ctx.tasks:
        frozen = ctx.latents[(C.FROZEN, t)].z
        note = "10 identical latents: sigma_z = 0" if np.allclose(frozen, frozen[0]) else "latents differ across reference seeds: sigma_z > 0"
        summary.append({"task": t, "method": C.FROZEN, "mean_cosine": float(np.mean([S.cosine(frozen[0], z) for z in frozen])), "note": f"{note} (no rollout dispersion measured)"})
    publish_csv(pd.DataFrame(summary), ctx.out / "rq2a_dispersion_summary.csv", True)


def pair_controls(ctx: Context, task: str, source: str, target: str, i: int, rho: float, spec: C.DomainSpec = C.DOMAIN_SPECS["walker"]) -> Tuple[Dict[str, np.ndarray], Dict[str, float], Dict[str, float]]:
    """Latents of every RQ2B condition for latent ``i`` (all on the sphere): ``{condition: z}``, the target-cosine of each,
    and the relative mass error of each mass-matched subset."""
    m = ctx.m_standard
    th_s = S.trust_region(S.RidgePath(m, ctx.latents[(source, task)].z[i]), rho).theta
    th_t = S.trust_region(S.RidgePath(m, ctx.latents[(target, task)].z[i]), rho).theta
    u_s, u_t = m @ th_s, m @ th_t
    du = u_t - u_s
    p, n_rules = spec.params_per_rule, spec.n_rules
    scores = S.aligned_scores(S.rule_dictionary(m, th_t, p) - S.rule_dictionary(m, th_s, p), du)
    zs: Dict[str, np.ndarray] = {}
    mass_err: Dict[str, float] = {}
    for k in C.KS:
        rng = np.random.default_rng([C.CONTROL_SEED, i, k])
        top = S.top_k_rules(scores, k)
        zs[f"top{k}"] = S.latent_of(S.transplant(th_s, th_t, top, p), m)
        for d, subset in enumerate(S.uniform_subsets(n_rules, k, C.N_UNIFORM, rng)):
            zs[f"uniform{k}_{d}"] = S.latent_of(S.transplant(th_s, th_t, subset, p), m)
        subsets, errs = S.mass_matched_subsets(scores, k, C.N_MASS_MATCHED, rng)
        for d, (subset, err) in enumerate(zip(subsets, errs)):
            zs[f"mass{k}_{d}"] = S.latent_of(S.transplant(th_s, th_t, subset, p), m)
            mass_err[f"mass{k}_{d}"] = float(err)
        zs[f"svd{k}"] = S.svd_control(m, u_s, du, u_t, S.cosine(zs[f"top{k}"], u_t)).z
    zs["src"], zs["tgt"] = u_s, u_t
    return zs, {name: S.cosine(z, u_t) for name, z in zs.items()}, mass_err


def recovery_rows(task: str, source: str, target: str, jmap: Dict[str, np.ndarray], cosmap: Dict[str, List[float]]) -> List[dict]:
    """Rec(k) of every condition vs the in-basis gap, with paired bootstrap CIs over env seeds and differences to the controls."""
    j_src, j_tgt = jmap["src"], jmap["tgt"]
    rows = []
    for k in C.KS:
        names_of = {
            "top": [f"top{k}"],
            "uniform": [f"uniform{k}_{d}" for d in range(C.N_UNIFORM)],
            "mass": [f"mass{k}_{d}" for d in range(C.N_MASS_MATCHED)],
            "svd": [f"svd{k}"],
        }
        groups = {g: [jmap[name] for name in names] for g, names in names_of.items()}
        env_means = {g: np.mean([j.mean(0) for j in v], axis=0) for g, v in groups.items()}  # [10 env seeds]
        cos = {g: float(np.mean([cosmap[name] for name in names])) for g, names in names_of.items()}
        base = {"task": task, "source": source, "target": target, "k": k}
        for g, j in env_means.items():
            rec, lo, hi = S.paired_bootstrap(lambda a, b, c: float((a.mean() - b.mean()) / (c.mean() - b.mean())), j, j_src.mean(0), j_tgt.mean(0))
            row = {**base, "condition": g, "rec": rec, "rec_ci_lo": lo, "rec_ci_hi": hi, "cosine_to_target": cos[g]}
            if g != "top":
                diff = S.paired_bootstrap(lambda a, c, b, t: float((a.mean() - c.mean()) / (t.mean() - b.mean())), env_means["top"], j, j_src.mean(0), j_tgt.mean(0))
                row.update(top_minus_rec=diff[0], top_minus_ci_lo=diff[1], top_minus_ci_hi=diff[2])
            rows.append(row)
    return rows


def stage_rq2b(ctx: Context) -> None:
    rollouts = pd.read_csv(ctx.out / "rq1_rollouts.csv")
    store = RowStore(ctx.out / "rq2b_rollouts.csv", ("task", "source", "target"), ctx.resume)
    all_rows, in_basis = [], []
    for task in ctx.tasks:
        rho = ctx.rho(task)
        src_j = {s: proj_j(ctx, rollouts, task, s, "rho") for s in C.SOURCES}
        gaps = {}
        for target in C.TARGETS:
            tgt_j = proj_j(ctx, rollouts, task, target, "rho")
            for source in C.SOURCES:
                gaps[(source, target)] = S.paired_bootstrap(S.mean_diff, tgt_j.mean(0), src_j[source].mean(0))
        eligible = {key: g for key, g in gaps.items() if g[1] > 0.0}
        in_basis.extend({"task": task, "source": s, "target": t, "gap": g[0], "ci_lo": g[1], "ci_hi": g[2], "eligible": (s, t) in eligible} for (s, t), g in gaps.items())
        frozen = [(key, g) for key, g in eligible.items() if key[0] == C.FROZEN]
        if not frozen:
            print(f"[rq2b] {task}: no eligible Frozen FB pair; skipped", flush=True)
            continue
        best = max(frozen, key=lambda kg: kg[1][0])[0][1]
        pairs = [(s, best) for s in C.SOURCES if (s, best) in eligible]
        for source, target in pairs:
            if not store.has(task, source, target):
                per_latent = [pair_controls(ctx, task, source, target, i, rho, ctx.spec) for i in range(C.N_LATENTS)]
                names = list(per_latent[0][0])
                rows = []
                for name in (n for n in names if n not in ("src", "tgt")):  # src/tgt returns are the rq1 rho rollouts
                    rets = ctx.eval_zs(C.FROZEN, task, np.stack([pl[0][name] for pl in per_latent]))
                    rows += [
                        {
                            "task": task, "source": source, "target": target, "condition": name, "latent_idx": i, "env_seed": s, "ret": float(r), "cosine_to_target": per_latent[i][1][name],
                            "mass_err": per_latent[i][2].get(name, float("nan")), "mass_within_tol": per_latent[i][2][name] <= C.MASS_TOLERANCE if name in per_latent[i][2] else None,
                        }
                        for i, row in enumerate(rets) for s, r in zip(ctx.eval_seeds, row)
                    ]
                publish(ctx.out / "rq2b" / f"{task}__{slug(source)}__{slug(target)}.npz", lambda tmp: np.savez_compressed(tmp, **{n: np.stack([pl[0][n] for pl in per_latent]) for n in names}), True)
                store.add(rows, task, source, target)
            df = store.frame[(store.frame["task"] == task) & (store.frame["source"] == source) & (store.frame["target"] == target)]
            jmap = {c: g.pivot(index="latent_idx", columns="env_seed", values="ret").to_numpy() for c, g in df.groupby("condition")}
            jmap["src"], jmap["tgt"] = src_j[source], proj_j(ctx, rollouts, task, target, "rho")
            cosmap = {c: float(g["cosine_to_target"].mean()) for c, g in df.groupby("condition")}
            all_rows += recovery_rows(task, source, target, jmap, cosmap)
            print(f"[rq2b] {task} {source} -> {target} done", flush=True)
    publish_csv(pd.DataFrame(in_basis), ctx.out / "rq2b_in_basis.csv", True)
    if all_rows:
        publish_csv(pd.DataFrame(all_rows), ctx.out / "rq2b_recovery.csv", True)


def rq2b_verdict(rec: pd.DataFrame, tasks: Sequence[str]) -> dict:
    """Per-task pass of the primary pair (Frozen FB -> best target) at k = 6, and the pre-registered verdict."""
    passing, failing, eligible = [], [], []
    for task in tasks if len(rec) else ():
        sub = rec[(rec["task"] == task) & (rec["source"] == C.FROZEN) & (rec["k"] == max(C.KS))]
        if sub.empty:
            continue
        eligible.append(task)
        top = sub[sub["condition"] == "top"].iloc[0]
        ctl = sub.set_index("condition")
        beats_random = ctl.loc["uniform", "top_minus_ci_lo"] > 0 and ctl.loc["mass", "top_minus_ci_lo"] > 0
        matches_svd = ctl.loc["svd", "top_minus_ci_hi"] >= 0
        if top["rec"] >= C.RECOVERY_CONFIRM and top["rec_ci_lo"] > 0 and beats_random and matches_svd:
            passing.append(task)
        elif ctl.loc["mass", "top_minus_ci_lo"] <= 0 or not matches_svd:
            failing.append(task)
    need = C.TASKS_REQUIRED if len(eligible) >= len(C.TASKS) else len(eligible)
    verdict = "no_eligible_pairs" if not eligible else "confirmed" if len(passing) >= need else "falsified" if len(failing) >= need else "inconclusive"
    return {"eligible_tasks": eligible, "passing_tasks": passing, "failing_tasks": failing, "required": need, "verdict": verdict}


def rq2b_outcome(rec: pd.DataFrame, tasks: Sequence[str], skipped: bool) -> dict:
    if skipped:
        return {"verdict": "skipped", "eligible_tasks": [], "passing_tasks": []}
    return rq2b_verdict(rec, tasks) if len(rec) else {"verdict": "no_eligible_pairs", "eligible_tasks": [], "passing_tasks": []}


def stage_rq2(ctx: Context, args) -> None:
    stage_rq2a(ctx)
    if args.skip_rq2b:
        print("[rq2b] skipped (--skip-rq2b)", flush=True)
    else:
        stage_rq2b(ctx)
    verdict = rq2b_outcome(read_optional(ctx.out / "rq2b_recovery.csv"), ctx.tasks, args.skip_rq2b)
    reach = pd.read_csv(ctx.out / "rq2a_reach.csv")
    publish_json({"rq2b": verdict, "rq2a": reach[reach["basis"] == "learned_per_seed"].groupby(["task", "target"])["verdict"].first().reset_index().to_dict("records")}, ctx.out / "verdicts_rq2.json", True)
    print(f"[rq2] RQ2B verdict: {verdict['verdict']} ({verdict['passing_tasks']} of {verdict['eligible_tasks']})", flush=True)


# ---------------------------------------------------------------------------------------------
# RQ3: View A grids
# ---------------------------------------------------------------------------------------------


def centroid(ctx: Context, method: str, task: str) -> np.ndarray:
    """Centroid of the 10 latents projected back onto the latent sphere (the mean of unit vectors lies inside it)."""
    return S.latent_of_vector(ctx.latents[(method, task)].z.mean(0))


def view_a_charts(ctx: Context, task: str) -> Dict[str, S.GeodesicChart]:
    hats = np.stack([centroid(ctx, m, task) for m in C.STANDARD_METHODS])
    idx = C.STANDARD_METHODS.index
    charts = {name: S.geodesic_chart(hats, idx(a), idx(b), idx(C.VIEW_A_THIRD[name])) for name, (a, b) in C.VIEW_A_PLANES.items()}
    if len(charts) > 1 and S.principal_angle_deg(charts["A"].basis, charts["B"].basis) <= C.PLANE_ANGLE_SECOND_PANEL_DEG:
        charts.pop("B")
    return charts


def stage_rq3(ctx: Context, args) -> None:
    store = RowStore(ctx.out / "rq3_grid.csv", ("task", "panel"), ctx.resume)
    cents = RowStore(ctx.out / "rq3_centroids_raw.csv", ("task",), ctx.resume)
    std_methods = C.STANDARD_METHODS
    point_rows, centroid_rows, tangent_rows = [], [], []
    for task in ctx.tasks:
        charts = view_a_charts(ctx, task)
        if not cents.has(task):
            zs = np.stack([centroid(ctx, m, task) for m in std_methods])
            rets = ctx.eval_zs(C.FROZEN, task, zs)
            cents.add([{"task": task, "method": m, "env_seed": s, "ret": float(r)} for m, row in zip(std_methods, rets) for s, r in zip(ctx.eval_seeds, row)], task)
        craw = cents.frame[cents.frame["task"] == task]
        for panel, chart in charts.items():
            coords, grid_z = S.chart_grid(chart)
            if not store.has(task, panel):
                rets = ctx.eval_zs(C.FROZEN, task, grid_z)
                store.add([{"task": task, "panel": panel, "a": c[0], "b": c[1], "norm_residual": float(S.sphere_residual(z)), "env_seed": s, "ret": float(r)} for c, z, row in zip(coords, grid_z, rets) for s, r in zip(ctx.eval_seeds, row)], task, panel)
                print(f"[rq3] {task} panel {panel}: {len(rets) * len(ctx.eval_seeds)} episodes", flush=True)
            g = store.frame[(store.frame["task"] == task) & (store.frame["panel"] == panel)]
            piv = g.pivot_table(index=["a", "b"], columns="env_seed", values="ret").sort_index()
            n = C.GRID
            mean = piv.mean(1).to_numpy().reshape(n, n)
            se = (piv.std(1, ddof=1) / np.sqrt(piv.shape[1])).to_numpy().reshape(n, n)
            axis = np.linspace(-chart.r_max, chart.r_max, n)
            interp = RegularGridInterpolator((axis, axis), mean, bounds_error=False, fill_value=np.nan)
            publish(ctx.out / "rq3" / f"{task}_{panel}.npz", lambda tmp: np.savez_compressed(tmp, axis=axis, mean=mean, se=se, mu=chart.mu, basis=chart.basis, planes=np.array(list(C.VIEW_A_PLANES[panel]))), True)
            for method in std_methods:
                z = ctx.latents[(method, task)].z
                lc, off = S.chart_coordinates(z, chart)
                base_j = ctx.baseline_j(method, task).mean(1)
                point_rows += [{"task": task, "panel": panel, "method": method, "latent_idx": i, "a": lc[i, 0], "b": lc[i, 1], "off_plane": float(off[i]), "J_base": float(base_j[i])} for i in range(len(z))]
                cc, coff = S.chart_coordinates(centroid(ctx, method, task), chart)
                meas = craw[craw["method"] == method]["ret"].to_numpy()
                inter = float(interp(cc)[0])
                centroid_rows.append({
                    "task": task, "panel": panel, "method": method, "a": cc[0, 0], "b": cc[0, 1], "off_plane": float(coff[0]),
                    "norm_residual": float(S.sphere_residual(ctx.latents[(method, task)].z.mean(0))),
                    "J_measured": float(meas.mean()), "J_se": float(meas.std(ddof=1) / np.sqrt(len(meas))), "J_interpolated": inter, "interp_residual": float(meas.mean()) - inter,
                    "grid_se_mean": float(se.mean()), "plane": "+".join(C.VIEW_A_PLANES[panel]),
                })
        tangent_rows += tangent_coordinates(ctx, task)
    publish_csv(pd.DataFrame(point_rows), ctx.out / "rq3_points.csv", True)
    publish_csv(pd.DataFrame(centroid_rows), ctx.out / "rq3_centroids.csv", True)
    publish_csv(pd.DataFrame(tangent_rows), ctx.out / "rq3_tangent.csv", True)
    path_rows = transplant_paths(ctx)
    if path_rows:
        publish_csv(pd.DataFrame(path_rows), ctx.out / "rq3_paths.csv", True)


def tangent_coordinates(ctx: Context, task: str) -> List[dict]:
    """Log-map coordinates of the 8 standard FB centroids at their Karcher mean (no extra rollouts)."""
    cents = np.stack([centroid(ctx, m, task) for m in C.STANDARD_METHODS])
    mu = S.karcher_mean(cents)
    logs = np.stack([S.sphere_log(mu, c * np.linalg.norm(mu) / np.linalg.norm(c)) for c in cents])
    a, b = C.VIEW_A_PLANES["A"]
    e = S.plane_basis(logs[C.STANDARD_METHODS.index(a)], logs[C.STANDARD_METHODS.index(b)])
    coords = logs @ e.T
    return [{"task": task, "method": m, "t1": c[0], "t2": c[1], "off_plane": float(np.linalg.norm(lg - c @ e))} for m, c, lg in zip(C.STANDARD_METHODS, coords, logs)]


def transplant_paths(ctx: Context) -> List[dict]:
    """Top-k transplant path (k = 0, 1, 3, 6, all rules) of the primary pair in every View A plane, with measured J."""
    rows = []
    rec, rolls = read_optional(ctx.out / "rq2b_recovery.csv"), read_optional(ctx.out / "rq2b_rollouts.csv")
    if rec.empty:
        print("[rq3] no RQ2B output yet; transplant paths skipped", flush=True)
        return rows
    rollouts = pd.read_csv(ctx.out / "rq1_rollouts.csv")
    for (task, source, target), _ in rec[rec["source"] == C.FROZEN].groupby(["task", "source", "target"]):
        data = np.load(ctx.out / "rq2b" / f"{task}__{slug(source)}__{slug(target)}.npz")
        sub = rolls[(rolls["task"] == task) & (rolls["source"] == source) & (rolls["target"] == target)]
        for panel, chart in view_a_charts(ctx, task).items():
            for k in (0, *C.KS, ctx.spec.n_rules):
                if k == 0:
                    z, j = data["src"], proj_j(ctx, rollouts, task, source, "rho").mean()
                elif k == ctx.spec.n_rules:
                    z, j = data["tgt"], proj_j(ctx, rollouts, task, target, "rho").mean()
                else:
                    z, j = data[f"top{k}"], sub[sub["condition"] == f"top{k}"]["ret"].mean()
                coords, off = S.chart_coordinates(S.latent_of_vector(z.mean(0)), chart)
                rows.append({"task": task, "panel": panel, "source": source, "target": target, "k": k, "a": coords[0, 0], "b": coords[0, 1], "off_plane": float(off[0]), "J": float(j)})
    return rows


# ---------------------------------------------------------------------------------------------
# Plots, manifest and CLI
# ---------------------------------------------------------------------------------------------


def validate_plot_methods(exclude_plot_methods: Sequence[str]) -> Tuple[str, ...]:
    excluded = tuple(exclude_plot_methods)
    unknown = [m for m in excluded if m not in C.METHODS]
    if unknown:
        raise ValueError(f"Unknown method(s) in --exclude-plot-methods: {unknown}; expected subset of {list(C.METHODS)}")
    return excluded


def stage_plots(ctx: Context, args, exclude_plot_methods: Sequence[str] = ()) -> None:
    excluded = validate_plot_methods(exclude_plot_methods or getattr(args, "exclude_plot_methods", ()))
    fig = ctx.out / "figures"
    rho = {t: ctx.rho(t) for t in ctx.tasks}
    rec, points, cents, paths = (read_optional(ctx.out / name) for name in ("rq2b_recovery.csv", "rq3_points.csv", "rq3_centroids.csv", "rq3_paths.csv"))
    if args.skip_rq2b:
        rec = pd.DataFrame()
    prefix = "" if ctx.spec.domain == "walker" else f"{ctx.spec.domain}_"

    def filter_methods(df: pd.DataFrame) -> pd.DataFrame:
        return df[~df["method"].isin(excluded)] if excluded else df

    outputs = {
        "rq1_pareto.png": lambda p: plots.plot_rq1_pareto(filter_methods(pd.read_csv(ctx.out / "linear_probe.csv")), pd.read_csv(ctx.out / "null_linear.csv"), rho, p, tasks=ctx.tasks),
        "view_b.png": lambda p: plots.plot_view_b(filter_methods(pd.read_csv(ctx.out / "view_b_gradients.csv")), ctx.tasks, p, view_b_pairs=ctx.spec.view_b_pairs),
    }
    if len(rec):
        outputs["rq2b_recovery.png"] = lambda p: plots.plot_rq2b_recovery(rec, p, tasks=ctx.tasks)
    if not args.skip_view_a:
        for task in ctx.tasks:
            for panel in C.VIEW_A_PLANES:
                npz = ctx.out / "rq3" / f"{task}_{panel}.npz"
                if npz.exists():
                    outputs[f"view_a_{task}_{panel}.png"] = lambda p, npz=npz, task=task, panel=panel: plots.plot_view_a(task, panel, dict(np.load(npz)), points, cents, paths, p)
    for name, draw in outputs.items():
        publish(fig / f"{prefix}{name}", draw, True)
        print(f"[plots] {fig / f'{prefix}{name}'}", flush=True)
    if (ctx.out / "rq1_summary.csv").exists():
        rq2b = rq2b_outcome(rec, ctx.tasks, args.skip_rq2b)
        gate = stage_b_gate(pd.read_csv(ctx.out / "rq1_summary.csv"), len(rq2b["eligible_tasks"]), len(rq2b["passing_tasks"]) if rq2b["eligible_tasks"] else None)
        publish_json({"rq2b": rq2b, "stage_b_gate": gate}, ctx.out / "verdicts.json", True)
        print(f"[plots] Stage B gate: {gate}", flush=True)


def plan(tasks: Sequence[str], skip_rq2b: bool = False, skip_view_a: bool = False, n_env: int = len(C.EVAL_SEEDS)) -> Dict[str, int]:
    n_task = len(tasks)
    return {
        "rq1": n_task * len(C.METHODS) * C.N_LATENTS * len(C.ROLLOUT_POINTS) * n_env,
        "rq2a_learned_mf": n_task * len(C.TARGETS) * C.N_LATENTS * n_env,
        "rq2a_dispersion": n_task * len(C.DISPERSION_METHODS) * C.N_LATENTS * n_env,
        "rq2b_upper_bound": 0 if skip_rq2b else n_task * len(C.SOURCES) * C.N_LATENTS * len(C.KS) * (1 + C.N_UNIFORM + C.N_MASS_MATCHED + C.N_SVD) * n_env,
        "rq3_view_a_first_panel": 0 if skip_view_a else n_task * C.GRID**2 * n_env,
        "rq3_centroids": 0 if skip_view_a else n_task * len(C.STANDARD_METHODS) * n_env,
    }


def write_manifest(ctx: Context, args, argv: Sequence[str]) -> None:
    path = ctx.out / "manifest.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    cached = old.get("checkpoints", {})
    spec = ctx.spec
    expected_soft = {"expected_sha256": spec.soft_fb_sha256} if spec.soft_fb_sha256 else {}

    def checkpoint(name: str, ckpt: Path, extra: dict) -> dict:
        entry = cached.get(name, {})
        return entry if entry.get("path") == str(ckpt) else {"path": str(ckpt), "sha256": sha256(ckpt), **extra}

    hashes = {
        "fb": checkpoint("fb", spec.fb_ckpt, {"expected_sha256": spec.fb_sha256}),
        "soft_fb": checkpoint("soft_fb", spec.soft_fb_ckpt, expected_soft),
        "online_anfis": {t: {b.spec.latent_id: {"path": str(b.spec.source_path), "sha256": sha256(b.spec.source_path)} for b in ctx.learned[t]} for t in ctx.tasks},
    }
    command = "MUJOCO_GL=egl uv run python -m zero_shot_rl.analysis.posthoc_anfis_projection.run_stage_a " + " ".join(argv)
    manifest = {
        "git_sha": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "domain": spec.domain, "preset": spec.preset, "skip_rq2b": args.skip_rq2b, "skip_view_a": args.skip_view_a, "latents_dir": str(spec.latents_dir),
        "commands": [*old.get("commands", []), {"command": command, "stage": args.stage, "device": str(ctx.device), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}],
        "checkpoints": hashes, "rnd_dataset": str(spec.rnd_dataset), "reference_check": ctx.reference_check, "tasks": list(ctx.tasks), "env_seeds": list(ctx.eval_seeds),
        "planned_episodes": plan(ctx.tasks, args.skip_rq2b, args.skip_view_a, len(ctx.eval_seeds)),
    }
    tmp = path.with_name("manifest.partial.json")
    tmp.write_text(json.dumps(manifest, indent=2, default=float) + "\n")
    os.replace(tmp, path)


class _Parser(argparse.ArgumentParser):
    """Fills and validates the options whose defaults depend on ``--domain``."""

    def parse_args(self, args=None, namespace=None):
        ns = super().parse_args(args, namespace)
        spec = C.get_domain_spec(ns.domain, ns.preset)
        ns.out_dir = spec.default_out_dir if ns.out_dir is None else ns.out_dir
        ns.tasks = list(spec.tasks) if ns.tasks is None else ns.tasks
        unknown = [t for t in ns.tasks if t not in spec.tasks]
        if unknown:
            self.error(f"argument --tasks: {unknown} not in {ns.domain} tasks {list(spec.tasks)}")
        return ns


def build_parser() -> argparse.ArgumentParser:
    ap = _Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", choices=tuple(C.DOMAIN_SPECS), default="walker")
    ap.add_argument("--preset", choices=tuple(C.PRESETS), default="legacy", help="ANFIS basis and upstream artifacts")
    ap.add_argument("--stage", choices=(*STAGES, "all"), default="all")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and episode counts; no files, no rollouts")
    ap.add_argument("--resume", action="store_true", help="continue existing tables and replace derived files")
    ap.add_argument("--skip-rq2b", action="store_true", help="skip the rule transplant (RQ2B)")
    ap.add_argument("--skip-view-a", action="store_true", help="skip the View A return grids (stage rq3)")
    ap.add_argument("--eval-seeds-start", type=int, default=C.EVAL_SEEDS[0], help="first env seed of every rollout")
    ap.add_argument("--num-eval-seeds", type=int, default=len(C.EVAL_SEEDS))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", type=Path, help="default: the domain's output directory")
    ap.add_argument("--tasks", nargs="*", help="default: all tasks of the domain")
    ap.add_argument("--latents-dir", type=Path, help="default: the domain's merged latents directory")
    ap.add_argument("--soft-fb-ckpt", type=Path, help="default: the domain's Soft FB checkpoint; an override is not hash-checked")
    ap.add_argument("--rnd-dataset", type=Path, help="default: the domain's RND dataset path")
    ap.add_argument("--exclude-plot-methods", nargs="*", default=(), help="method names to omit from RQ1 Pareto and View B plots")
    return ap


def effective_spec(args) -> C.DomainSpec:
    """The domain's spec with the command-line path overrides applied."""
    spec = C.get_domain_spec(args.domain, args.preset)
    if args.latents_dir is not None:
        spec = replace(spec, latents_dir=args.latents_dir)
    if args.soft_fb_ckpt is not None:
        spec = replace(spec, soft_fb_ckpt=args.soft_fb_ckpt, soft_fb_sha256=None)
    if args.rnd_dataset is not None:
        spec = replace(spec, rnd_dataset=args.rnd_dataset)
    return spec


def main(argv: Optional[Sequence[str]] = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    validate_plot_methods(args.exclude_plot_methods)
    spec = effective_spec(args)
    eval_seeds = tuple(range(args.eval_seeds_start, args.eval_seeds_start + args.num_eval_seeds))
    stages = STAGES if args.stage == "all" else (args.stage,)
    if args.skip_view_a:
        if args.stage == "rq3":
            print("[rq3] View A is the whole rq3 stage and --skip-view-a is set; nothing to do")
            return
        stages = tuple(s for s in stages if s != "rq3")
    if args.dry_run:
        plan_json = {
            "domain": spec.domain, "stages": stages, "tasks": args.tasks, "out_dir": str(args.out_dir), "latents_dir": str(spec.latents_dir),
            "skip_rq2b": args.skip_rq2b, "skip_view_a": args.skip_view_a, "env_seeds": list(eval_seeds),
            "planned_episodes": plan(args.tasks, args.skip_rq2b, args.skip_view_a, len(eval_seeds)),
        }
        print(json.dumps(plan_json, indent=2))
        return
    device = torch.device(args.device)
    ctx = build_context(args.out_dir, args.resume, device, args.tasks, spec, eval_seeds)
    run = {
        "linear": stage_linear,
        "rq1": stage_rq1,
        "rq2": stage_rq2,
        "rq3": stage_rq3,
        "plots": lambda c, a: stage_plots(c, a, exclude_plot_methods=a.exclude_plot_methods),
    }
    for stage in stages:
        run[stage](ctx, args)
    write_manifest(ctx, args, argv)


if __name__ == "__main__":
    main()
