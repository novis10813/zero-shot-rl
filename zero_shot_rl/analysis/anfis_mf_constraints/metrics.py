"""Table-6 returns and membership-function health of every arm."""

from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
import yaml

from zero_shot_rl.analysis.anfis_mf_constraints.if_then import physical_terms
from zero_shot_rl.analysis.anfis_mf_constraints.study import DOMAINS, Arm, Reference
from zero_shot_rl.analysis.table6_aggregate import aggregate, load_scores, select_checkpoint
from zero_shot_rl.inference import iqm
from zero_shot_rl.latent.geometry import angle_deg, latent_from_sum
from zero_shot_rl.latent.anfis import rule_contributions
from zero_shot_rl.latent.mf_audit import audit_anfis_mf

DEAD_MEAN_FIRING = 1e-3


def load_returns(arm: Arm, artifacts: Path):
    """`(steps, scores [seeds, steps, tasks], zr [seeds, tasks])` from each seed's table6 CSVs."""
    tasks = list(DOMAINS[arm.domain].tasks)
    frames = [load_scores(arm.run_dir(artifacts, seed) / "table6.csv") for seed in arm.seeds]
    steps = frames[0].index
    if not all(frame.index.equals(steps) for frame in frames):
        raise ValueError(f"{arm.key}: seeds do not share eval steps")
    scores = np.stack([frame[tasks].to_numpy() for frame in frames])
    zr = np.stack([
        pd.read_csv(arm.run_dir(artifacts, seed) / "baseline_table6.csv").iloc[0][tasks].to_numpy(dtype=float)
        for seed in arm.seeds
    ])
    return steps.to_numpy(), scores, zr


def summarize_returns(arm: Arm, artifacts: Path, seeds: Sequence[int] = ()) -> Dict[str, Any]:
    """Table-6 aggregation: task mean over seeds, IQM over tasks, `select` is the best checkpoint."""
    if seeds:
        arm = replace(arm, seeds=tuple(seeds))
    steps, scores, zr = load_returns(arm, artifacts)
    curve = aggregate(scores)
    best = select_checkpoint(steps, curve)
    per_seed = [iqm(row) for row in scores[:, -1]]
    per_seed_select = [iqm(row) for row in scores[:, best]]
    return {
        "arm": arm.key,
        "label": arm.label,
        "domain": arm.domain,
        "grid": arm.grid,
        "seeds": list(arm.seeds),
        "tasks": list(DOMAINS[arm.domain].tasks),
        "select_step": int(steps[best]),
        "select_iqm": float(curve[best]),
        "final_iqm": float(curve[-1]),
        "select_task_means": scores[:, best].mean(0).tolist(),
        "final_task_means": scores[:, -1].mean(0).tolist(),
        "final_task_mean": float(scores[:, -1].mean()),
        "per_seed_final_iqm": per_seed,
        "per_seed_select_iqm": per_seed_select,
        "per_seed_final_mean": float(np.mean(per_seed)),
        "per_seed_final_std": float(np.std(per_seed, ddof=1)),
        "final_scores": scores[:, -1].tolist(),
        "zr_iqm": iqm(zr.mean(0)),
        "zr_task_means": zr.mean(0).tolist(),
    }


def paired_difference(a: Dict[str, Any], b: Dict[str, Any], reps: int = 10_000) -> Dict[str, Any]:
    """Seed-paired difference `a - b` of per-seed final IQM with a 95% bootstrap interval over seeds."""
    if a["seeds"] != b["seeds"]:
        raise ValueError(f"{a['arm']} and {b['arm']} ran different seeds")
    diff = np.array(a["per_seed_final_iqm"]) - np.array(b["per_seed_final_iqm"])
    rng = np.random.default_rng(0)
    boot = diff[rng.integers(0, len(diff), (reps, len(diff)))].mean(1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return {
        "a": a["arm"], "b": b["arm"], "seeds": len(diff), "mean": float(diff.mean()),
        "low": float(low), "high": float(high), "wins": int((diff > 0).sum()),
    }


def audit_model(model, meta: Dict[str, Any], reference: Reference) -> Dict[str, float]:
    """MF audit of one saved ANFIS on the reference states."""
    report = audit_anfis_mf(model, reference.sensors)
    mean_firing = model.firing_weights(reference.sensors).double().mean(0)
    pairs = sum(m - 1 for m in model.term_counts)
    u_sum = rule_contributions(model, reference.sensors, reference.backward).sum(0)
    return {
        "order_violations": report["order_violations"],
        "adjacent_pairs": pairs,
        "sigma_collapse_frac": report["sigma_collapse_frac"],
        "sigma_blowup_frac": report["sigma_blowup_frac"],
        "dead_rule_frac": report["dead_rule_frac"],
        "dead_rule_mean_frac": float((mean_firing < DEAD_MEAN_FIRING).double().mean()),
        "effective_rules": report["effective_rules_dataset"],
        "effective_rule_frac": report["effective_rules_dataset"] / model.num_rules,
        "coverage_p05": report["coverage_p05"],
        "max_adj_overlap": report["max_adj_overlap"],
        # how far the latent rebuilt on the reference states is from the one the run executed
        "z_reference_angle_deg": angle_deg(latent_from_sum(u_sum), meta["z"]),
    }


def median_seed(summary: Dict[str, Any], task: str) -> int:
    """Seed with the lower-median final score on `task`; ties go to the lowest seed."""
    column = summary["tasks"].index(task)
    ranked = sorted((row[column], seed) for seed, row in zip(summary["seeds"], summary["final_scores"]))
    return ranked[(len(ranked) - 1) // 2][1]


def summarize_health(
    arm: Arm, artifacts: Path, reference: Reference, kind: str, seeds: Sequence[int] = ()
) -> Dict[str, Any]:
    """Pool `audit_model` over every seed and task of an arm."""
    if seeds:
        arm = replace(arm, seeds=tuple(seeds))
    rows: List[Dict[str, float]] = []
    for seed in arm.seeds:
        for task in DOMAINS[arm.domain].tasks:
            model, meta = arm.load_model(artifacts, seed, task, kind)
            rows.append(audit_model(model, meta, reference))
    frame = pd.DataFrame(rows)
    out: Dict[str, Any] = {"arm": arm.key, "kind": kind, "models": len(frame)}
    out.update({key: float(value) for key, value in frame.mean().items()})
    out["order_violations"] = int(frame["order_violations"].sum())
    out["adjacent_pairs"] = int(frame["adjacent_pairs"].sum())
    out["models_with_violation"] = int((frame["order_violations"] > 0).sum())
    return out


def center_spread(arm: Arm, artifacts: Path, task: str) -> List[Dict[str, Any]]:
    """Across seeds, the physical center of the n-th lowest term of each sensor."""
    models = [arm.load_model(artifacts, seed, task)[0] for seed in arm.seeds]
    out = []
    for i, name in enumerate(models[0].sensor_names):
        centers = np.sort(np.stack([physical_terms(m)[i].centers for m in models]), axis=1)
        for rank, column in enumerate(centers.T):
            out.append({"sensor": name, "rank": rank, "median": float(np.median(column)),
                        "std": float(column.std(ddof=1))})
    return out


def run_record(arm: Arm, artifacts: Path, seed: int) -> Dict[str, Any]:
    """Provenance of one run and whether it produced every expected output."""
    run = arm.run_dir(artifacts, seed)
    tasks = DOMAINS[arm.domain].tasks
    provenance = yaml.safe_load((run / "config_resolved.yaml").read_text())["provenance"]
    lines = dict(line.split(": ", 1) for line in (run / "provenance.txt").read_text().splitlines() if ": " in line)
    finished = (
        "finished_utc" in lines
        and len(load_scores(run / "table6.csv")) == 21
        and all((run / "models" / f"{task}_{kind}.pt").is_file() for task in tasks for kind in ("best", "final"))
    )
    return {
        "arm": arm.key,
        "seed": seed,
        "finished": finished,
        "commit": lines.get("commit", ""),
        "host": lines.get("host", ""),
        "checkpoint": provenance["checkpoint"],
        "checkpoint_sha256": provenance["checkpoint_sha256"],
    }
