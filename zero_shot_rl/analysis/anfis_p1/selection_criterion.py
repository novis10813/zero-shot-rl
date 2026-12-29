"""Task 1.4 (CPU only): do MF coverage or cross-sensor coupling predict channel_zero against rule_zero on Walker?

    uv run python -m zero_shot_rl.analysis.anfis_p1.selection_criterion

Needs the Task 1.1 rollouts and the Task 1.3 Walker cells. The masked rule set of each (task, seed) is the one
Task 1.3 edited; the states are that checkpoint's rollouts.

C_max: rollout win share of the broadest (largest sigma) active term on the primary sensor. A term is active when an
active rule uses it. The largest win share of any active term is reported next to it as ``max_win_share``.
H_cross: over the masked rules, the firing-weighted variance of the centered linear terms W_kd (x_d - x_bar_kd),
summed over sensors that channel_zero does not zero, divided by the sum over all sensors.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import torch
from scipy.stats import spearmanr

from zero_shot_rl.analysis.anfis_p1 import config as C
from zero_shot_rl.analysis.anfis_p1.common import (
    csv_text,
    git_state,
    load_rule_model,
    markdown_table,
    publish_json,
    publish_text,
)
from zero_shot_rl.analysis.anfis_p1.if_then import load_rollout, physical_consequent, rollout_path
from zero_shot_rl.analysis.anfis_p1.run_editing import load_cells, per_seed
from zero_shot_rl.analysis.anfis_semantic_viz.table import physical_terms
from zero_shot_rl.latent.anfis import ANFIS
from zero_shot_rl.provenance import sha256


def coverage(model: ANFIS, sensors: np.ndarray, sensor: int) -> Tuple[float, float]:
    """(C_max, max_win_share) of one sensor's active terms."""
    centers, sigmas, _, _, _ = physical_terms(model)
    with torch.no_grad():
        w_sum = model.firing_weights(torch.as_tensor(sensors, dtype=torch.float32)).sum(0)
    active = sorted({int(t) for t in model.rule_indices[w_sum > C.ACTIVE_MIN, sensor]})
    logit = -0.5 * ((sensors[:, sensor, None].astype(np.float64) - centers[sensor]) / sigmas[sensor]) ** 2
    wins = np.bincount(logit.argmax(1), minlength=len(centers[sensor])) / len(sensors)
    broadest = max(active, key=lambda t: sigmas[sensor][t])
    return float(wins[broadest]), float(wins[active].max())


def cross_coupling(model: ANFIS, sensors: np.ndarray, masked: Sequence[int], target: Sequence[int]) -> float:
    """Off-target share of the masked rules' firing-weighted consequent variance; nan when nothing is masked."""
    x = np.asarray(sensors, dtype=np.float64)
    with torch.no_grad():
        w = model.firing_weights(torch.as_tensor(sensors, dtype=torch.float32)).double().numpy()[:, list(masked)]
    slope = physical_consequent(model)[0][list(masked)]
    mass = w.sum(0)
    center = (w.T @ x) / np.maximum(mass, 1e-12)[:, None]
    var = (w.T @ x**2) / np.maximum(mass, 1e-12)[:, None] - center**2
    per_sensor = (mass[:, None] * slope**2 * np.clip(var, 0.0, None)).sum(0)
    total = per_sensor.sum()
    off = [d for d in range(x.shape[1]) if d not in set(target)]
    return float(per_sensor[off].sum() / total) if total > 0 else float("nan")


def _rho(a: Sequence[float], b: Sequence[float]) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b)[0])


def correlations(rows: Sequence[dict]) -> Tuple[List[dict], dict]:
    """Pooled and within-task Spearman rho, and the pre-registered verdict per predictor."""
    tasks = list(dict.fromkeys(r["task"] for r in rows))
    table, verdict = [], {}
    for predictor, sign in (("c_max", 1.0), ("h_cross", -1.0)):
        rhos = {}
        for scope in ("pooled", *tasks):
            picked = [r for r in rows if scope in ("pooled", r["task"])]
            rhos[scope] = _rho([r[predictor] for r in picked], [sign * r["delta_edit"] for r in picked])
            table.append({"predictor": predictor, "against": "delta_edit" if sign > 0 else "-delta_edit",
                          "scope": scope, "n": len(picked), "rho": rhos[scope]})
        verdict[predictor] = bool(rhos["pooled"] >= C.SPEARMAN_GATE and all(rhos[t] > 0 for t in tasks))
    verdict["criterion_supported"] = verdict["c_max"] or verdict["h_cross"]
    return table, verdict


def _scatter(path: Path, rows: Sequence[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if path.exists():
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, predictor in zip(axes, ("c_max", "h_cross")):
        for task in dict.fromkeys(r["task"] for r in rows):
            picked = [r for r in rows if r["task"] == task]
            ax.scatter([r[predictor] for r in picked], [r["delta_edit"] for r in picked], label=task, s=18)
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_xlabel(predictor)
        ax.set_ylabel("delta_edit")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rollouts", type=Path, default=C.ROLLOUT_DIR)
    ap.add_argument("--editing", type=Path, default=C.EDITING_DIR / "walker")
    ap.add_argument("--out", type=Path, default=C.SELECTION_DIR)
    ap.add_argument("--anfis-root", type=Path, help="condition dir of checkpoints (default: T6.5)")
    args = ap.parse_args()
    domain = C.DOMAINS["walker"]
    cells = {(c["task"], c["ft_seed"]): c for c in load_cells(args.editing)}
    missing = [(t, s) for t in domain.tasks for s in C.FT_SEEDS if (t, s) not in cells]
    if missing:
        raise SystemExit(f"{len(missing)} Walker editing cells are missing under {args.editing}, first {missing[0]}")
    arms = per_seed([row for c in cells.values() for row in c["rows"]])

    rows = []
    for task, spec in domain.tasks.items():
        primary = domain.sensor_names.index(spec.primary)
        target = [domain.sensor_names.index(n) for n in spec.channel_sensors]
        for seed in C.FT_SEEDS:
            ckpt = C.anfis_ckpt(domain.name, task, seed, anfis_root=args.anfis_root)
            if cells[(task, seed)]["anfis_sha256"] != sha256(ckpt):
                raise ValueError(f"{task} ft{seed}: the editing cell was not computed from {ckpt}")
            model, _ = load_rule_model(domain, task, seed, ckpt)
            arrays = load_rollout(rollout_path(args.rollouts, domain.name, task, seed), ckpt)
            sensors = arrays["sensors"].reshape(-1, len(domain.sensors))
            c_max, max_win = coverage(model, sensors, primary)
            supp = {a: arms[(task, seed)][a]["suppression"] for a in ("channel_zero", "rule_zero")}
            rows.append({
                "task": task, "ft_seed": seed, "c_max": c_max, "max_win_share": max_win,
                "h_cross": cross_coupling(model, sensors, cells[(task, seed)]["selected_rules"], target),
                "supp_channel_zero": supp["channel_zero"], "supp_rule_zero": supp["rule_zero"],
                "delta_edit": supp["channel_zero"] - supp["rule_zero"],
            })
    table, verdict = correlations(rows)
    publish_text(args.out / "predictors.csv", csv_text(rows))
    publish_text(args.out / "spearman.csv", csv_text(table))
    keys = list(table[0])
    publish_text(args.out / "spearman.md", "\n\n".join([
        "# Task 1.4: channel_zero against rule_zero",
        "delta_edit is supp_channel_zero minus supp_rule_zero.",
        markdown_table(keys, [[r[k] for k in keys] for r in table]),
        f"Pre-registered criterion supported: {verdict['criterion_supported']} "
        f"(C_max {verdict['c_max']}, H_cross {verdict['h_cross']}).",
    ]) + "\n")
    _scatter(args.out / "scatter.png", rows)
    publish_json(args.out / "manifest.json", {**git_state(), "verdict": verdict, "editing": str(args.editing)})
    print(verdict)


if __name__ == "__main__":
    main()
