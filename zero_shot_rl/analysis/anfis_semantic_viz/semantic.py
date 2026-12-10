"""Measurements behind the "What each task is made of" reading in report section 2.1.

For every rule of the seed-1000 ANFIS on a task's rollout states under z_ft it prints
  strongest  share of states in which the rule has the largest strength of the 36,
  where      strength-weighted mean state (height, upright, velocity, angmomentum),
  value      the rule's THEN output at that mean state,
  then       slope times the visited 5th-95th percentile range of each sensor (output units).

    PYTHONPATH=. uv run python -m zero_shot_rl.analysis.anfis_semantic_viz.semantic [--all]
"""

from __future__ import annotations

import argparse
import csv

import numpy as np
import torch

from zero_shot_rl.analysis.anfis_semantic_viz.paths import ANALYZED_SEED, SENSORS, TASKS, anfis_ckpt
from zero_shot_rl.analysis.anfis_semantic_viz.rollout import load_rollout
from zero_shot_rl.analysis.anfis_semantic_viz.states import rollout_files
from zero_shot_rl.latent.anfis import load_anfis

SHORT = ("height", "upright", "velocity", "angmom")
TOP = 5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="print all 36 rules instead of the top ones")
    args = ap.parse_args()
    for task in TASKS:
        model, _ = load_anfis(anfis_ckpt(task, ANALYZED_SEED))
        model.eval()
        sensors = np.concatenate([load_rollout(p)[0]["sensors"].reshape(-1, 4) for p in rollout_files(task, "zft")])
        with torch.no_grad():
            w = model.firing_weights(torch.as_tensor(sensors)).numpy()
        span = np.percentile(sensors, 95, 0) - np.percentile(sensors, 5, 0)
        strongest = np.bincount(w.argmax(1), minlength=w.shape[1]) / len(w)
        rows = list(csv.DictReader(open(f"docs/anfis-semantic-viz/tables/{task}_zft_s{ANALYZED_SEED}.csv")))
        by_index = {int(r["stored_index"]): r for r in rows}
        keep = set(range(w.shape[1])) if args.all else (
            {int(r["stored_index"]) for r in rows[:TOP]} | set(np.argsort(-strongest)[:TOP].tolist())
        )
        print(f"== {task}: mean of the largest rule strength {w.max(1).mean():.3f} (uniform {1 / w.shape[1]:.3f})")
        for k in sorted(keep, key=lambda k: -strongest[k]):
            r = by_index[k]
            slope = np.array([float(r[f"{s}_slope"]) for s in SENSORS])
            where = (w[:, k : k + 1] * sensors).sum(0) / w[:, k].sum()
            value = float(slope @ where + float(r["intercept"]))
            then = slope * span
            order = np.argsort(-np.abs(then))
            print(
                f"  {r['rank_tuple']}  strongest {strongest[k]:.0%}  importance {float(r['importance_deg']):.1f} deg  "
                f"where " + ", ".join(f"{SHORT[i]} {where[i]:.2f}" for i in range(4))
                + f"  value {value:+.2f}  then " + ", ".join(f"{SHORT[i]} {then[i]:+.2f}" for i in order)
            )


if __name__ == "__main__":
    main()
