"""Phase 2 report: angle between z computed on the rollout states and the executed latent, 40 x 2 rows."""

from __future__ import annotations

import csv

import torch

from zero_shot_rl.analysis.anfis_semantic_viz.loaders import load_all_anfis, load_fb_agent
from zero_shot_rl.analysis.anfis_semantic_viz.paths import ANALYZED_SEED, ARTIFACT_ROOT, TASKS
from zero_shot_rl.analysis.anfis_semantic_viz.states import KINDS, build_task_set
from zero_shot_rl.analysis.anfis_semantic_viz.zspace import latent_on
from zero_shot_rl.latent.geometry import angle_deg


def main() -> None:
    agent = load_fb_agent(torch.device("cpu"))
    models = load_all_anfis()
    out = ARTIFACT_ROOT / "anfis-semantic-viz" / "phase2_angles.csv"
    rows = []
    for task in TASKS:
        for kind in KINDS:
            states = build_task_set(agent, task, kind)
            for seed in (ANALYZED_SEED,):
                model, meta = models[(task, seed)]
                executed = meta["z_r" if kind == "zr" else "z"].float()
                rows.append(
                    {
                        "task": task,
                        "state_set": kind,
                        "ft_seed": seed,
                        "n_states": len(states),
                        "angle_z_S_vs_executed_deg": round(angle_deg(latent_on(model, states), executed), 2),
                    }
                )
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")
    for task in TASKS:
        for kind in KINDS:
            a = [r["angle_z_S_vs_executed_deg"] for r in rows if r["task"] == task and r["state_set"] == kind]
            print(f"{task:6s} {kind:4s} angle(z_S, executed): min {min(a):6.1f}  median {sorted(a)[len(a)//2]:6.1f}  max {max(a):6.1f}")


if __name__ == "__main__":
    main()
