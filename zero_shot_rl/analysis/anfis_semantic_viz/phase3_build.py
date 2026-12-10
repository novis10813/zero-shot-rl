"""Build the 80 IF...THEN tables (4 tasks x 2 latent kinds x 10 ANFIS seeds) and a summary of their checks."""

from __future__ import annotations

import csv

import torch

from zero_shot_rl.analysis.anfis_semantic_viz.loaders import load_all_anfis, load_fb_agent
from zero_shot_rl.analysis.anfis_semantic_viz.paths import ANALYZED_SEED, ARTIFACT_ROOT, TASKS
from zero_shot_rl.analysis.anfis_semantic_viz.rollout import load_rollout
from zero_shot_rl.analysis.anfis_semantic_viz.states import KINDS, build_task_set, rollout_files
from zero_shot_rl.analysis.anfis_semantic_viz.table import build_rule_table, to_markdown

OUT = ARTIFACT_ROOT / "anfis-semantic-viz" / "tables"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    agent = load_fb_agent(torch.device("cpu"))
    models = load_all_anfis()
    summary = []
    for task in TASKS:
        for kind in KINDS:
            states = build_task_set(agent, task, kind)
            sources = []
            for p in rollout_files(task, kind):
                _, m = load_rollout(p)
                sources.append(f"{m['source_key']}#{m['latent_sha256'][:8]}")
            md = [f"# {task} / {kind}: IF...THEN tables (top rules; the full 36-rule table is in the csv file of the same name)\n"]
            for seed in (ANALYZED_SEED,):
                model, meta = models[(task, seed)]
                executed = meta["z_r" if kind == "zr" else "z"].float()
                t = build_rule_table(model, states, task, kind, seed, executed)
                with open(OUT / f"{task}_{kind}_s{seed}.csv", "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(t.rows[0]))
                    w.writeheader()
                    w.writerows(t.rows)
                md.append(to_markdown(t, sources))
                c = t.checks
                row = {
                    "task": task,
                    "kind": kind,
                    "seed": seed,
                    "n_states": len(states),
                    "table_max_abs_error": c["table_max_abs_error"],
                    "top_m": c["top_m"],
                    "top_m_importance_share": round(c["top_m_importance_share"], 3),
                    "top_m_support_share": round(c["top_m_support_share"], 3),
                    "angle_z_S_vs_executed_deg": round(c["angle_z_S_vs_executed_deg"], 1),
                }
                for name, d in c["direction"].items():
                    row[f"slope_{name}"] = round(d["mean_slope"], 3)
                row["n_overlap_flagged_sensors"] = sum(q["overlap_flag"] for q in t.sensor_quality)
                summary.append(row)
            (OUT / f"{task}_{kind}.md").write_text("\n".join(md))
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"wrote {len(summary)} tables to {OUT}")
    print("max table error:", max(r["table_max_abs_error"] for r in summary))
    for r in summary:
        print(r)


if __name__ == "__main__":
    main()
