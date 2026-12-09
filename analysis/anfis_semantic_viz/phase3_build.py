"""Build the 80 IF...THEN tables (4 tasks x 2 latent kinds x 10 ANFIS seeds) and a summary of their checks."""

from __future__ import annotations

import csv

import torch

from analysis.anfis_semantic_viz.loaders import load_all_anfis, load_fb_agent
from analysis.anfis_semantic_viz.paths import ARTIFACT_ROOT, FT_SEEDS, TASKS
from analysis.anfis_semantic_viz.rollout import load_rollout
from analysis.anfis_semantic_viz.states import KINDS, build_task_set, rollout_files
from analysis.anfis_semantic_viz.table import build_rule_table, to_markdown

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
            md = [f"# {task} / {kind}: IF...THEN tables (top rules per seed; full tables in the csv files)\n"]
            for seed in FT_SEEDS:
                model, meta = models[(task, seed)]
                executed = meta["z_r" if kind == "zr" else "z"].float()
                t = build_rule_table(model, states, task, kind, seed, executed)
                with open(OUT / f"{task}_{kind}_s{seed}.csv", "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(t.rows[0]))
                    w.writeheader()
                    w.writerows(t.rows)
                md.append(to_markdown(t, sources))
                c = t.checks
                summary.append(
                    {
                        "task": task,
                        "kind": kind,
                        "seed": seed,
                        "table_max_abs_error": c["table_max_abs_error"],
                        "top_m": c["top_m"],
                        "angle_deg": round(c["angle_z_S_vs_executed_deg"], 1),
                        "n_expected_agree": sum(d["agrees"] for d in c["direction"].values() if d["expected_increasing"]),
                        "n_expected": sum(d["expected_increasing"] for d in c["direction"].values()),
                        "n_overlap_flagged_sensors": sum(q["overlap_flag"] for q in t.sensor_quality),
                    }
                )
            (OUT / f"{task}_{kind}.md").write_text("\n".join(md))
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"wrote {len(summary)} tables to {OUT}")
    print("max table error:", max(r["table_max_abs_error"] for r in summary))
    for task in TASKS:
        for kind in KINDS:
            rs = [r for r in summary if r["task"] == task and r["kind"] == kind]
            print(
                f"{task:6s} {kind:4s} direction agree {sum(r['n_expected_agree'] for r in rs)}/{sum(r['n_expected'] for r in rs)}"
                f"  top_m median {sorted(r['top_m'] for r in rs)[len(rs)//2]}"
                f"  seeds with an overlap-flagged sensor {sum(r['n_overlap_flagged_sensors'] > 0 for r in rs)}/10"
            )


if __name__ == "__main__":
    main()
