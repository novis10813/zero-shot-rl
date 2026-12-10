"""Numeric IF-THEN tables for report section 2.1: the top-3 rollout-importance rules of each task and the two rules removed
in the rule-removal videos, with importance on both state sets and the returns from the video run.

    PYTHONPATH=. uv run python -m zero_shot_rl.analysis.anfis_semantic_viz.report_rules
"""
import csv

import numpy as np
import torch

from zero_shot_rl.analysis.anfis_semantic_viz.rule_meanings import MEANINGS
from zero_shot_rl.analysis.anfis_semantic_viz.paths import ANALYZED_SEED, ARTIFACT_ROOT, SENSORS, TASKS, anfis_ckpt
from zero_shot_rl.latent.anfis import rule_contributions
from zero_shot_rl.latent.geometry import angle_deg, latent_from_sum
from zero_shot_rl.latent.anfis import load_anfis

D = "docs/anfis-semantic-viz/tables"
V = ARTIFACT_ROOT / "anfis-semantic-viz" / "ablation_videos"
def main() -> None:
    ref = np.load(V / "reference_set.npz")
    sens, back = torch.as_tensor(ref["sensors"]), torch.as_tensor(ref["backward"])
    vid = list(csv.DictReader(open(V / "summary.csv")))
    SH = {"torso_height": "height", "torso_upright": "upright", "horizontal_velocity": "velocity", "angmomentum": "angmom"}

    def g(x):
        return f"{x:.3g}"

    for task in TASKS:
        rows = list(csv.DictReader(open(f"{D}/{task}_zft_s1000.csv")))
        model, _ = load_anfis(anfis_ckpt(task, ANALYZED_SEED))
        model.eval()
        u = rule_contributions(model, sens, back)
        z = latent_from_sum(u.sum(0))
        imp_ref = {k: angle_deg(z, latent_from_sum(u.sum(0) - u[k])) for k in range(36)}
        rank_ref = {k: i + 1 for i, k in enumerate(sorted(imp_ref, key=lambda k: -imp_ref[k]))}
        removed = {int(r["removed_rule_stored_index"]): r for r in vid if r["task"] == task and r["removed_rule_stored_index"]}
        full = next(r for r in vid if r["task"] == task and r["variant"] == "full")
        pick = [r for i, r in enumerate(rows) if i < 3 or int(r["stored_index"]) in removed]
        print(f"\n**{task}**\n")
        print("| Rule | IF height (m) | IF upright | IF velocity (m/s) | IF angmom | THEN output = | Importance on rollout states (rank) | Importance on reference states (rank) | Support | Return with rule removed (full z: " + full["mean_return_5_jittered_z"] + " [" + full["min_max_of_5_jittered_means"] + "]; video " + full["video_return"] + ", seed " + full["env_seed"] + ") |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for i, r in enumerate(rows):
            if r not in pick:
                continue
            k = int(r["stored_index"])
            ifs = [f"{g(float(r[s+'_center']))} ± {g(float(r[s+'_sigma']))}" for s in SENSORS]
            terms = " ".join(f"{float(r[s+'_slope']):+.2g}·{SH[s]}" for s in SENSORS if abs(float(r[s+'_slope'])) * 1 >= 0.01)
            then = f"{terms} {float(r['intercept']):+.2f}"
            rem = f"{removed[k]['mean_return_5_jittered_z']} [{removed[k]['min_max_of_5_jittered_means']}]; video {removed[k]['video_return']}" if k in removed else ""
            print(f"| **{MEANINGS[(task, r['rank_tuple'])][0]}** (`{r['rank_tuple']}`) | " + " | ".join(ifs) + f" | {then} | {float(r['importance_deg']):.1f}° ({i+1}) | {imp_ref[k]:.1f}° ({rank_ref[k]}) | {float(r['support']):.3f} | {rem} |")


if __name__ == "__main__":
    main()
