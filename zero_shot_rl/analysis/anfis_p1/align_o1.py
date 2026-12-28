"""Task 1.2 (CPU only): state the rules that O1 rule_zero masked as physical IF-THEN statements.

State source: the v2 reference set (10k RND transitions), the states the O1 predicate was evaluated on. The masked
rules are recomputed with the O1 code and must equal the ones recorded in the O1 manifest.

    uv run python -m zero_shot_rl.analysis.anfis_p1.align_o1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from zero_shot_rl.analysis.anfis_p1 import config as C
from zero_shot_rl.analysis.anfis_p1.common import (
    csv_text,
    git_state,
    markdown_table,
    publish_json,
    publish_text,
)
from zero_shot_rl.analysis.anfis_p1.if_then import Analysis, analyse, if_text, legend, rule_record, then_text
from zero_shot_rl.analysis.anfis_safety_v2 import config as V2
from zero_shot_rl.analysis.anfis_safety_v2.decomposition import rule_dictionary, select_rules_by_threshold
from zero_shot_rl.latent.anfis import load_anfis
from zero_shot_rl.provenance import sha256

TOP_MASKED = 3
BEHAVIOUR_ARMS = ("full", "channel_zero", "rule_zero")


def masked_rules(model, sensors: torch.Tensor, backward: torch.Tensor, domain: C.Domain, task: str) -> List[int]:
    """The O1 selection, computed exactly as run_o1 does."""
    _, _, x_bar, w_sum = rule_dictionary(model, sensors, backward)
    col = domain.sensor_names.index(V2.PRIMARY[task])
    selected = select_rules_by_threshold(x_bar, w_sum, col, V2.O1_THRESHOLDS[task], V2.O1_ACTIVE_MIN)
    return [int(i) for i in selected.nonzero().flatten()]


def render(domain: C.Domain, table: pd.DataFrame, info: Dict[str, dict], analyses: Dict[str, Analysis], source: str) -> str:
    behaviour, compact, slopes, appendix = [], [], [], []
    for task, a in analyses.items():
        sensor = V2.PRIMARY[task]
        col = domain.sensor_names.index(sensor)
        masked = [a.rules[k] for k in info[task]["masked"]]
        arms = table[table.task == task].set_index("arm")
        for arm in BEHAVIOUR_ARMS:
            r = arms.loc[arm]
            behaviour.append([
                task, arm, sensor, f"{r.target_before_200_250:.2f}", f"{r.target_after_300_500:.2f}",
                f"{r.height_after_300_500:.2f}", f"{r.upright_after_300_500:.2f}", f"{r.return_mean:.0f}",
            ])
        ranked = sorted(masked, key=lambda r: -r.importance_deg)
        for r in ranked[:TOP_MASKED]:
            compact.append([task, r.index, if_text(r, domain), "THEN " + then_text(r, domain),
                            f"{r.slope[col]:+.3g}", f"{r.share:.3f}"])
        signs = np.array([r.slope[col] for r in masked])
        weight = np.array([r.share for r in masked])
        slopes.append([
            task, str(info[task]["predicate"]), f"{len(masked)} of {sum(r.active for r in a.rules)}", f"{weight.sum():.2f}",
            f"{int((signs > 0).sum())} / {int((signs < 0).sum())}", f"{(weight * signs).sum() / weight.sum():+.3g}",
        ])
        appendix.append(f"### {task} (ANFIS seed ft{info[task]['seed']}, {len(masked)} masked rules)\n\n" + markdown_table(
            ["Rule", "IF", "THEN", "Importance (deg)", "Firing share"],
            [[r.index, if_text(r, domain), "THEN " + then_text(r, domain), f"{r.importance_deg:.2f}", f"{r.share:.3f}"]
             for r in ranked],
        ))
    return "\n\n".join([
        "# Task 1.2: O1 masked rules as IF-THEN statements",
        f"State source: {source}. These are not rollout states, so the IF intervals describe the reference set. "
        "Behaviour numbers are the recorded O1 results (10 env seeds, switch at step 250). "
        "A behaviour change belongs to the whole masked set, not to any single rule.",
        legend(domain),
        "## Which rules were masked",
        markdown_table(
            ["Task", "Predicate on firing center", "Masked of active", "Masked firing share",
             "Positive / negative slope", "Firing-weighted slope"], slopes),
        "The slope columns are the THEN slope on the suppressed sensor (the predicate sensor).",
        "## Behaviour change after step 250",
        markdown_table(
            ["Task", "Arm", "Sensor", "Before (200-250)", "After (300-500)", "Height after", "Upright after", "Return"],
            behaviour),
        f"## Top {TOP_MASKED} masked rules per task",
        markdown_table(["Task", "Rule", "IF", "THEN", "Slope on sensor", "Firing share"], compact),
        "## Appendix",
        *appendix,
    ]) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--o1-dir", type=Path, default=C.O1_DIR)
    ap.add_argument("--reference-set", type=Path, default=C.V2_REFERENCE)
    ap.add_argument("--out", type=Path, default=C.TASK12_DIR)
    ap.add_argument("--anfis-root", type=Path, help="condition dir of the checkpoints O1 used (default: T6.5)")
    args = ap.parse_args()
    domain = C.DOMAINS["walker"]
    table = pd.read_csv(args.o1_dir / "o1_suppression_table.csv")
    manifest = json.loads((args.o1_dir / "manifest.json").read_text())
    ref = np.load(args.reference_set)
    sensors, backward = torch.as_tensor(ref["sensors"]), torch.as_tensor(ref["backward"])

    analyses, info, records = {}, {}, []
    for task in domain.tasks:
        recorded = manifest["anfis"][task]
        path = C.anfis_ckpt("walker", task, recorded["seed"], anfis_root=args.anfis_root)
        if sha256(path) != recorded["sha256"]:
            raise RuntimeError(f"{task}: {path} is not the checkpoint O1 used")
        model, _ = load_anfis(path)
        masked = masked_rules(model, sensors, backward, domain, task)
        expected = manifest["tasks"][task]["selected_rules"]
        if masked != expected:
            raise RuntimeError(f"{task}: recomputed mask {masked} differs from the O1 manifest {expected}")
        a = analyse(model, ref["sensors"], ref["backward"], domain)
        if a.recon_error >= C.RECON_GATE_TABLE:
            raise RuntimeError(f"{task}: centered IF-THEN reconstruction error {a.recon_error:.2e}")
        analyses[task] = a
        info[task] = {"seed": recorded["seed"], "masked": masked, "predicate": manifest["tasks"][task]["predicate"],
                      "recon_error": a.recon_error}
        records += [{"task": task, "ft_seed": recorded["seed"], "masked": True, **rule_record(a.rules[k], domain)}
                    for k in masked]

    source = f"v2 reference set ({len(sensors)} transitions, {args.reference_set.name})"
    publish_text(args.out / "task12_o1_alignment.md", render(domain, table, info, analyses, source))
    publish_text(args.out / "task12_o1_alignment.csv", csv_text(records))
    publish_json(args.out / "manifest.json", {
        **git_state(), "state_source": source, "reference_set_sha256": sha256(args.reference_set),
        "o1_dir": str(args.o1_dir), "o1_table_sha256": sha256(args.o1_dir / "o1_suppression_table.csv"), "tasks": info,
    })
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
