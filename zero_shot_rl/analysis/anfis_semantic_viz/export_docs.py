"""Copy the figures, seed-1000 tables and result csv files into docs/anfis-semantic-viz/ (inputs of report.md)."""

from __future__ import annotations

import shutil

from zero_shot_rl.analysis.anfis_semantic_viz.paths import ANALYZED_SEED, ARTIFACT_ROOT, TASKS
from zero_shot_rl.analysis.anfis_semantic_viz.states import KINDS
from zero_shot_rl.utils import BASE_DIR

DOCS = BASE_DIR / "docs" / "anfis-semantic-viz"
VIZ = ARTIFACT_ROOT / "anfis-semantic-viz"
FIGURE_KINDS = ("views", "interactions", "timeline")
RESULT_CSVS = (
    (VIZ / "phase2_angles.csv", "angles.csv"),
    (VIZ / "tables" / "summary.csv", "tables_summary.csv"),
    (VIZ / "figures" / "ale_contrast.csv", "ale_contrast.csv"),
    (VIZ / "figures" / "h_stats.csv", "h_stats.csv"),
    (VIZ / "figures" / "timeline_stats.csv", "timeline_stats.csv"),
)


def main() -> None:
    for sub in ("figures", "tables", "results"):
        (DOCS / sub).mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        for kind in KINDS:
            for fig in FIGURE_KINDS:
                shutil.copyfile(VIZ / "figures" / f"{task}_{kind}_{fig}.png", DOCS / "figures" / f"{task}_{kind}_{fig}.png")
            shutil.copyfile(VIZ / "tables" / f"{task}_{kind}.md", DOCS / "tables" / f"{task}_{kind}.md")
            shutil.copyfile(VIZ / "tables" / f"{task}_{kind}_s{ANALYZED_SEED}.csv", DOCS / "tables" / f"{task}_{kind}_s{ANALYZED_SEED}.csv")
    for src, name in RESULT_CSVS:
        shutil.copyfile(src, DOCS / "results" / name)
    print(f"exported to {DOCS}")


if __name__ == "__main__":
    main()
