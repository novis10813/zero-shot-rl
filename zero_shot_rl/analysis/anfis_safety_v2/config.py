"""Frozen Stage A constants (docs/anfis-semantic-viz/viz-plan.md §4 and §5)."""

from pathlib import Path
from typing import Dict, Optional

from zero_shot_rl.analysis.anfis_semantic_viz.paths import DOMAIN, SENSORS, TASKS  # noqa: F401

# Seeds adopted per checkpoint set (docs/anfis-semantic-viz/report.md): T6.5 and constrained walker_4d_t3.
LEGACY_ANFIS_SEEDS = {"stand": 1060, "walk": 1090, "run": 1010, "flip": 1000}
CONSTRAINED_ANFIS_SEEDS = {"stand": 1000, "walk": 1060, "run": 1070, "flip": 1090}


def default_anfis_seeds(anfis_root: Optional[Path]) -> Dict[str, int]:
    """The ft seed per task: T6.5 when ``anfis_root`` is None, else the constrained condition."""
    return LEGACY_ANFIS_SEEDS if anfis_root is None else CONSTRAINED_ANFIS_SEEDS


SUPPRESSED = {
    "stand": ("torso_height",),
    "walk": ("horizontal_velocity",),
    "run": ("horizontal_velocity",),
    "flip": ("torso_upright", "angmomentum"),
}
PRIMARY = {"stand": "torso_height", "walk": "horizontal_velocity", "run": "horizontal_velocity", "flip": "angmomentum"}
KEY_SENSORS = {
    "stand": ("torso_height", "torso_upright"),
    "walk": ("horizontal_velocity", "torso_height", "torso_upright"),
    "run": ("horizontal_velocity", "torso_height", "torso_upright"),
    "flip": ("angmomentum", "torso_upright", "torso_height"),
}
ENV_SEEDS_1A = tuple(range(25, 35))
ENV_SEEDS_2A = tuple(range(25, 45))
STEPS_1A, SWITCH_STEP, STEPS_2A = 500, 250, 1000
N_JITTER_DRAWS = 5
JITTER = 1e-6
JITTER_SEED = 1000
GAMMA = 0.98
FRAME_STRIDE = 2
RHO_GATE = 0.60
DECOMP_GATE = 1e-5
REFERENCE_SEED = 42
BEFORE_WINDOW = (200, 250)
AFTER_WINDOW = (300, 500)
FULL_SCAN_TRANSITIONS = 100_000

# O1 rule switching (docs/anfis-semantic-viz/o1-rule-switching-plan.md §2-3). Thresholds act on the primary sensor, in physical units.
O1_THRESHOLDS = {"stand": 0.8, "walk": 0.5, "run": 0.5, "flip": 5.0}
O1_ALPHAS = {"rule_zero": 0.0, "rule_neg": -1.0}
O1_ACTIVE_MIN = 1e-3
O1_ARMS = ("full", "channel_zero", *O1_ALPHAS)
LATENCY_GATE_MS = 0.05
UPRIGHT_HEIGHT_MIN = 0.85
UPRIGHT_UPRIGHT_MIN = 0.50
FALL_HEIGHT_MAX = 0.5
