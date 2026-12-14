"""Frozen Stage A constants (docs/anfis-semantic-viz/viz-plan.md §4 and §5)."""

from zero_shot_rl.analysis.anfis_semantic_viz.paths import DOMAIN, SENSORS, TASKS  # noqa: F401

ANFIS_SEEDS = {"stand": 1060, "walk": 1090, "run": 1010, "flip": 1000}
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
