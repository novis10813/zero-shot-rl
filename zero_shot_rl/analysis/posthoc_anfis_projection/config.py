"""Frozen Stage A constants (docs/posthoc-anfis-projection/stage-a-plan.md §2 to §5)."""

from __future__ import annotations

import math
from pathlib import Path

from zero_shot_rl.analysis.anfis_semantic_viz.paths import ARTIFACT_ROOT, DOMAIN, FB_CKPT, FB_SHA256, SENSORS, TASKS  # noqa: F401

REPO_ROOT = ARTIFACT_ROOT.parent
OUT_DIR = ARTIFACT_ROOT / "posthoc-anfis-projection" / "stage-a"

# Checkpoints, datasets and upstream artifacts (§4).
SOFT_FB_CKPT = Path("/home/sam/zsrl-artifacts/T6.5-more-env/softfb/walker_s4_580000.pt")
RND_DATASET = REPO_ROOT / "datasets" / "walker" / "rnd" / "dataset.npz"
V2_REFERENCE = ARTIFACT_ROOT / "anfis-semantic-viz" / "v2" / "reference_set.npz"
LATENTS_DIR = ARTIFACT_ROOT / "latent-z-stability" / "stage_a_merged"
EVAL_EPISODES_CSV = LATENTS_DIR / "eval_episodes.csv"
MANIFESTS = (
    "configs/latent-z-stability/manifests/walker_clean_fb.json",
    "configs/latent-z-stability/manifests/batch4/walker_clean_fb.json",
)

# Reference set: 10k RND transitions, seed 42 (v2 manifest); regenerated and verified to this tolerance.
REFERENCE = {"dataset_transitions": 100000, "z_inference_steps": 10000, "seed": 42, "discount": 0.98}
REFERENCE_TOL = 1e-6

# Methods (9): 8 standard FB methods and one separate backbone.
STANDARD_METHODS = (
    "Frozen FB (z_r)",
    "BLS",
    "LoLA (z)",
    "ReLA (z)",
    "CMA-ES (z)",
    "OpTI-BFM (TS)",
    "OpTI-BFM (UCB)",
    "ANFIS (sep-CMA-ES)",
)
SOFT_METHOD = "Soft FB (z_r)"
METHODS = STANDARD_METHODS + (SOFT_METHOD,)
FROZEN, ANFIS_METHOD = "Frozen FB (z_r)", "ANFIS (sep-CMA-ES)"
TARGETS = ("LoLA (z)", "ReLA (z)", "CMA-ES (z)")
SOURCES = (FROZEN, ANFIS_METHOD)
DISPERSION_METHODS = ("LoLA (z)", "CMA-ES (z)")
N_LATENTS = 10
EVAL_SEEDS = tuple(range(25, 35))

# Shared fixed quantile ANFIS feature map: 4 sensors, term_counts (3, 2, 3, 2), 36 rules, 5 terms per rule.
Z_DIM = 50
Z_NORM = math.sqrt(Z_DIM)
TERM_COUNTS = (3, 2, 3, 2)
N_RULES = 36
PARAMS_PER_RULE = len(SENSORS) + 1
N_PARAMS = N_RULES * PARAMS_PER_RULE  # 180
ANFIS_CONFIG = {
    "sensors": [
        {"name": name, "num_terms": m, "membership": {"type": "gaussian", "min_sigma": 0.001, "init_sigma": 1.0}}
        for name, m in zip(SENSORS, TERM_COUNTS)
    ],
    "out_dim": 1,
    "consequent": {"type": "first_order"},
    "t_norm": "product",
    "normalize_firing": True,
    "output_activation": "identity",
    "temperature": 2.0,
    "normalize_inputs": True,
    "max_rules": 256,
    "eps": 1e-6,
}

# RQ1 solvers (§2.2).
ALPHAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
ALPHA_REFERENCE = 1e-5
RHO_MULTIPLIERS = (1.0, 2.0)
EN_BETAS = (0.01, 0.05, 0.1, 0.25)
EN_LAMBDA2 = 1e-4
EN_TOL = 1e-6
N_NULL = 100
NULL_SEED = 20261216
ROLLOUT_POINTS = ("rho", "2rho", "alpha1e-05")  # the 3 Ridge points that are rolled out

# RQ1 verdict (§5).
RETENTION_CONFIRM, RETENTION_CI_LOWER, RETENTION_FALSIFY = 0.90, 0.85, 0.75
NULL_PERCENTILE = 95.0
GATE_PRIMARY_METHODS = (FROZEN, "BLS", ANFIS_METHOD)  # §4 does not name them; the others are reported individually

# RQ2A / RQ2B (§2.3, §5). §2.3 fixes 10 uniform and 5 mass-matched draws; §4's budget text says 5 and 5.
KS = (1, 3, 6)
N_UNIFORM, N_MASS_MATCHED, N_SVD = 10, 5, 1
MASS_TOLERANCE = 0.10
CONTROL_SEED = 7
REACH_OPTIMIZATION, REACH_BASIS = 0.75, 0.50
RECOVERY_CONFIRM = 0.50
TASKS_REQUIRED = 3
N_BOOT = 10000
BOOT_SEED = 0
CI = 0.95

# RQ3 (§2.4).
GRID = 15
PLANE_ANGLE_SECOND_PANEL_DEG = 20.0
PATH_KS = (0, 1, 3, 6, N_RULES)
VIEW_A_PLANES = {"A": (FROZEN, "LoLA (z)"), "B": (ANFIS_METHOD, "CMA-ES (z)")}  # chart center is their spherical midpoint, first axis points to the second
VIEW_A_THIRD = {"A": "CMA-ES (z)", "B": FROZEN}  # fixes the second axis of each chart
VIEW_B_PAIRS = {
    "stand": ("torso_height", "torso_upright"),
    "walk": ("horizontal_velocity", "torso_height"),
    "run": ("horizontal_velocity", "torso_height"),
    "flip": ("angmomentum", "torso_upright"),
}

STAGE_B_TASKS_REQUIRED = 3
