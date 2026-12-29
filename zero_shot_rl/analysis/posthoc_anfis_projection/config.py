"""Frozen constants of the post-hoc ANFIS projection (docs/posthoc-anfis-projection/stage-a-plan.md §2 to §5).

Everything that differs between domains lives in ``DOMAIN_SPECS``; the module-level names are the Walker (Stage A) values.
``CONSTRAINED_T3_SPECS`` swaps in the 3-terms-per-reward-sensor constrained_gaussian basis of docs/anfis-mf-constraints.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

from zero_shot_rl.analysis.anfis_semantic_viz.paths import ARTIFACT_ROOT, DOMAIN, FB_CKPT, FB_SHA256, SENSORS, TASKS  # noqa: F401

REPO_ROOT = ARTIFACT_ROOT.parent
CODE_ROOT = Path(__file__).resolve().parents[3]  # the checkout that holds this code and its configs


def _quantile_gaussian() -> dict:
    return {"type": "gaussian", "min_sigma": 0.001, "init_sigma": 1.0}


# configs/anfis-mf-constraints/stage3: the membership the constrained_t3 checkpoints were trained with.
CONSTRAINED_GAUSSIAN = {
    "type": "constrained_gaussian",
    "center_mode": "bounded",
    "delta_min": 0.25,
    "center_low": -3.5,
    "center_high": 3.5,
    "center_bounds_from_data": True,
    "center_margin": 0.5,
    "sigma_mode": "spacing_coupled",
    "min_sigma": 0.15,
    "max_sigma": 4.0,
    "alpha_min": 0.35,
    "alpha_max": 0.85,
    "init_alpha": 0.6,
}


@dataclass(frozen=True)
class DomainSpec:
    """Domain-dependent inputs of one run: tasks, the shared ANFIS basis, checkpoints and upstream artifacts (§4)."""

    domain: str
    tasks: Tuple[str, ...]
    sensors: Tuple[str, ...]
    term_counts: Tuple[int, ...]
    fb_ckpt: Path
    fb_sha256: str
    soft_fb_ckpt: Path
    soft_fb_sha256: Optional[str]
    rnd_dataset: Path
    v2_reference: Optional[Path]
    latents_dir: Path
    manifests: Tuple[str, ...]
    default_out_dir: Path
    view_b_pairs: Mapping[str, Tuple[str, str]]
    membership: Mapping[str, object] = field(default_factory=_quantile_gaussian)
    temperature: Optional[float] = 2.0  # None: sqrt(number of sensors)
    preset: str = "legacy"

    @property
    def n_rules(self) -> int:
        return math.prod(self.term_counts)

    @property
    def params_per_rule(self) -> int:
        return len(self.sensors) + 1

    @property
    def n_params(self) -> int:
        return self.n_rules * self.params_per_rule

    @property
    def eval_episodes_csv(self) -> Path:
        return self.latents_dir / "eval_episodes.csv"

    def anfis_config(self) -> dict:
        """Constructor arguments of the shared fixed quantile ANFIS feature map."""
        return {
            "sensors": [
                {"name": name, "num_terms": m, "membership": dict(self.membership)}
                for name, m in zip(self.sensors, self.term_counts)
            ],
            "out_dim": 1,
            "consequent": {"type": "first_order"},
            "t_norm": "product",
            "normalize_firing": True,
            "output_activation": "identity",
            "temperature": self.temperature,
            "normalize_inputs": True,
            "max_rules": 256,
            "eps": 1e-6,
        }


DOMAIN_SPECS: Dict[str, DomainSpec] = {
    "walker": DomainSpec(
        domain=DOMAIN,
        tasks=TASKS,
        sensors=SENSORS,
        term_counts=(3, 2, 3, 2),
        fb_ckpt=FB_CKPT,
        fb_sha256=FB_SHA256,
        soft_fb_ckpt=Path("/home/sam/zsrl-artifacts/T6.5-more-env/softfb/walker_s4_580000.pt"),
        soft_fb_sha256=None,
        rnd_dataset=REPO_ROOT / "datasets" / "walker" / "rnd" / "dataset.npz",
        v2_reference=ARTIFACT_ROOT / "anfis-semantic-viz" / "v2" / "reference_set.npz",
        latents_dir=ARTIFACT_ROOT / "latent-z-stability" / "stage_a_merged",
        manifests=(
            "configs/latent-z-stability/manifests/walker_clean_fb.json",
            "configs/latent-z-stability/manifests/batch4/walker_clean_fb.json",
        ),
        default_out_dir=ARTIFACT_ROOT / "posthoc-anfis-projection" / "stage-a",
        view_b_pairs={
            "stand": ("torso_height", "torso_upright"),
            "walk": ("horizontal_velocity", "torso_height"),
            "run": ("horizontal_velocity", "torso_height"),
            "flip": ("angmomentum", "torso_upright"),
        },
    ),
    "quadruped": DomainSpec(
        domain="quadruped",
        tasks=("stand", "jump", "roll", "roll_fast"),
        sensors=("torso_upright", "com_height", "torso_vel_x", "torso_speed"),
        term_counts=(2, 3, 3, 2),
        fb_ckpt=ARTIFACT_ROOT / "runs" / "fb" / "quadruped-T6.5-zsrl-155" / "checkpoints" / "220000.pt",
        fb_sha256="968d13de2c8920dd013cf4c8b02d6a99ceb19ff51a614ed46a21c40b39bddb6e",
        soft_fb_ckpt=ARTIFACT_ROOT / "runs" / "soft_fb" / "quadruped-softfb-min-b512-s3" / "checkpoints" / "300000.pt",
        soft_fb_sha256="8afc04d8ec761ea3441ab024714a5155233df068a267299aa8bbd245ed7351df",
        rnd_dataset=Path("/home/sam/zsrl-datasets/quadruped/rnd/dataset.npz"),
        v2_reference=None,
        latents_dir=ARTIFACT_ROOT / "latent-z-stability" / "stage_a_s2_merged",
        manifests=(
            "configs/latent-z-stability/manifests/quadruped_clean_fb.json",
            "configs/latent-z-stability/manifests/batch2/quadruped_clean_fb.json",
            "configs/latent-z-stability/manifests/batch4/quadruped_clean_fb.json",
        ),
        default_out_dir=ARTIFACT_ROOT / "posthoc-anfis-projection" / "quadruped",
        view_b_pairs={
            "stand": ("com_height", "torso_upright"),
            "jump": ("com_height", "torso_upright"),
            "roll": ("torso_speed", "torso_upright"),
            "roll_fast": ("torso_speed", "torso_upright"),
        },
    ),
}


def _constrained_t3(base: DomainSpec, sensors: Tuple[str, ...], out_name: str, **changes) -> DomainSpec:
    return replace(
        base,
        sensors=sensors,
        term_counts=(3,) * len(sensors),
        latents_dir=ARTIFACT_ROOT / "latent-z-stability" / "stage_a_s2_optibfm_anfis_merged",
        manifests=(str(CODE_ROOT / "configs" / "latent-z-stability" / "manifests" / "constrained_anfis_t3" / f"{base.domain}_clean_fb.json"),),
        default_out_dir=ARTIFACT_ROOT / "posthoc-anfis-projection" / out_name,
        membership=CONSTRAINED_GAUSSIAN,
        temperature=None,
        preset="constrained_t3",
        **changes,
    )


CONSTRAINED_T3_SPECS: Dict[str, DomainSpec] = {
    "walker": _constrained_t3(
        DOMAIN_SPECS["walker"],
        SENSORS,
        "stage-a-constrained-t3",
        # The Soft FB that produced the Soft FB (z_r) latents of the s2 merged directories.
        soft_fb_ckpt=ARTIFACT_ROOT / "runs" / "soft_fb" / "walker-softfb-min-b512-s4" / "checkpoints" / "900000.pt",
        soft_fb_sha256="dbe0712a4613cea85fef67107c9bd99a2bdc0119ae982975a9f4c3195dd1bcb4",
    ),
    "quadruped": _constrained_t3(
        DOMAIN_SPECS["quadruped"], ("torso_upright", "com_height", "torso_speed"), "quadruped-constrained-t3"
    ),
}
PRESETS: Dict[str, Dict[str, DomainSpec]] = {"legacy": DOMAIN_SPECS, "constrained_t3": CONSTRAINED_T3_SPECS}


def get_domain_spec(domain: str, preset: str = "legacy") -> DomainSpec:
    if preset not in PRESETS:
        raise ValueError(f"Unsupported preset {preset!r}; expected one of {tuple(PRESETS)}")
    if domain not in PRESETS[preset]:
        raise ValueError(f"Unsupported domain {domain!r}; expected one of {tuple(PRESETS[preset])}")
    return PRESETS[preset][domain]


_WALKER = DOMAIN_SPECS["walker"]
OUT_DIR = _WALKER.default_out_dir

# Checkpoints, datasets and upstream artifacts (§4).
SOFT_FB_CKPT = _WALKER.soft_fb_ckpt
RND_DATASET = _WALKER.rnd_dataset
V2_REFERENCE = _WALKER.v2_reference
LATENTS_DIR = _WALKER.latents_dir
EVAL_EPISODES_CSV = _WALKER.eval_episodes_csv
MANIFESTS = _WALKER.manifests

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

# Shared fixed quantile ANFIS feature map of the legacy preset: 4 sensors, 36 rules, 5 parameters per rule.
Z_DIM = 50
Z_NORM = math.sqrt(Z_DIM)
TERM_COUNTS = _WALKER.term_counts
N_RULES = _WALKER.n_rules
PARAMS_PER_RULE = _WALKER.params_per_rule
N_PARAMS = _WALKER.n_params  # 180
ANFIS_CONFIG = _WALKER.anfis_config()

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
VIEW_A_PLANES = {"A": (FROZEN, "LoLA (z)"), "B": (ANFIS_METHOD, "CMA-ES (z)")}  # chart center is their spherical midpoint, first axis points to the second
VIEW_A_THIRD = {"A": "CMA-ES (z)", "B": FROZEN}  # fixes the second axis of each chart
VIEW_B_PAIRS = _WALKER.view_b_pairs

STAGE_B_TASKS_REQUIRED = 3
