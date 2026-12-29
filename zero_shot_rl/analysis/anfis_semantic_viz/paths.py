"""Fixed paths and constants for the ANFIS semantic-visualization analysis (docs/anfis-semantic-viz)."""
import os
from pathlib import Path

ARTIFACT_ROOT = Path(
    os.environ.get("ANFIS_VIZ_ARTIFACT_ROOT", "/mnt/train-data-1-hdd/sam/zero-shot-rl/artifacts")
)
T65_RUNS = ARTIFACT_ROOT / "T6.5-more-env" / "dicos-zsrl-t65" / "runs"
FB_CKPT = ARTIFACT_ROOT / "runs" / "fb" / "walker-T4.1.3.1-zsrl-297" / "checkpoints" / "660000.pt"
FB_SHA256 = "9b194f3546a8377ce8d918c1f4512571b1123166333d6dd3948b71cc48bc31a8"
ROLLOUT_DIR = ARTIFACT_ROOT / "anfis-semantic-viz" / "rollouts"

DOMAIN = "walker"
TASKS = ("stand", "walk", "run", "flip")
FT_SEEDS = tuple(range(1000, 1100, 10))
ROLLOUT_FT_SEEDS = (1000, 1030, 1060)
ANALYZED_SEED = 1000  # the one ANFIS seed analyzed per task (docs/anfis-semantic-viz/viz-plan.md)
ROLLOUT_ENV_SEEDS = tuple(range(25, 35))
SENSORS = ("torso_height", "torso_upright", "horizontal_velocity", "angmomentum")


def cond_ckpt(anfis_root: Path, task: str, ft_seed: int) -> Path:
    """The best checkpoint in a condition directory laid out as ``ft<seed>/models/<task>_best.pt``."""
    return Path(anfis_root) / f"ft{ft_seed}" / "models" / f"{task}_best.pt"


def anfis_ckpt(task: str, ft_seed: int, tag: str = "best") -> Path:
    run = f"cmaes_anfis_walker_clean_ft{ft_seed}"
    return T65_RUNS / run / "out" / run / "models" / f"{task}_{tag}.pt"
