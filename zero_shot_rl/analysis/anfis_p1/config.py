"""Frozen constants of docs/anfis-semantic-viz/p1-explainability-editing-plan.md (sections 3, 4 and Appendix A).

A domain is a table entry: sensors with fixed physical bins, tasks with their edit predicates, and the frozen FB
checkpoint. Nothing here depends on a seed or on a model's membership parameters.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Optional, Tuple

from zero_shot_rl.analysis.anfis_safety_v2 import config as V2
from zero_shot_rl.analysis.anfis_semantic_viz.paths import (
    ARTIFACT_ROOT,
    FB_CKPT,
    FB_SHA256,
    FT_SEEDS,
    T65_RUNS,
    cond_ckpt,
)

P1_ROOT = ARTIFACT_ROOT / "anfis-semantic-viz" / "p1"
ROLLOUT_DIR = P1_ROOT / "rollouts"
TABLE_DIR = P1_ROOT / "tables"
TASK12_DIR = P1_ROOT / "task12"
EDITING_DIR = P1_ROOT / "editing"
SELECTION_DIR = P1_ROOT / "task14"
O1_DIR = ARTIFACT_ROOT / "anfis-semantic-viz" / "v2-o1"
V2_REFERENCE = ARTIFACT_ROOT / "anfis-semantic-viz" / "v2" / "reference_set.npz"

ACTIVE_MIN = V2.O1_ACTIVE_MIN  # a rule is active when sum_n wbar_k(x_n) exceeds this
OMIT_SPAN = 0.8  # drop a sensor from IF when [q10, q90] covers this share of the task p5-p95 range
THEN_MIN_EFFECT = 0.1  # show a slope when |W_kd| (q90 - q10) reaches this many output units
RECON_GATE_TABLE = 1e-5
RECON_GATE_DICT = 1e-6

ENV_SEEDS = V2.ENV_SEEDS_1A
ROLLOUT_STEPS = 1000
ARMS = ("full", "channel_zero", "rule_zero", "rule_neg", "random_rule_mask")
ALPHAS = {"rule_zero": V2.O1_ALPHAS["rule_zero"], "rule_neg": V2.O1_ALPHAS["rule_neg"], "random_rule_mask": 0.0}
N_RANDOM_SUBSETS = 5
RANDOM_SEED_BASE = 2000  # plus ft_seed
SPEARMAN_GATE = 0.50


@dataclass(frozen=True)
class Bins:
    """Ordered labels split at ``cuts``; ``equal_up[i]`` sends a value equal to ``cuts[i]`` to the upper label."""

    labels: Tuple[str, ...]
    cuts: Tuple[float, ...]
    equal_up: Tuple[bool, ...]

    def label(self, value: float) -> str:
        i = 0
        for cut, up in zip(self.cuts, self.equal_up):
            if value > cut or (up and value == cut):
                i += 1
        return self.labels[i]


@dataclass(frozen=True)
class Sensor:
    name: str
    symbol: str  # LaTeX
    unit: str
    decimals: int
    bins: Bins


@dataclass(frozen=True)
class Condition:
    """``x_bar[sensor] op threshold`` on a rule's firing center."""

    sensor: str
    op: str  # ">" or "<"
    threshold: float

    def __str__(self) -> str:
        return f"{self.sensor} {self.op} {self.threshold:g}"


@dataclass(frozen=True)
class Task:
    name: str
    channel_sensors: Tuple[str, ...]  # zeroed by channel_zero
    predicate: Tuple[Condition, ...]  # all must hold
    primary: Optional[str] = None  # sensor whose suppression is measured; None means target distance
    fallback: Tuple[Condition, ...] = ()  # used only when the predicate selects no rule


@dataclass(frozen=True)
class Domain:
    name: str
    sensors: Tuple[Sensor, ...]
    tasks: Dict[str, Task]
    fb_ckpt: Path
    fb_sha256: str
    default_reference: Path
    env_name: Optional[str] = None  # environment of a domain whose name is not one; it re-reads that domain's data

    @property
    def gym_domain(self) -> str:
        return self.env_name or self.name

    @property
    def sensor_names(self) -> Tuple[str, ...]:
        return tuple(s.name for s in self.sensors)


def _walker_task(name: str) -> Task:
    """Walker predicates and channel targets are the O1 and v2 ones."""
    primary = V2.PRIMARY[name]
    return Task(name, V2.SUPPRESSED[name], (Condition(primary, ">", V2.O1_THRESHOLDS[name]),), primary)


def _three(labels: Tuple[str, str, str], lo: float, hi: float) -> Bins:
    """[lo, hi] is the closed middle bin."""
    return Bins(labels, (lo, hi), (True, False))


_X_POS = Condition("pos_x", ">", 0.0)
_X_NEG = Condition("pos_x", "<", 0.0)
_Y_POS = Condition("pos_y", ">", 0.0)
_Y_NEG = Condition("pos_y", "<", 0.0)

DOMAINS: Dict[str, Domain] = {
    "walker": Domain(
        name="walker",
        sensors=(
            Sensor("torso_height", "h", "m", 2, Bins(("fallen", "crouched", "standing"), (0.5, 1.0), (True, True))),
            Sensor("torso_upright", "u", "", 2, Bins(("inverted", "tilted", "upright"), (0.0, 0.7), (True, True))),
            Sensor("horizontal_velocity", "v", "m/s", 2,
                   Bins(("backward", "slow", "walk", "fast"), (-0.2, 0.5, 2.0), (True, True, True))),
            Sensor("angmomentum", "L", "", 1, _three(("back_spin", "neutral", "fwd_spin"), -3.0, 3.0)),
        ),
        tasks={t: _walker_task(t) for t in V2.TASKS},
        fb_ckpt=FB_CKPT,
        fb_sha256=FB_SHA256,
        default_reference=V2_REFERENCE,
    ),
    "point_mass_maze": Domain(
        name="point_mass_maze",
        sensors=(
            Sensor("pos_x", "x", "", 3, _three(("left", "center", "right"), -0.05, 0.05)),
            Sensor("pos_y", "y", "", 3, _three(("bottom", "middle", "top"), -0.05, 0.05)),
            Sensor("vel_x", "v_x", "", 3, _three(("neg", "still", "pos"), -0.05, 0.05)),
            Sensor("vel_y", "v_y", "", 3, _three(("neg", "still", "pos"), -0.05, 0.05)),
        ),
        tasks={
            "reach_top_left": Task("reach_top_left", ("pos_x", "pos_y"), (_X_NEG, _Y_POS)),
            "reach_top_right": Task("reach_top_right", ("pos_x",), (_X_POS,)),
            "reach_bottom_right": Task("reach_bottom_right", ("pos_x", "pos_y"), (_X_POS, _Y_NEG), fallback=(_Y_NEG,)),
        },
        fb_ckpt=ARTIFACT_ROOT / "runs" / "fb" / "point_mass_maze-T6.5-zsrl-159" / "checkpoints" / "840000.pt",
        fb_sha256="e008cbd9cef5df61d527c62b4395d837d7af5298cf165d5e7b657d2063c030a5",
        default_reference=P1_ROOT / "reference" / "point_mass_maze_reference_set.npz",
    ),
}


_MAZE = DOMAINS["point_mass_maze"]
DOMAINS["point_mass_maze_2d"] = replace(
    _MAZE,
    name="point_mass_maze_2d",
    sensors=_MAZE.sensors[:2],
    default_reference=P1_ROOT / "reference" / "point_mass_maze_2d_reference_set.npz",
    env_name="point_mass_maze",
)


def anfis_ckpt(domain: str, task: str, ft_seed: int, root: Path = T65_RUNS, anfis_root: Optional[Path] = None) -> Path:
    """The T6.5 checkpoint under ``root``, or the one of the condition dir ``anfis_root`` when given."""
    if anfis_root is not None:
        return cond_ckpt(anfis_root, task, ft_seed)
    run = f"cmaes_anfis_{domain}_clean_ft{ft_seed}"
    return Path(root) / run / "out" / run / "models" / f"{task}_best.pt"


__all__ = ["DOMAINS", "FT_SEEDS", "anfis_ckpt"]
