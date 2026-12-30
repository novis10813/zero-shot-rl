"""What the study ran: arms, sensors, term names and the reference states of each domain."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

from zero_shot_rl.agents.base import load_agent
from zero_shot_rl.latent.anfis import load_anfis
from zero_shot_rl.provenance import sha256

SEEDS10 = tuple(range(1000, 1100, 10))
SEEDS3 = SEEDS10[:3]
CPU = torch.device("cpu")

_PILOT = "anfis-mf-constraints/stage2-walker-pilot/{key}/ft{seed}"
_GRID = "anfis-mf-constraints/stage3-multidomain/{key}/ft{seed}"
_LEGACY = "T6.5-more-env/dicos-zsrl-t65/runs/cmaes_anfis_{domain}_clean_ft{seed}/out/cmaes_anfis_{domain}_clean_ft{seed}"


@dataclass(frozen=True)
class Domain:
    title: str
    tasks: Tuple[str, ...]
    sensors: Tuple[str, ...]


DOMAINS: Dict[str, Domain] = {
    "walker": Domain("Walker", ("stand", "walk", "run", "flip"),
                     ("torso_height", "torso_upright", "horizontal_velocity", "angmomentum")),
    "quadruped": Domain("Quadruped", ("stand", "jump", "roll", "roll_fast"),
                        ("torso_upright", "com_height", "torso_speed")),
    "point_mass_maze": Domain("Point Mass Maze",
                              ("reach_top_left", "reach_top_right", "reach_bottom_left", "reach_bottom_right"),
                              ("pos_x", "pos_y")),
}


@dataclass(frozen=True)
class Sensor:
    symbol: str
    label: str


SENSORS: Dict[str, Sensor] = {
    "torso_height": Sensor("h", "torso height (m)"),
    "torso_upright": Sensor("u", "torso upright (cos)"),
    "horizontal_velocity": Sensor("v", "horizontal velocity (m/s)"),
    "angmomentum": Sensor("L", "angular momentum"),
    "com_height": Sensor("z", "CoM height (m)"),
    "torso_speed": Sensor("s", "torso speed (m/s)"),
    "pos_x": Sensor("x", "x position (m)"),
    "pos_y": Sensor("y", "y position (m)"),
}

_GENERIC_TERMS = {2: ("Low", "High"), 3: ("Low", "Mid", "High")}
_TERMS = {
    "torso_upright": {2: ("Inverted/Tilted", "Upright")},
    "pos_x": {2: ("Left", "Right"), 3: ("Left", "Center", "Right")},
    "pos_y": {2: ("Bottom", "Top"), 3: ("Bottom", "Center", "Top")},
    "horizontal_velocity": {3: ("Backward", "Slow", "Fast")},
}


def term_names(sensor: str, num_terms: int) -> Tuple[str, ...]:
    """Linguistic names in ascending physical-center order."""
    return _TERMS.get(sensor, {}).get(num_terms) or _GENERIC_TERMS[num_terms]


@dataclass(frozen=True)
class Arm:
    key: str
    label: str
    domain: str
    grid: str
    seeds: Tuple[int, ...]
    path: str

    def run_dir(self, artifacts: Path, seed: int) -> Path:
        return artifacts / self.path.format(key=self.key, domain=self.domain, seed=seed)

    def load_model(self, artifacts: Path, seed: int, task: str, kind: str = "final"):
        """Return `(model, meta)` of one saved ANFIS."""
        return load_anfis(self.run_dir(artifacts, seed) / "models" / f"{task}_{kind}.pt", CPU)


def _pilot(key: str, label: str, seeds=SEEDS3) -> Arm:
    return Arm(key, label, "walker", "3,2,3,2", seeds, _PILOT)


PILOT_ARMS = (
    _pilot("unconstrained_gaussian", "unconstrained", SEEDS10),
    _pilot("frozen_mf", "frozen MF"),
    _pilot("constrained_bounded", "bounded centers", SEEDS10),
    _pilot("constrained_cumulative", "cumulative centers"),
    _pilot("constrained_bounded_sigbound", "bounded centers + bounded sigma"),
    _pilot("constrained_cumulative_sigbound", "cumulative + bounded sigma"),
    _pilot("constrained_cumulative_noscale", "cumulative, no MF init scale"),
)

GRID_ARMS = tuple(
    Arm(key, key, domain, grid, SEEDS10, _GRID)
    for key, domain, grid in (
        ("walker_4d_t2", "walker", "2,2,2,2"),
        ("walker_4d_t3", "walker", "3,3,3,3"),
        ("walker_4d_t3_zero", "walker", "3,3,3,3"),
        ("quadruped_3d_t2", "quadruped", "2,2,2"),
        ("quadruped_3d_t3", "quadruped", "3,3,3"),
        ("maze_2d_t2", "point_mass_maze", "2,2"),
        ("maze_2d_t3", "point_mass_maze", "3,3"),
    )
)

LEGACY_ARMS = tuple(
    Arm(f"legacy_{domain}", "legacy T6.5", domain, "legacy", SEEDS10, _LEGACY) for domain in DOMAINS
)

ARMS: Dict[str, Arm] = {arm.key: arm for arm in PILOT_ARMS + GRID_ARMS + LEGACY_ARMS}


@dataclass(frozen=True)
class Reference:
    """10,000 real states: physical sensor values `[N, D]` and backward embeddings `[N, d_z]`."""

    sensors: torch.Tensor
    backward: torch.Tensor
    sources: Dict[str, str]


def _from_npz(path: Path, columns) -> Reference:
    with np.load(path, allow_pickle=False) as data:
        sensors = torch.as_tensor(data["sensors"][:, columns], dtype=torch.float32)
        backward = torch.as_tensor(data["backward"], dtype=torch.float32)
    return Reference(sensors, backward, {str(path): sha256(path)})


def _maze_reference(artifacts: Path, datasets: Path, num_states: int = 10_000) -> Reference:
    dataset = datasets / "point_mass_maze" / "rnd" / "dataset.npz"
    checkpoint = artifacts / "runs" / "fb" / "point_mass_maze-T6.5-zsrl-159" / "checkpoints" / "840000.pt"
    # ExORL episodes are pickled dicts inside the archive; FBReplayBuffer loads them the same way.
    with np.load(dataset, allow_pickle=True) as data:
        obs = np.concatenate([data[name].item()["observation"][1:] for name in data.files])
    index = np.random.default_rng(42).choice(len(obs), num_states, replace=False)
    obs = torch.from_numpy(obs[index]).float()
    agent = load_agent(checkpoint, CPU)
    with torch.no_grad():
        backward = agent.FB.backward_representation(obs)
    # obs is [x, y, vx, vy]: qpos of the two slide joints, then their velocities.
    return Reference(obs[:, :2], backward, {str(dataset): sha256(dataset), str(checkpoint): sha256(checkpoint)})


def load_reference(domain: str, artifacts: Path, datasets: Path) -> Reference:
    projection = artifacts / "posthoc-anfis-projection"
    if domain == "walker":
        return _from_npz(projection / "stage-a-optibfm" / "reference.npz", [0, 1, 2, 3])
    if domain == "quadruped":
        # stored order: torso_upright, com_height, torso_vel_x, torso_speed
        return _from_npz(projection / "quadruped" / "reference.npz", [0, 1, 3])
    return _maze_reference(artifacts, datasets)
