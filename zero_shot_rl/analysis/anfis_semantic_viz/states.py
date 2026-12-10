"""State sets built from the recorded rollouts (docs/anfis-semantic-viz/viz-plan.md section 2).

``S(task, kind)``: all rollouts of one task under one latent kind (``zr`` or ``zft``).
``S_pool(kind)``: the same for all four tasks. Every file holds 10 episodes of 1000 steps, so
equal weight per (task, seed, episode) is equal weight per row.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import torch

from zero_shot_rl.analysis.anfis_semantic_viz.paths import ROLLOUT_DIR, ROLLOUT_FT_SEEDS, TASKS
from zero_shot_rl.analysis.anfis_semantic_viz.rollout import load_rollout

KINDS = ("zr", "zft")
# Walker flat observation: column 14 is the torso height and column 0 the torso upright component,
# both equal to the sensors of the same post-step state (checked on every rollout file).
OBS_COL_TORSO_HEIGHT = 14
OBS_COL_TORSO_UPRIGHT = 0
B_BATCH = 5000


class AlignmentError(ValueError):
    """Observation and sensors do not belong to the same step."""


@dataclass(frozen=True)
class StateSet:
    name: str
    tasks: Tuple[str, ...]
    obs_next: np.ndarray  # [N, d_obs]
    sensors: np.ndarray  # [N, 4]
    backward: np.ndarray  # [N, d_z], B(obs_next)
    task_index: np.ndarray  # [N], index into ``tasks``

    def __len__(self) -> int:
        return int(self.obs_next.shape[0])


def rollout_files(task: str, kind: str) -> Sequence[Path]:
    if kind == "zr":
        return [ROLLOUT_DIR / f"{task}_zr.npz"]
    if kind == "zft":
        return [ROLLOUT_DIR / f"{task}_zft_s{s}.npz" for s in ROLLOUT_FT_SEEDS]
    raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")


def check_alignment(obs_next: np.ndarray, sensors: np.ndarray, tol: float = 1e-5) -> None:
    """Raise when the two arrays are not from the same step (height and upright must match exactly)."""
    obs = np.asarray(obs_next).reshape(-1, np.asarray(obs_next).shape[-1])
    sen = np.asarray(sensors).reshape(-1, np.asarray(sensors).shape[-1])
    err_h = float(np.abs(obs[:, OBS_COL_TORSO_HEIGHT] - sen[:, 0]).max())
    err_u = float(np.abs(obs[:, OBS_COL_TORSO_UPRIGHT] - sen[:, 1]).max())
    if max(err_h, err_u) > tol:
        raise AlignmentError(f"observation and sensors disagree: height {err_h:.3g}, upright {err_u:.3g}")


def backward_of(agent, obs: np.ndarray) -> np.ndarray:
    """B(obs) = ``agent.FB.backward_representation`` in batches; obs is [..., d_obs]."""
    flat = torch.as_tensor(obs.reshape(-1, obs.shape[-1]), dtype=torch.float32)
    out = []
    with torch.no_grad():
        for i in range(0, flat.shape[0], B_BATCH):
            out.append(agent.FB.backward_representation(flat[i : i + B_BATCH]).cpu().numpy())
    return np.concatenate(out).reshape(*obs.shape[:-1], -1).astype(np.float32)


def cached_backward(agent, rollout_path: Path, obs: np.ndarray) -> np.ndarray:
    """B for one rollout file, cached next to it; written atomically so an interrupted run leaves no stub."""
    cache = rollout_path.parent / "B" / (rollout_path.stem + ".npy")
    if cache.exists():
        return np.load(cache)
    cache.parent.mkdir(parents=True, exist_ok=True)
    b = backward_of(agent, obs)
    tmp = cache.with_suffix(".tmp.npy")
    np.save(tmp, b)
    tmp.replace(cache)
    return b


def build_state_set(agent, tasks: Sequence[str], kind: str) -> StateSet:
    obs_all, sen_all, b_all, idx_all = [], [], [], []
    for ti, task in enumerate(tasks):
        for path in rollout_files(task, kind):
            arrays, _ = load_rollout(path)
            check_alignment(arrays["obs_next"], arrays["sensors"])
            n = arrays["sensors"].shape[0] * arrays["sensors"].shape[1]
            obs_all.append(arrays["obs_next"].reshape(n, -1))
            sen_all.append(arrays["sensors"].reshape(n, -1))
            b_all.append(cached_backward(agent, path, arrays["obs_next"]).reshape(n, -1))
            idx_all.append(np.full(n, ti, dtype=np.int8))
    name = f"S({tasks[0]},{kind})" if len(tasks) == 1 else f"S_pool({kind})"
    return StateSet(
        name=name,
        tasks=tuple(tasks),
        obs_next=np.concatenate(obs_all),
        sensors=np.concatenate(sen_all),
        backward=np.concatenate(b_all),
        task_index=np.concatenate(idx_all),
    )


def build_task_set(agent, task: str, kind: str) -> StateSet:
    return build_state_set(agent, [task], kind)


def build_pool_set(agent, kind: str) -> StateSet:
    return build_state_set(agent, list(TASKS), kind)
