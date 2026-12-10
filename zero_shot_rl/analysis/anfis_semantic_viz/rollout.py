"""Rollout logger for the ANFIS semantic-visualization analysis (docs/anfis-semantic-viz).

Timestep convention (viz-plan.md section 3): the policy acts on o_t with action a_t. After
``env.step``, the logged values are o_{t+1}, the sensors of s_{t+1}, the ANFIS firing weights and
output on those sensors, the true reward of s_{t+1}, and a_t.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np
import torch

from zero_shot_rl.envs.sensors import extract_sensors
from zero_shot_rl.inference.rollout import make_envs, rollout
from zero_shot_rl.latent.anfis import ANFIS

SOURCE_KEYS = ("meta.z_r", "meta.z")


@torch.no_grad()
def rollout_latent(
    agent,
    z: torch.Tensor,
    anfis: ANFIS,
    domain: str,
    sensor_names: Sequence[str],
    reward_fn,
    env_seeds: Sequence[int],
    steps: int | None = None,
) -> Dict[str, np.ndarray]:
    """Run one walker episode per env seed in lockstep with the deterministic policy for latent ``z``.

    Returns arrays shaped [E, T, ...]: ``obs_next`` o_{t+1}, ``sensors`` s_{t+1}, ``w_bar``
    (rule firing weights on s_{t+1}), ``r_hat`` (ANFIS output on s_{t+1}), ``r_true`` (true reward
    of s_{t+1}), ``action`` a_t, and ``env_seeds`` [E]. Stops at ``ts.last()`` or after ``steps``.
    """
    anfis = anfis.eval().float()
    z = torch.as_tensor(z, dtype=torch.float32)
    seeds = [int(s) for s in env_seeds]
    e = len(seeds)
    envs = make_envs(domain, seeds)
    try:
        episode = rollout(
            agent, envs, z, reward_fn=reward_fn, max_steps=steps, record=("next_observations",),
            probes={"sensors": lambda physics: extract_sensors(physics, domain, sensor_names)},
        )
    finally:
        for env in envs:
            env.close()
    sensors = episode.probes["sensors"]  # [E, T, n_sensors]
    t = sensors.shape[1]
    flat = torch.as_tensor(sensors.reshape(e * t, -1), dtype=torch.float32)
    with torch.no_grad():
        r_hat = anfis(flat).reshape(e, t)
        w_bar = anfis.firing_weights(flat).reshape(e, t, -1)
    return {
        "obs_next": episode.next_observations.astype(np.float32),
        "sensors": sensors,
        "w_bar": w_bar.cpu().numpy(),
        "r_hat": r_hat.cpu().numpy(),
        "r_true": episode.rewards,
        "action": episode.actions.astype(np.float32),
        "env_seeds": np.asarray(seeds, dtype=np.int64),
    }


def save_rollout(path: str | Path, arrays: Mapping[str, np.ndarray], manifest: Mapping[str, Any]) -> None:
    """Write arrays and a JSON manifest to a compressed ``.npz`` file (no pickling)."""
    if "manifest" in arrays:
        raise ValueError("'manifest' is reserved for the JSON manifest entry")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays, manifest=np.array(json.dumps(manifest)))


def load_rollout(path: str | Path) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Inverse of :func:`save_rollout`: returns ``(arrays, manifest)``."""
    with np.load(path, allow_pickle=False) as data:
        manifest = json.loads(data["manifest"].item())
        arrays = {k: data[k] for k in data.files if k != "manifest"}
    return arrays, manifest


def latent_manifest(z: torch.Tensor | np.ndarray, source_key: str) -> Dict[str, Any]:
    """Describe the executed latent: values, sha256 of its float32 bytes, and where it came from."""
    if source_key not in SOURCE_KEYS:
        raise ValueError(f"source_key must be one of {SOURCE_KEYS}, got {source_key!r}")
    z_np = z.detach().cpu().numpy() if isinstance(z, torch.Tensor) else np.asarray(z)
    z32 = np.ascontiguousarray(z_np, dtype=np.float32).reshape(-1)
    return {
        "latent": z32.tolist(),
        "latent_sha256": hashlib.sha256(z32.tobytes()).hexdigest(),
        "source_key": source_key,
    }
