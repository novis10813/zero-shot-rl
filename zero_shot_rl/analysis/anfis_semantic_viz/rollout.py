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

from zero_shot_rl.envs.sensors import extract_sensors, make_domain_env
from zero_shot_rl.envs.walker import policy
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
    z_batch = z.reshape(1, -1).repeat(e, 1)
    envs = [make_domain_env(domain, seed) for seed in seeds]
    try:
        obs = np.stack([env.reset().observation["observations"] for env in envs]).astype(np.float32)
        done = np.zeros(e, dtype=bool)
        log: Dict[str, list] = {"obs_next": [], "sensors": [], "r_true": [], "action": []}
        while not done.all() and (steps is None or len(log["action"]) < steps):
            with torch.no_grad():
                actions = policy(agent, torch.as_tensor(obs, dtype=torch.float32, device=z.device), z_batch)
            actions = actions.cpu().numpy().astype(np.float32)
            step_obs = np.empty_like(obs)
            step_sensors = np.empty((e, len(sensor_names)), dtype=np.float32)
            step_r = np.empty(e, dtype=np.float64)
            for i, env in enumerate(envs):
                ts = env.step(actions[i])
                step_obs[i] = ts.observation["observations"]
                step_sensors[i] = extract_sensors(env.physics, domain, sensor_names)
                step_r[i] = float(reward_fn(env.physics))
                done[i] = ts.last()
            if done.any() and not done.all():
                raise RuntimeError("episodes ended at different steps; lockstep logging needs equal lengths")
            obs = step_obs
            log["obs_next"].append(step_obs.copy())
            log["sensors"].append(step_sensors)
            log["r_true"].append(step_r)
            log["action"].append(actions)
    finally:
        for env in envs:
            env.close()

    t = len(log["action"])
    stacked = {k: np.stack(v, axis=1) for k, v in log.items()}  # [E, T, ...]
    flat = torch.as_tensor(stacked["sensors"].reshape(e * t, -1), dtype=torch.float32)
    with torch.no_grad():
        r_hat = anfis(flat).reshape(e, t)
        w_bar = anfis.firing_weights(flat).reshape(e, t, -1)
    return {
        "obs_next": stacked["obs_next"],
        "sensors": stacked["sensors"],
        "w_bar": w_bar.cpu().numpy(),
        "r_hat": r_hat.cpu().numpy(),
        "r_true": stacked["r_true"],
        "action": stacked["action"],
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
