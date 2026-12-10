"""The reference set of an ExORL dataset: replayed transitions with their task rewards and sensors.

z_r and the ANFIS warm start are both computed from this set.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from zero_shot_rl.agents.fb.replay_buffer import FBReplayBuffer
from zero_shot_rl.envs.rewards import RewardFunctionConstructor
from zero_shot_rl.envs.sensors import extract_sensors, validate_sensors
from zero_shot_rl.inference.replay import replay
from zero_shot_rl.utils import set_seed_everywhere


def collect_reference_set(
    dataset_path: Path,
    domain: str,
    sensor_names: Optional[Sequence[str]],
    tasks: Sequence[str],
    dataset_transitions: int,
    z_inference_steps: int,
    seed: int,
    discount: float,
    device: torch.device,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, torch.Tensor], Dict[str, Any]]:
    """Sample reference transitions from an ExORL dataset and extract obs, optional sensors, and rewards."""
    extract_feats = bool(sensor_names)
    if extract_feats:
        validate_sensors(domain, sensor_names or ())
    set_seed_everywhere(seed)
    rc = RewardFunctionConstructor(domain_name=domain, task_names=list(tasks), seed=seed, device=device)
    buffer = FBReplayBuffer(
        reward_constructor=rc,
        dataset_path=dataset_path,
        transitions=dataset_transitions,
        relabel=False,
        task=None,
        device=device,
        discount=discount,
        action_condition=None,
    )
    if z_inference_steps > len(buffer.storage["observations"]):
        raise ValueError(
            f"z_inference_steps ({z_inference_steps}) exceeds loaded transitions "
            f"({len(buffer.storage['observations'])})"
        )
    idx = torch.randint(0, len(buffer.storage["observations"]), (z_inference_steps,))
    batch_physics = buffer.storage["physics"][idx]
    batch_actions = buffer.storage["actions"][idx].detach().cpu().numpy()

    probes = {"rewards": rc}
    if extract_feats:
        probes["features"] = lambda physics: extract_sensors(physics, domain, sensor_names or ())
    next_obs, values = replay(rc._env, batch_physics, batch_actions, probes)  # pylint: disable=protected-access

    observations = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
    features = torch.as_tensor(values["features"], dtype=torch.float32, device=device) if extract_feats else None
    rew_arr = values["rewards"].astype(np.float32)
    rewards = {
        task: torch.as_tensor(rew_arr[:, i : i + 1], dtype=torch.float32, device=device)
        for i, task in enumerate(tasks)
    }
    return observations, features, rewards, rc.reward_functions
