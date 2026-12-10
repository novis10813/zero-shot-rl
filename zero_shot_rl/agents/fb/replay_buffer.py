"""Module defining the replay buffer for the FB agent."""
from pathlib import Path
import torch
from zero_shot_rl.envs.rewards import RewardFunctionConstructor
from typing import Dict, Tuple

from zero_shot_rl.agents.base import OfflineReplayBuffer
from zero_shot_rl.inference.replay import replay


class FBReplayBuffer(OfflineReplayBuffer):
    """Forward backward replay buffer."""

    def __init__(
        self,
        reward_constructor: RewardFunctionConstructor,
        dataset_path: Path,
        discount: float,
        transitions: int,
        device: torch.device,
        relabel: bool = False,
        task: str = None,
        action_condition: dict = None,
    ):
        super().__init__(
            reward_constructor=reward_constructor,
            dataset_path=dataset_path,
            discount=discount,
            transitions=transitions,
            device=device,
            relabel=relabel,
            task=task,
            action_condition=action_condition,
        )
        self.reward_constructor = reward_constructor

    def sample_task_inference_transitions(
        self,
        inference_steps: int,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Sample transitions from the replay buffer for FB task inference.
        Args:
            inference_steps: number of transitions to sample
        Returns:
            z_inf_observations: observations for task inference
            z_inf_rewards: rewards for task inference
        """

        if len(self.storage) == 0:
            raise RuntimeError(
                "The replay buffer is empty. Task inference sampling"
                "can only be performed after the replay buffer has been"
                "loaded."
            )

        assert inference_steps <= len(self.storage["observations"])

        # sample transitions from the replay buffer for processing
        batch_indices = torch.randint(
            0, len(self.storage["observations"]), (inference_steps,)
        )

        batch_physics = self.storage["physics"][batch_indices]
        batch_actions = self.storage["actions"][batch_indices].detach().cpu().numpy()

        rc = self.reward_constructor
        observations, values = replay(rc._env, batch_physics, batch_actions, {"rewards": rc})
        z_inf_observations = torch.tensor(observations, dtype=torch.float32, device=rc.device)
        rewards = torch.tensor(values["rewards"], dtype=torch.float32, device=rc.device)
        z_inf_rewards = {task: rewards[:, i].unsqueeze(-1) for i, task in enumerate(rc.task_names)}

        return z_inf_observations, z_inf_rewards
