"""Module for constructing reward functions."""
import importlib
import torch
from typing import List, Dict, Tuple
import numpy as np
import zero_shot_rl.envs.dmc_tasks as cdmc
from zero_shot_rl.utils import set_seed_everywhere

# NOTE: These default tasks aren't actually used;
# we just need to specify one to get the env to load
DEFAULT_TASKS = {
    "walker": "flip",
    "point_mass_maze": "reach_bottom_left",
    "cheetah": "run_backward",
    "quadruped": "jump",
}


class RewardFunctionConstructor:
    """
    Given a domain and tasks, constructs a set of reward functions.
    """

    def __init__(
        self,
        domain_name: str,
        task_names: List[str],
        seed: int,
        device: torch.device,
        hardcode_seed: int = None,
    ):
        if hardcode_seed is not None:
            set_seed_everywhere(hardcode_seed)
        self._env = cdmc.make(
            domain=domain_name,
            task=DEFAULT_TASKS[domain_name],
            environment_kwargs={"flat_observation": True},
            task_kwargs={"random": seed},
        )

        self.domain_name = domain_name
        self.task_names = task_names
        self.device = device
        self.reward_functions = {}
        for task in task_names:
            self.reward_functions[task] = importlib.import_module(
                f"zero_shot_rl.envs.rewards.{domain_name}.{task}"
            ).reward_function

    def __call__(self, physics):
        return [float(self.reward_functions[task](physics)) for task in self.task_names]

    def process_timesteps(
        self, batch_physics: np.ndarray, batch_actions: np.ndarray
    ) -> Tuple[torch.tensor, Dict[str, torch.tensor]]:
        """
        Given a set of timesteps from an offline dataset, return observations and
        rewards for all tasks.
        """
        observations, rewards = [], []

        for physics, action in zip(batch_physics, batch_actions):
            self._env.physics.set_state(physics)
            assert (physics == self._env.physics.get_state()).all()
            timestep = self._env.step(action)
            observations.append(timestep.observation["observations"])
            rewards.append(self(self._env.physics))

        observations = np.array(observations)
        observations = torch.tensor(
            observations, dtype=torch.float32, device=self.device
        )

        rewards_dict = {}
        for i, task in enumerate(self.task_names):
            rewards_dict[task] = torch.tensor(
                rewards, dtype=torch.float32, device=self.device
            )[:, i].unsqueeze(-1)

        return observations, rewards_dict
