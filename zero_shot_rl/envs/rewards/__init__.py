"""Module for constructing reward functions."""
import importlib
import torch
from typing import List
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
