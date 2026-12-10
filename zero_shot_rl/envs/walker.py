"""Walker environment factory."""


import zero_shot_rl.envs.dmc_tasks as cdmc
from zero_shot_rl.envs.dynamics import make_shifted_env

STEPS = 1000  # episode length


def make_env(seed, dynamics=None):
    """`dynamics` is a config of zero_shot_rl.envs.dynamics; None gives the stock environment."""
    if dynamics is not None:
        return make_shifted_env(seed, dynamics)
    return cdmc.make(
        domain="walker",
        task="flip",
        environment_kwargs={"flat_observation": True},
        task_kwargs={"random": seed},
    )
