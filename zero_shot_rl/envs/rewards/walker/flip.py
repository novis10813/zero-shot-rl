"""module for retrieving flip reward function from dm_control suite walker"""

from zero_shot_rl.envs.dmc_tasks.walker import flip

reward_function = flip()._task.get_reward  # pylint: disable=protected-access
