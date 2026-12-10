"""module for retrieving escape reward function from dm_control suite quadruped"""

from zero_shot_rl.envs.dmc_tasks.quadruped import escape

reward_function = escape()._task.get_reward  # pylint: disable=protected-access
