"""
module for retrieving reach_bottom_right reward function
 from dm_control suite point_mass_maze
 """

from zero_shot_rl.envs.dmc_tasks.point_mass_maze import reach_bottom_right

reward_function = (
    reach_bottom_right()._task.get_reward  # pylint: disable=protected-access
)
