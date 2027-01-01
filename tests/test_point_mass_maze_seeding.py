"""The Maze start position comes from the env's own RNG, not numpy's global one."""

import unittest

import numpy as np

from zero_shot_rl.envs.sensors import make_domain_env


def _first_state(seed: int):
    env = make_domain_env("point_mass_maze", seed)
    try:
        observation = env.reset().observation["observations"]
        return env.physics.data.qpos[:2].copy(), np.array(observation, copy=True)
    finally:
        env.close()


class PointMassMazeSeedingTest(unittest.TestCase):
    def setUp(self):
        state = np.random.get_state()
        self.addCleanup(np.random.set_state, state)

    def test_same_seed_is_bit_exact_whatever_the_global_rng_holds(self):
        np.random.seed(0)
        qpos_a, obs_a = _first_state(7)
        np.random.seed(123)
        np.random.uniform(size=17)
        qpos_b, obs_b = _first_state(7)
        np.testing.assert_array_equal(qpos_a, qpos_b)
        np.testing.assert_array_equal(obs_a, obs_b)

    def test_seeds_draw_distinct_starts_in_the_top_left_room(self):
        np.random.seed(0)
        qpos_a, _ = _first_state(7)
        np.random.seed(0)
        qpos_b, _ = _first_state(8)
        self.assertFalse(np.array_equal(qpos_a, qpos_b))
        for x, y in (qpos_a, qpos_b):
            self.assertTrue(-0.29 <= x <= -0.15)
            self.assertTrue(0.15 <= y <= 0.29)


if __name__ == "__main__":
    unittest.main()
