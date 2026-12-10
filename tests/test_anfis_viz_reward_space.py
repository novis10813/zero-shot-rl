import unittest

import numpy as np

from zero_shot_rl.analysis.anfis_semantic_viz import paths
from zero_shot_rl.analysis.anfis_semantic_viz.reward_space import (
    ale_1d,
    h_statistic,
    ice_curves,
    partial_dependence_1d,
    true_reward_function,
)
from zero_shot_rl.analysis.anfis_semantic_viz.rollout import load_rollout


class Real(unittest.TestCase):
    def test_true_reward_function_matches_logged_reward(self):
        for task in paths.TASKS:
            p = paths.ROLLOUT_DIR / f"{task}_zr.npz"
            if not p.exists():
                self.skipTest("rollouts missing")
            a, _ = load_rollout(p)
            x = a["sensors"].reshape(-1, 4).astype(np.float64)
            np.testing.assert_allclose(true_reward_function(task)(x), a["r_true"].reshape(-1), atol=1e-4)


class Synthetic(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.x = self.rng.uniform(-1, 1, size=(4000, 4))

    def test_ale_recovers_additive_parts(self):
        f = lambda x: x[:, 0] + x[:, 1] ** 2  # noqa: E731
        for j, truth in ((0, lambda v: v), (1, lambda v: v**2)):
            edges, ale = ale_1d(f, self.x, j, bins=30)
            t = truth(edges)
            t = t - np.average((t[:-1] + t[1:]) / 2)
            self.assertGreater(np.corrcoef(ale, t)[0, 1], 0.995)
            self.assertLess(np.abs(ale - t).max(), 0.1)

    def test_ale_ignores_a_correlated_but_unused_column(self):
        z = self.rng.normal(size=4000)
        x = np.stack([z, z + 0.3 * self.rng.normal(size=4000), self.rng.normal(size=4000), self.rng.normal(size=4000)], 1)
        f = lambda v: v[:, 0]  # noqa: E731
        _, ale1 = ale_1d(f, x, 1, bins=20)
        _, ale0 = ale_1d(f, x, 0, bins=20)
        self.assertLess(np.abs(ale1).max(), 1e-9)
        self.assertGreater(np.ptp(ale0), 3.0)

    def test_h_statistic(self):
        h, strength = h_statistic(lambda v: v[:, 0] * v[:, 1], self.x, 0, 1)
        self.assertGreater(h, 0.9)
        self.assertGreater(strength, 0.2)
        h, strength = h_statistic(lambda v: v[:, 0] + v[:, 1], self.x, 0, 1)
        self.assertLess(h, 0.05)
        self.assertLess(strength, 0.02)
        _, strength = h_statistic(lambda v: v[:, 0] * v[:, 1], self.x, 2, 3)
        self.assertLess(strength, 0.03)  # unused columns: tiny strength even though H is noise / noise

    def test_mean_ice_equals_partial_dependence(self):
        f = lambda v: np.sin(v[:, 0]) * v[:, 1] + v[:, 2]  # noqa: E731
        grid = np.linspace(-1, 1, 7)
        bg = self.x[:300]
        manual = np.array([f(np.column_stack([np.full(300, g), bg[:, 1:]])).mean() for g in grid])
        np.testing.assert_allclose(ice_curves(f, bg, 0, grid).mean(0), manual, atol=1e-12)
        np.testing.assert_allclose(partial_dependence_1d(f, bg, 0, grid), manual, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
