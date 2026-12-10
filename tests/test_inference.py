"""Contract of the shared inference core: rollout shapes, latent broadcasting, IQM."""

import unittest

import numpy as np
import torch

from zero_shot_rl.inference.metrics import iqm
from zero_shot_rl.inference.rollout import make_envs, rollout


class _Actor:
    """Stand-in agent whose deterministic action is tanh of the first action-many latent entries."""

    def actor(self, obs, z, std, sample=False):
        return torch.tanh(z[:, :6]).expand(len(obs), -1), None


class RolloutTest(unittest.TestCase):
    def setUp(self):
        self.envs = make_envs("walker", [0, 1])
        self.addCleanup(lambda: [env.close() for env in self.envs])

    def test_shapes_and_returns(self):
        z = torch.linspace(-1, 1, 8)
        ep = rollout(_Actor(), self.envs, z, reward_fn=lambda p: float(p.torso_height()),
                     probes={"upright": lambda p: p.torso_upright()},
                     record=("observations", "next_observations", "physics"), stride=4, max_steps=10)
        self.assertEqual(ep.actions.shape, (2, 10, 6))
        self.assertEqual(ep.rewards.shape, (2, 10))
        np.testing.assert_allclose(ep.returns, ep.rewards.sum(1))
        self.assertEqual(ep.probes["upright"].shape, (2, 10))
        self.assertEqual(ep.observations.shape, (2, 3, 24))  # steps 0, 4, 8
        self.assertEqual(ep.next_observations.shape, (2, 10, 24))
        np.testing.assert_array_equal(ep.observations[:, 1], ep.next_observations[:, 3])
        self.assertEqual(ep.physics.shape[:2], (2, 3))
        self.assertIsNone(ep.frames)
        self.assertEqual(ep.steps, 20)

    def test_full_episode_stops_at_time_limit(self):
        ep = rollout(_Actor(), self.envs, torch.zeros(8))
        self.assertEqual(ep.actions.shape[1], 1000)
        self.assertIsNone(ep.rewards)

    def test_latent_per_env_and_mismatch(self):
        zs = torch.stack([torch.full((8,), -1.0), torch.full((8,), 1.0)])
        ep = rollout(_Actor(), self.envs, zs, max_steps=1)
        np.testing.assert_allclose(ep.actions[:, 0, 0], np.tanh([-1.0, 1.0]), rtol=1e-6)
        with self.assertRaises(ValueError):
            rollout(_Actor(), self.envs, torch.zeros(3, 8), max_steps=1)
        with self.assertRaises(ValueError):
            rollout(_Actor(), self.envs, torch.zeros(8), record=("video",))


class MetricsTest(unittest.TestCase):
    def test_iqm(self):
        self.assertAlmostEqual(iqm([0, 1, 2, 3, 4, 5, 6, 100]), 3.5)
        with self.assertRaises(ValueError):
            iqm([])


if __name__ == "__main__":
    unittest.main()
