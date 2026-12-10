import unittest

import numpy as np
import torch

from zero_shot_rl.analysis.anfis_semantic_viz import paths
from zero_shot_rl.analysis.anfis_semantic_viz.loaders import load_fb_agent
from zero_shot_rl.analysis.anfis_semantic_viz.states import (
    AlignmentError,
    backward_of,
    build_pool_set,
    build_task_set,
    check_alignment,
    rollout_files,
)
from zero_shot_rl.analysis.anfis_semantic_viz.zspace import latent_on
from zero_shot_rl.latent.anfis import rule_contributions
from zero_shot_rl.latent.geometry import angle_deg, latent_from_sum
from zero_shot_rl.latent.anfis import load_anfis, weighted_z
from zero_shot_rl.inference.episodes import load_episode

ALL_FILES = [p for t in paths.TASKS for k in ("zr", "zft") for p in rollout_files(t, k)]
HAVE_DATA = paths.FB_CKPT.exists() and all(p.exists() for p in ALL_FILES) and paths.anfis_ckpt("stand", 1000).exists()


@unittest.skipUnless(HAVE_DATA, "rollouts, checkpoints or FB model missing")
class StatesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = load_fb_agent(torch.device("cpu"))
        cls.model, cls.meta = load_anfis(paths.anfis_ckpt("stand", 1000))
        cls.states = build_task_set(cls.agent, "stand", "zr")

    def test_every_rollout_file_is_aligned(self):
        for p in ALL_FILES:
            a, _ = load_episode(p)
            check_alignment(a["obs_next"], a["sensors"])

    def test_planted_shift_is_caught(self):
        a, _ = load_episode(paths.ROLLOUT_DIR / "stand_zr.npz")
        with self.assertRaises(AlignmentError):
            check_alignment(a["obs_next"][:, 1:], a["sensors"][:, :-1])

    def test_misaligned_pairing_changes_z(self):
        s = self.states
        a, _ = load_episode(paths.ROLLOUT_DIR / "stand_zr.npz")
        shifted_b = backward_of(self.agent, a["obs_next"][:, :-1]).reshape(-1, s.backward.shape[1])
        sens = torch.as_tensor(a["sensors"][:, 1:].reshape(-1, 4))  # sensors one step later than B's observation
        good = latent_on(self.model, s)
        bad = weighted_z(self.model(sens), torch.as_tensor(shifted_b))
        aligned_sens = torch.as_tensor(a["sensors"][:, :-1].reshape(-1, 4))
        aligned = weighted_z(self.model(aligned_sens), torch.as_tensor(shifted_b))
        self.assertGreater(angle_deg(bad, aligned), 1e-3)
        self.assertLess(angle_deg(good, aligned), 5.0)

    def test_z_identity(self):
        s = self.states
        sens = torch.as_tensor(s.sensors)
        b = torch.as_tensor(s.backward)
        u = rule_contributions(self.model, sens, b)
        z_sum = latent_from_sum(u.sum(0))
        z_ref = latent_on(self.model, s)
        self.assertLess(float((z_sum - z_ref).abs().max()), 1e-4)

    def test_backward_cache_matches_fresh_compute(self):
        a, _ = load_episode(paths.ROLLOUT_DIR / "stand_zr.npz")
        fresh = backward_of(self.agent, a["obs_next"][:1, :50])
        again = backward_of(self.agent, a["obs_next"][:1, :50])
        np.testing.assert_array_equal(fresh, again)
        np.testing.assert_allclose(self.states.backward[:50], fresh.reshape(50, -1), atol=1e-5)

    def test_equal_weight_per_file(self):
        pool = build_pool_set(self.agent, "zft")
        counts = np.bincount(pool.task_index)
        self.assertEqual(len(set(counts.tolist())), 1)
        self.assertEqual(len(pool), 4 * 3 * 10 * 1000)
        self.assertEqual(len(build_pool_set(self.agent, "zr")), 4 * 10 * 1000)


if __name__ == "__main__":
    unittest.main()
