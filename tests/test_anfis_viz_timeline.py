import unittest

import numpy as np
import torch

from zero_shot_rl.analysis.anfis_semantic_viz import paths
from zero_shot_rl.analysis.anfis_semantic_viz.phase5_figures import check_logged_strengths, rollout_file
from zero_shot_rl.analysis.anfis_semantic_viz.rollout import load_rollout
from zero_shot_rl.analysis.anfis_semantic_viz.timeline import pick_episodes, top_rules
from zero_shot_rl.latent.anfis import load_anfis


class Pure(unittest.TestCase):
    def test_pick_episodes(self):
        r = np.array([[1.0, 1.0], [5.0, 5.0], [0.0, 0.5]])
        self.assertEqual(pick_episodes(r), (1, 2))

    def test_top_rules_by_mean_strength(self):
        w = np.zeros((10, 5))
        w[:, 3] = 0.6
        w[:5, 1] = 0.9
        w[:, 4] = 0.2
        self.assertEqual(list(top_rules(w)), [3, 1, 4])


class Real(unittest.TestCase):
    def test_logged_strengths_match_recomputed(self):
        for task in paths.TASKS:
            for kind in ("zr", "zft"):
                p = rollout_file(task, kind)
                if not p.exists() or not paths.anfis_ckpt(task, 1000).exists():
                    self.skipTest("rollouts or checkpoints missing")
                model, _ = load_anfis(paths.anfis_ckpt(task, 1000))
                arrays, _ = load_rollout(p)
                self.assertLess(check_logged_strengths(model, arrays), 1e-5)

    def test_check_detects_a_wrong_model(self):
        p = rollout_file("stand", "zr")
        if not p.exists():
            self.skipTest("rollouts missing")
        model, _ = load_anfis(paths.anfis_ckpt("stand", 1030))  # a different seed's ANFIS
        arrays, _ = load_rollout(p)
        self.assertGreater(check_logged_strengths(model, arrays), 1e-3)
        self.assertIsInstance(torch.zeros(1), torch.Tensor)


if __name__ == "__main__":
    unittest.main()
