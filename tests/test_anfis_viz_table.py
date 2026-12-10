import copy
import unittest

import numpy as np
import torch

from zero_shot_rl.analysis.anfis_semantic_viz import paths
from zero_shot_rl.analysis.anfis_semantic_viz.loaders import load_fb_agent
from zero_shot_rl.analysis.anfis_semantic_viz.states import build_task_set, rollout_files
from zero_shot_rl.analysis.anfis_semantic_viz.table import build_rule_table
from zero_shot_rl.analysis.anfis_semantic_viz.zspace import latent_on
from zero_shot_rl.latent.geometry import angle_deg
from zero_shot_rl.latent.anfis import load_anfis

HAVE_DATA = (
    paths.FB_CKPT.exists()
    and all(p.exists() for p in rollout_files("stand", "zr"))
    and paths.anfis_ckpt("stand", 1000).exists()
)


def permute_terms(model, sensor: int, perm):
    """Relabel the terms of one sensor: new term j is old term perm[j]; rules keep their meaning."""
    m = copy.deepcopy(model)
    perm = np.asarray(perm)
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm))
    mem = m.memberships[sensor]
    with torch.no_grad():
        mem.centers.copy_(mem.centers[perm])
        mem.raw_sigma.copy_(mem.raw_sigma[perm])
        m.rule_indices[:, sensor] = torch.as_tensor(inv)[m.rule_indices[:, sensor]]
    return m


@unittest.skipUnless(HAVE_DATA, "rollouts, checkpoints or FB model missing")
class TableTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        agent = load_fb_agent(torch.device("cpu"))
        cls.model, cls.meta = load_anfis(paths.anfis_ckpt("stand", 1000))
        cls.states = build_task_set(agent, "stand", "zr")
        cls.executed = cls.meta["z_r"].float()
        cls.table = build_rule_table(cls.model, cls.states, "stand", "zr", 1000, cls.executed)

    def test_table_reproduces_model(self):
        self.assertLess(self.table.checks["table_max_abs_error"], 1e-5)

    def test_physical_coefficients_by_hand(self):
        row = next(r for r in self.table.rows if r["stored_index"] == 7)
        x = self.states.sensors[123].astype(np.float64)
        xn = self.model.normalize(torch.as_tensor(x, dtype=torch.float32))
        f_model = float(self.model.consequent(xn)[7, 0])
        f_table = sum(row[f"{n}_slope"] * x[i] for i, n in enumerate(paths.SENSORS)) + row["intercept"]
        self.assertAlmostEqual(f_model, f_table, places=4)

    def test_importance_equals_zeroing_the_rule(self):
        row = self.table.rows[0]
        k = row["stored_index"]
        zeroed = copy.deepcopy(self.model)
        with torch.no_grad():
            zeroed.consequent.weight[k] = 0
            zeroed.consequent.bias[k] = 0
        angle = angle_deg(latent_on(self.model, self.states), latent_on(zeroed, self.states))
        self.assertAlmostEqual(angle, row["importance_deg"], places=2)

    def test_support_sums_to_one(self):
        self.assertAlmostEqual(self.table.checks["support_sum"], 1.0, places=4)

    def test_table_is_invariant_to_term_order(self):
        permuted = permute_terms(permute_terms(self.model, 0, [2, 0, 1]), 2, [1, 2, 0])
        sens = torch.as_tensor(self.states.sensors[:500])
        self.assertLess(float((permuted(sens) - self.model(sens)).abs().max()), 1e-5)
        t2 = build_rule_table(permuted, self.states, "stand", "zr", 1000, self.executed)
        a = {r["rank_tuple"]: r for r in self.table.rows}
        b = {r["rank_tuple"]: r for r in t2.rows}
        self.assertEqual(set(a), set(b))
        for key, ra in a.items():
            for field in ("importance_deg", "support", "intercept", "torso_height_center", "horizontal_velocity_sigma"):
                self.assertAlmostEqual(ra[field], b[key][field], places=3)


if __name__ == "__main__":
    unittest.main()
