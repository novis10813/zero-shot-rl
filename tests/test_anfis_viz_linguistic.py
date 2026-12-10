"""Linguistic rule labels: rule strength factorizes into per-sensor term weights, and labels follow them."""
import unittest

import numpy as np
import torch

from zero_shot_rl.analysis.anfis_semantic_viz.linguistic import rule_sentence, term_labels, term_weights
from zero_shot_rl.analysis.anfis_semantic_viz.paths import ANALYZED_SEED, TASKS, anfis_ckpt
from zero_shot_rl.analysis.anfis_semantic_viz.table import _physical_terms
from zero_shot_rl.latent.anfis import load_anfis


class TestLinguistic(unittest.TestCase):
    @unittest.skipUnless(anfis_ckpt(TASKS[0], ANALYZED_SEED).exists(), "T6.5 checkpoint missing")
    def test_rule_strength_is_product_of_term_weights(self):
        model, _ = load_anfis(anfis_ckpt("walk", ANALYZED_SEED))
        centers, sigmas, _, mean, std = _physical_terms(model)
        x = mean + std * np.random.default_rng(0).normal(size=(500, 4))
        with torch.no_grad():
            w = model.firing_weights(torch.as_tensor(x, dtype=torch.float32)).double().numpy()
        p = [term_weights(x[:, i], centers[i], sigmas[i], model.temperature) for i in range(4)]
        idx = model.rule_indices.numpy()
        prod = np.prod([p[i][:, idx[:, i]] for i in range(4)], axis=0)
        np.testing.assert_allclose(w, prod, atol=1e-5)

    def test_wide_term_is_any_and_far_term_is_rare(self):
        x = np.linspace(0.0, 1.0, 200)
        labels = term_labels(x, centers=[0.5, 50.0], sigmas=[10.0, 1.0], temperature=2.0)
        self.assertEqual([t["name"] for t in labels], ["LOW", "HIGH"])
        self.assertEqual([t["status"] for t in labels], ["ANY", "RARE"])

    def test_any_condition_is_left_out(self):
        labels = [
            [{"name": "LOW", "status": ""}, {"name": "HIGH", "status": "ANY"}],
            [{"name": "LOW", "status": "RARE"}, {"name": "HIGH", "status": ""}],
            [{"name": "LOW", "status": "ANY"}, {"name": "HIGH", "status": ""}],
            [{"name": "LOW", "status": "ANY"}, {"name": "HIGH", "status": ""}],
        ]
        self.assertEqual(rule_sentence("1-0-1-0", labels), "upright is **LOW** (rarely met) AND velocity is **HIGH**")
        self.assertEqual(rule_sentence("1-1-0-0", labels), "upright is **HIGH**")


if __name__ == "__main__":
    unittest.main()
