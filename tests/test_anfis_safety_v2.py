import math
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from zero_shot_rl.analysis.anfis_safety_v2.decomposition import (
    discounted_returns,
    normalize_latent,
    predict_q_decomposition,
    rule_dictionary,
    rule_rewards,
    select_rules_by_threshold,
    sensor_channel_dictionary,
    sensor_channel_rewards,
    switch_latent,
    switch_rule_latent,
)
from zero_shot_rl.analysis.anfis_safety_v2.monitor import aligned_window, find_breach, predicted_drop_step
from zero_shot_rl.latent.anfis import ANFIS, weighted_z

D, DZ, N = 4, 12, 64


def _model() -> ANFIS:
    torch.manual_seed(0)
    sensors = [{"name": f"s{i}", "num_terms": 3, "membership": "gaussian"} for i in range(D)]
    model = ANFIS(sensors=sensors, out_dim=1, consequent="first_order", normalize_inputs=True)
    x = torch.randn(N, D) * torch.tensor([1.0, 2.0, 0.5, 3.0]) + 1.0
    model.init_from_data(x)
    with torch.no_grad():
        model.consequent.weight.normal_()
        model.consequent.bias.normal_()
    return model.eval()


def _data():
    torch.manual_seed(1)
    return torch.randn(N, D) * 2.0, torch.randn(N, DZ)


class _TwinHeadFB:
    def __init__(self, obs_dim: int, act_dim: int):
        g = torch.Generator().manual_seed(2)
        self.a = torch.randn(obs_dim + act_dim + DZ, DZ, generator=g)
        self.b = torch.randn(obs_dim + act_dim + DZ, DZ, generator=g)

    def forward_representation(self, obs, action, z):
        h = torch.cat([obs, action, z], dim=-1)
        return h @ self.a, torch.tanh(h @ self.b)


class DecompositionTest(unittest.TestCase):
    def test_channels_and_bias_sum_to_model_output(self):
        model, (x, _) = _model(), _data()
        r_channels, r_bias = sensor_channel_rewards(model, x)
        self.assertEqual(r_channels.shape, (N, D))
        self.assertEqual(r_bias.shape, (N,))
        total = model(x).squeeze(-1)
        self.assertLess(float((r_channels.sum(-1) + r_bias - total).abs().max()), 1e-5)

    def test_dictionary_sums_to_weighted_z_numerator(self):
        model, (x, b) = _model(), _data()
        u_channels, u_bias, u_task = sensor_channel_dictionary(model, x, b)
        self.assertEqual(u_channels.shape, (D, DZ))
        unnormalized = (model(x).reshape(-1, 1).T @ b).squeeze(0) / N
        self.assertLess(float((u_task - unnormalized).abs().max()), 1e-5)
        self.assertLess(float((u_channels.sum(0) + u_bias - u_task).abs().max()), 1e-6)
        z_ref = weighted_z(model(x), b)
        self.assertLess(float((normalize_latent(u_task) - z_ref).abs().max()), 1e-5)

    def test_switch_latent_norm_and_exact_channel_removal(self):
        model, (x, b) = _model(), _data()
        u_channels, u_bias, u_task = sensor_channel_dictionary(model, x, b)
        u_full, z_full = switch_latent(u_channels, u_bias, torch.ones(D))
        self.assertLess(float((u_full - u_task).abs().max()), 1e-6)
        self.assertAlmostEqual(float(z_full.norm()), math.sqrt(DZ), places=4)
        w = torch.ones(D)
        w[2] = 0.0
        u_new, z_new = switch_latent(u_channels, u_bias, w)
        self.assertLess(float((u_new - (u_task - u_channels[2])).abs().max()), 1e-6)
        self.assertAlmostEqual(float(z_new.norm()), math.sqrt(DZ), places=4)

    def test_q_decomposition_is_exact_on_twin_heads(self):
        model, (x, b) = _model(), _data()
        u_channels, u_bias, u_task = sensor_channel_dictionary(model, x, b)
        agent = SimpleNamespace(FB=_TwinHeadFB(6, 3))
        obs, action = torch.randn(20, 6), torch.randn(20, 3)
        z = switch_latent(u_channels, u_bias, torch.ones(D))[1]
        out = predict_q_decomposition(agent, obs, action, z, u_channels, u_bias)
        self.assertLess(out["max_decomp_err"], 1e-5)
        self.assertEqual(out["q_channels"].shape, (20, D))
        f1, f2 = agent.FB.forward_representation(obs, action, z.expand(20, -1))
        expected = (0.5 * (f1 + f2)).double() @ u_task.double()
        self.assertLess(float((out["q_total"] - expected).abs().max()), 1e-5)
        per_row_z = z.expand(20, -1).clone()
        out_rows = predict_q_decomposition(agent, obs, action, per_row_z, u_channels, u_bias)
        self.assertLess(float((out_rows["q_total"] - out["q_total"]).abs().max()), 1e-12)

    def test_discounted_returns_closed_form(self):
        g = discounted_returns(np.array([1.0, 2.0, 3.0]), gamma=0.5)
        np.testing.assert_allclose(g, [1 + 1.0 + 0.75, 2 + 1.5, 3.0])
        const = discounted_returns(np.ones(5), gamma=0.9)
        np.testing.assert_allclose(const[0], (1 - 0.9**5) / (1 - 0.9))
        batch = discounted_returns(np.ones((2, 3)), gamma=1.0)
        np.testing.assert_allclose(batch, [[3, 2, 1], [3, 2, 1]])


class RuleSwitchingTest(unittest.TestCase):
    def test_rule_rewards_sum_to_model_output(self):
        model, (x, _) = _model(), _data()
        r_rules = rule_rewards(model, x)
        self.assertEqual(r_rules.shape, (N, model.num_rules))
        self.assertLess(float((r_rules.sum(-1) - model(x).squeeze(-1)).abs().max()), 1e-5)

    def test_rule_dictionary_sums_to_task_latent_and_matches_channels(self):
        model, (x, b) = _model(), _data()
        u_rules, u_task, x_bar, w_sum = rule_dictionary(model, x, b)
        self.assertEqual(u_rules.shape, (model.num_rules, DZ))
        self.assertEqual(x_bar.shape, (model.num_rules, D))
        self.assertLess(float((u_rules.sum(0) - u_task).abs().max()), 1e-6)
        self.assertLess(float((normalize_latent(u_task) - weighted_z(model(x), b)).abs().max()), 1e-5)
        self.assertLess(float((u_task - sensor_channel_dictionary(model, x, b)[2]).abs().max()), 1e-5)
        self.assertAlmostEqual(float(w_sum.sum()), N, places=3)

    def test_firing_center_is_weighted_mean_of_raw_sensors(self):
        model, (x, b) = _model(), _data()
        _, _, x_bar, w_sum = rule_dictionary(model, x, b)
        w_bar = model.firing_weights(x)
        k = int(w_sum.argmax())
        expected = (w_bar[:, k : k + 1] * x).sum(0) / w_bar[:, k].sum()
        self.assertLess(float((x_bar[k] - expected).abs().max()), 1e-4)

    def test_select_rules_by_threshold_needs_active_and_above(self):
        x_bar = torch.tensor([[0.0, 1.0], [0.0, 2.0], [0.0, 0.5], [0.0, 3.0]])
        w_sum = torch.tensor([1.0, 1e-4, 1.0, 1.0])
        mask = select_rules_by_threshold(x_bar, w_sum, sensor_idx=1, threshold=0.8)
        self.assertEqual(mask.dtype, torch.bool)
        self.assertEqual(mask.tolist(), [True, False, False, True])

    def test_switch_rule_latent_zero_removes_and_neg_flips_selected_rules(self):
        model, (x, b) = _model(), _data()
        u_rules, u_task, _, _ = rule_dictionary(model, x, b)
        selected = torch.zeros(model.num_rules, dtype=torch.bool)
        selected[[1, 5, 7]] = True
        u_zero, z_zero = switch_rule_latent(u_rules, selected, 0.0)
        self.assertLess(float((u_zero - u_rules[~selected].sum(0)).abs().max()), 1e-6)
        u_neg, _ = switch_rule_latent(u_rules, selected, -1.0)
        self.assertLess(float((u_neg - (u_rules[~selected].sum(0) - u_rules[selected].sum(0))).abs().max()), 1e-6)
        u_one, _ = switch_rule_latent(u_rules, selected, 1.0)
        self.assertLess(float((u_one - u_task).abs().max()), 1e-6)
        self.assertAlmostEqual(float(z_zero.norm()), math.sqrt(DZ), places=4)


class MonitorTest(unittest.TestCase):
    def test_find_breach_event_types(self):
        height, upright = np.ones(200), np.ones(200)
        self.assertEqual(find_breach(height, upright), ("no_fall", None))
        height[120:] = 0.4
        self.assertEqual(find_breach(height, upright), ("fall", 120))
        upright[10:] = 0.1
        self.assertEqual(find_breach(height, upright), ("down_at_burn_in", None))

    def test_predicted_drop_and_aligned_window(self):
        q = 1.0 + 0.01 * np.sin(np.arange(300))
        q[170:] -= 1.0
        self.assertEqual(predicted_drop_step([q], 200), 170)
        self.assertIsNone(predicted_drop_step([np.ones(300)], 200))
        self.assertIsNone(predicted_drop_step([q], 30))
        window = aligned_window(q, 200)
        self.assertEqual(window.shape, (110,))
        self.assertIsNone(aligned_window(q, 50))


if __name__ == "__main__":
    unittest.main()
