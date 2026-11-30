"""CPU-only unit tests for the Soft FB agent."""

import math
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch
import yaml

from agents.base import Batch, load_agent
from agents.fb.agent import FB
from agents.soft_fb.agent import SoftFB
from agents.soft_fb.models import rescale_eval_z


def _make_agent(
    obs_dim: int = 6,
    act_dim: int = 3,
    z_dim: int = 8,
    batch_size: int = 16,
    eval_z_norm: float = 1.0,
    q_aggregation: str = "mean",
) -> SoftFB:
    return SoftFB(
        observation_length=obs_dim,
        action_length=act_dim,
        preprocessor_hidden_dimension=32,
        preprocessor_output_dimension=16,
        preprocessor_hidden_layers=1,
        preprocessor_activation="relu",
        z_dimension=z_dim,
        forward_hidden_dimension=32,
        forward_hidden_layers=1,
        forward_number_of_features=2,
        backward_hidden_dimension=32,
        backward_hidden_layers=1,
        actor_hidden_dimension=32,
        actor_hidden_layers=1,
        forward_activation="relu",
        backward_activation="relu",
        actor_activation="relu",
        actor_learning_rate=1e-3,
        critic_learning_rate=1e-3,
        entropy_critic_learning_rate=1e-3,
        learning_rate_coefficient=1.0,
        orthonormalisation_coefficient=1.0,
        discount=0.98,
        batch_size=batch_size,
        z_mix_ratio=0.5,
        gaussian_actor=True,
        std_dev_clip=0.3,
        std_dev_schedule="0.2",
        tau=0.05,
        q_aggregation=q_aggregation,
        eval_z_norm=eval_z_norm,
        device=torch.device("cpu"),
        name="soft_fb",
    )


def _make_batch(obs_dim: int = 6, act_dim: int = 3, batch_size: int = 16) -> Batch:
    return Batch(
        observations=torch.randn(batch_size, obs_dim),
        actions=torch.tanh(torch.randn(batch_size, act_dim)),
        rewards=torch.zeros(batch_size, 1),
        next_observations=torch.randn(batch_size, obs_dim),
        discounts=torch.full((batch_size, 1), 0.98),
        not_dones=torch.ones(batch_size, 1),
    )


class TestSoftFB(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        np.random.seed(0)

    def test_update_losses_finite_and_params_change(self):
        agent = _make_agent()
        self.assertIsInstance(agent, FB)
        batch = _make_batch()

        f_before = [p.clone() for p in agent.FB.forward_representation.parameters()]
        b_before = [p.clone() for p in agent.FB.backward_representation.parameters()]
        a_before = [p.clone() for p in agent.actor.parameters()]
        qh_before = [p.clone() for p in agent.entropy_critic.parameters()]

        metrics = agent.update(batch, step=0)

        expected_keys = {
            "train/forward_backward_total_loss",
            "train/entropy_critic_loss",
            "train/actor_loss",
            "train/actor_log_prob",
            "train/actor_temperature",
        }
        self.assertTrue(expected_keys.issubset(metrics.keys()))
        for v in metrics.values():
            self.assertTrue(math.isfinite(float(v)), f"Non-finite metric: {v}")

        for name, before, module in [
            ("F", f_before, agent.FB.forward_representation),
            ("B", b_before, agent.FB.backward_representation),
            ("actor", a_before, agent.actor),
            ("Q_H", qh_before, agent.entropy_critic),
        ]:
            changed = any(
                not torch.allclose(p0, p1)
                for p0, p1 in zip(before, module.parameters())
            )
            self.assertTrue(changed, f"{name} parameters did not change after update")

    def test_sample_z_and_eval_rescaling(self):
        agent = _make_agent(z_dim=16, eval_z_norm=0.75)
        zs = agent.sample_z(size=256)
        norms = zs.norm(dim=-1)
        self.assertTrue((norms > 0.0).all())
        self.assertTrue((norms < 1.0).all())
        self.assertLess(norms.min().item(), 0.2)
        self.assertGreater(norms.max().item(), 0.8)

        z_ball = torch.nn.functional.normalize(torch.randn(4, 16), dim=-1) * 0.4
        self.assertTrue(torch.allclose(rescale_eval_z(z_ball, 0.75), z_ball))

        z_sqrt_d = torch.nn.functional.normalize(torch.randn(4, 16), dim=-1) * math.sqrt(16)
        rescaled = rescale_eval_z(z_sqrt_d, 0.75)
        self.assertTrue(torch.allclose(rescaled.norm(dim=-1), torch.full((4,), 0.75), atol=1e-5))

    def test_squashed_gaussian_log_prob_matches_reference(self):
        agent = _make_agent(obs_dim=4, act_dim=2, z_dim=4)
        obs = torch.randn(10, 4)
        z = agent.sample_z(10)
        action, dist = agent.actor(obs, z, std=0.0, sample=True)
        a_clamped = action.clamp(-1.0 + 1e-6, 1.0 - 1e-6)

        log_prob = dist.log_prob(a_clamped).sum(-1)

        # Reference: log N(atanh(a); mu, std) - sum log(1 - a^2)
        u = torch.atanh(a_clamped)
        base = torch.distributions.Normal(dist.loc, dist.scale)
        ref_log_prob = (
            base.log_prob(u) - torch.log(1.0 - a_clamped.pow(2) + 1e-12)
        ).sum(-1)
        self.assertTrue(torch.allclose(log_prob, ref_log_prob, atol=1e-4))

    def test_temperature_and_entropy_behaviour(self):
        obs_dim, act_dim, z_dim = 4, 2, 8
        obs = torch.randn(32, obs_dim)
        direction = torch.nn.functional.normalize(torch.ones(1, z_dim), dim=-1)
        z_small = (0.1 * direction).expand(32, -1)
        z_large = (0.9 * direction).expand(32, -1)

        agent = _make_agent(obs_dim=obs_dim, act_dim=act_dim, z_dim=z_dim)
        m_small = agent.update_actor(obs, z_small, step=0)
        m_large = agent.update_actor(obs, z_large, step=0)
        self.assertAlmostEqual(m_small["train/actor_temperature"], 0.9, places=5)
        self.assertAlmostEqual(m_large["train/actor_temperature"], 0.1, places=5)
        self.assertGreater(m_small["train/actor_temperature"], m_large["train/actor_temperature"])

        # Optimizing Eq. 10 with non-zero F_theta(s, a, z)^T z trades off entropy vs reward:
        # smaller ||z|| has larger temperature (1 - ||z||) and smaller Q_R, yielding higher entropy.
        agent_low = _make_agent(obs_dim=obs_dim, act_dim=act_dim, z_dim=z_dim)
        agent_high = _make_agent(obs_dim=obs_dim, act_dim=act_dim, z_dim=z_dim)
        agent_high.load_state_dict(agent_low.state_dict())

        def _linear_f(observation: torch.Tensor, action: torch.Tensor, z: torch.Tensor):
            f_val = torch.zeros(observation.shape[0], z_dim, device=observation.device)
            f_val[:, :act_dim] = 5.0 * action
            return f_val, f_val

        for ag in (agent_low, agent_high):
            for p in ag.entropy_critic.parameters():
                p.data.zero_()
            ag.FB.forward_representation.forward = _linear_f

        for step in range(40):
            agent_low.update_actor(obs, z_small, step=step)
            agent_high.update_actor(obs, z_large, step=step)

        with torch.no_grad():
            a_low, d_low = agent_low.actor(obs, z_small, std=0.0, sample=True)
            a_high, d_high = agent_high.actor(obs, z_large, std=0.0, sample=True)
            ent_low = -agent_low._safe_log_prob(d_low, a_low).mean().item()
            ent_high = -agent_high._safe_log_prob(d_high, a_high).mean().item()
        self.assertGreater(ent_low, ent_high)

    def test_save_and_load_agent_round_trip(self):
        agent = _make_agent(obs_dim=6, act_dim=3, z_dim=8, eval_z_norm=0.8)
        agent.eval()
        obs_np = np.random.randn(6).astype(np.float32)
        z_np = (np.ones(8, dtype=np.float32) / math.sqrt(8)) * math.sqrt(8)
        obs_t = torch.from_numpy(obs_np).unsqueeze(0)
        z_t = torch.from_numpy(z_np).unsqueeze(0)

        act_before, _ = agent.act(obs_np, z_np, step=0, sample=False)
        q_before = agent.predict_q(obs_t, z_t, torch.from_numpy(act_before).unsqueeze(0))

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = agent.save(Path(tmpdir))
            loaded = load_agent(save_path, torch.device("cpu"))
            loaded.eval()

            self.assertIsInstance(loaded, SoftFB)
            act_after, _ = loaded.act(obs_np, z_np, step=0, sample=False)
            q_after = loaded.predict_q(obs_t, z_t, torch.from_numpy(act_after).unsqueeze(0))

        np.testing.assert_allclose(act_before, act_after, atol=1e-6)
        self.assertTrue(torch.allclose(q_before, q_after, atol=1e-6))

    def test_main_exorl_constructs_fb_unchanged_and_soft_fb(self):
        with open("agents/fb/config.yaml", "rb") as f:
            fb_cfg = yaml.safe_load(f)

        mock_env = MagicMock()
        mock_env.observation_spec.return_value = {"observations": np.zeros(24)}
        mock_env.action_spec.return_value = MagicMock(
            shape=(6,), minimum=np.full(6, -1.0), maximum=np.full(6, 1.0)
        )
        mock_rc = MagicMock()
        mock_rc._env = mock_env

        for algo, expected_cls in [("fb", FB), ("soft_fb", SoftFB)]:
            argv = [
                "main_exorl",
                algo,
                "walker",
                "rnd",
                "--eval_tasks",
                "walker_walk",
                "--wandb_logging",
                "False",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch("rewards.RewardFunctionConstructor", return_value=mock_rc),
                patch("agents.fb.replay_buffer.FBReplayBuffer", return_value=MagicMock()),
            ):
                ns = runpy.run_module(
                    "zero_shot_rl.train.main_exorl", run_name="test_import"
                )
            self.assertIs(type(ns["agent"]), expected_cls)
            if algo == "fb":
                self.assertEqual(ns["config"]["name"], fb_cfg["name"])
                self.assertEqual(ns["config"]["gaussian_actor"], fb_cfg["gaussian_actor"])


if __name__ == "__main__":
    unittest.main()
