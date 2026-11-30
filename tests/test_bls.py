"""CPU-only unit tests for BLS offline task inference and its eval entry module."""

import csv
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from agents.fb.agent import FB
from zero_shot_rl.eval import bls_z
from zero_shot_rl.latent.bls import _partition_rewards, bls_infer_z


def _rank_auc(scores: torch.Tensor, g_mask: torch.Tensor) -> float:
    """Exact Mann-Whitney / ROC-AUC of scores for G > N."""
    pos = scores[g_mask].unsqueeze(1)
    neg = scores[~g_mask].unsqueeze(0)
    wins = (pos > neg).to(torch.float32) + 0.5 * (pos == neg).to(torch.float32)
    return float(wins.mean().item())


class TestBLS(unittest.TestCase):
    def test_output_norm_and_large_lambda_stays_at_anchor(self):
        torch.manual_seed(0)
        n, d = 200, 16
        features = torch.randn(n, d)
        rewards = torch.randn(n)
        z_anchor = math.sqrt(d) * F.normalize(torch.randn(d), dim=0)

        res = bls_infer_z(features, rewards, z_anchor, lam=1e5, steps=200)
        self.assertFalse(res.degenerate_rewards)
        self.assertFalse(res.target_unreachable)
        self.assertAlmostEqual(float(torch.linalg.norm(res.z).item()), math.sqrt(d), places=4)
        self.assertGreater(res.cos, 0.999)

    def test_synthetic_misranked_anchor_improves_auc(self):
        torch.manual_seed(1)
        n, d = 400, 12
        # True reward direction is e_0; anchor is corrupted toward -e_0 + e_1.
        features = torch.randn(n, d)
        true_scores = features[:, 0]
        rewards = torch.sigmoid(4.0 * true_scores)

        u_anchor = F.normalize(torch.tensor([-0.3, 0.95] + [0.0] * (d - 2)), dim=0)
        z_anchor = math.sqrt(d) * u_anchor

        g_mask, _ = _partition_rewards(rewards, top_frac=0.1, g_mode="top_frac")
        auc_before = _rank_auc(features @ u_anchor, g_mask)

        res = bls_infer_z(features, rewards, z_anchor, top_frac=0.1, lam=0.05, lr=0.05, steps=300)
        auc_after = _rank_auc(features @ res.z, g_mask)

        self.assertAlmostEqual(float(torch.linalg.norm(res.z).item()), math.sqrt(d), places=4)
        self.assertGreater(auc_after, auc_before + 0.1)

    def test_lambda_bisection_reaches_target_cos(self):
        torch.manual_seed(2)
        n, d = 300, 10
        features = torch.randn(n, d)
        rewards = (features[:, 0] + 0.2 * torch.randn(n)).clamp_min(0.0)
        z_anchor = math.sqrt(d) * F.normalize(torch.randn(d), dim=0)

        target = 0.95
        res = bls_infer_z(
            features,
            rewards,
            z_anchor,
            lam=None,
            target_cos=target,
            steps=150,
            bisect_iters=18,
            cos_tol=5e-3,
        )
        self.assertFalse(res.target_unreachable)
        self.assertAlmostEqual(res.cos, target, delta=0.015)

    def test_lambda_bisection_unreachable_target_flags(self):
        torch.manual_seed(3)
        n, d = 100, 8
        features = torch.randn(n, d)
        rewards = features[:, 0]
        z_anchor = math.sqrt(d) * F.normalize(features[rewards.argmax()], dim=0)

        # Even at lam_min=1e2, cos will already be > 0.5; target_cos=0.1 is unreachable.
        res = bls_infer_z(
            features,
            rewards,
            z_anchor,
            lam=None,
            target_cos=0.1,
            lam_min=1e2,
            lam_max=1e5,
            steps=50,
        )
        self.assertTrue(res.target_unreachable)
        self.assertAlmostEqual(res.lam, 1e2, places=6)

    def test_g_mode_top_frac_and_max(self):
        rewards = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0])
        g_top, n_top = _partition_rewards(rewards, top_frac=0.2, g_mode="top_frac")
        self.assertEqual(int(g_top.sum().item()), 2)
        self.assertEqual(int(n_top.sum().item()), 8)
        self.assertTrue(bool(g_top[-1] and g_top[-2]))

        rewards_tied = torch.tensor([0.0, 0.0, 1.0, 2.0, 2.0])
        g_max, n_max = _partition_rewards(rewards_tied, top_frac=0.2, g_mode="max")
        self.assertEqual(g_max.tolist(), [False, False, False, True, True])
        self.assertEqual(n_max.tolist(), [True, True, True, False, False])

    def test_sparse_all_equal_and_few_positives(self):
        torch.manual_seed(4)
        n, d = 100, 8
        features = torch.randn(n, d)
        z_anchor = math.sqrt(d) * F.normalize(torch.randn(d), dim=0)

        # All-equal rewards -> return anchor unchanged, degenerate_rewards=True, no NaN.
        equal_r = torch.zeros(n)
        res_eq = bls_infer_z(features, equal_r, z_anchor, g_mode="max", lam=0.3, steps=50)
        self.assertTrue(res_eq.degenerate_rewards)
        self.assertEqual(res_eq.num_g, 0)
        self.assertTrue(torch.allclose(res_eq.z, z_anchor))
        self.assertFalse(torch.isnan(res_eq.z).any())

        # Few positives (3 out of 100) with top_frac=0.2 (which would ask for 20):
        # G must only hold the 3 positive samples, never zeros.
        sparse_r = torch.zeros(n)
        sparse_r[:3] = 1.0
        g_mask, n_mask = _partition_rewards(sparse_r, top_frac=0.2, g_mode="top_frac")
        self.assertEqual(int(g_mask.sum().item()), 3)
        self.assertEqual(int(n_mask.sum().item()), 97)
        self.assertTrue(bool((sparse_r[g_mask] > 0).all()))

        res_sp = bls_infer_z(features, sparse_r, z_anchor, g_mode="top_frac", top_frac=0.2, lam=0.3, steps=100)
        self.assertFalse(res_sp.degenerate_rewards)
        self.assertEqual(res_sp.num_g, 3)
        self.assertFalse(torch.isnan(res_sp.z).any())


class _FakeFBNet:
    def __init__(self, d_z: int):
        self.d_z = d_z

    def backward_representation(self, obs: torch.Tensor) -> torch.Tensor:
        # Deterministic linear projection of first obs dims into d_z.
        n = obs.shape[0]
        out = torch.zeros(n, self.d_z, device=obs.device, dtype=obs.dtype)
        k = min(obs.shape[1], self.d_z)
        out[:, :k] = obs[:, :k]
        out[:, -1] = 1.0
        return out


class _FakeFBAgent(FB):
    """Minimal FB subclass bypassing __init__ for unit testing bls_z CLI."""

    def __init__(self, d_z: int = 8):  # pylint: disable=super-init-not-called
        self.FB = _FakeFBNet(d_z)
        self._z_dimension = d_z

    def eval(self):
        return self


class TestBLSEvalCLI(unittest.TestCase):
    def test_parser_defaults(self):
        args = bls_z.build_parser().parse_args(
            ["--domain", "quadruped", "--checkpoint", "c.pt", "--dataset_path", "d.npz", "--out_dir", "out"]
        )
        self.assertEqual(args.anchor, "z_r")
        self.assertEqual(args.top_frac, 0.05)
        self.assertEqual(args.g_mode, "top_frac")
        self.assertIsNone(args.lam)
        self.assertEqual(args.target_cos, 0.95)
        self.assertEqual(args.lr, 0.03)
        self.assertEqual(args.steps, 500)
        self.assertEqual(args.eval_episodes, 20)
        self.assertEqual(args.eval_seed_start, 5)

    def test_z_goal_rejected_for_non_maze(self):
        with self.assertRaises(ValueError):
            bls_z.main(
                [
                    "--domain",
                    "walker",
                    "--anchor",
                    "z_goal",
                    "--checkpoint",
                    "c.pt",
                    "--dataset_path",
                    "d.npz",
                    "--out_dir",
                    "out",
                ]
            )

    def test_main_writes_csv_and_npz_without_env(self):
        torch.manual_seed(7)
        d_z = 8
        n = 60
        obs = torch.randn(n, 6)
        tasks = ["reach_top_left", "reach_bottom_right"]
        rewards = {
            "reach_top_left": (obs[:, 0] > 0.5).to(torch.float32).unsqueeze(1),
            "reach_bottom_right": (obs[:, 1] < -0.5).to(torch.float32).unsqueeze(1),
        }
        reward_fns = {t: (lambda p: 0.0) for t in tasks}

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "bls_out"
            with (
                patch.object(bls_z, "load_agent", return_value=_FakeFBAgent(d_z=d_z)),
                patch.object(
                    bls_z,
                    "collect_reference_set",
                    return_value=(obs, None, rewards, reward_fns),
                ),
                patch.object(
                    bls_z,
                    "evaluate_zs",
                    side_effect=lambda agent, zs, seeds, rfn, domain: np.ones((zs.shape[0], len(seeds))),
                ),
            ):
                bls_z.main(
                    [
                        "--domain",
                        "point_mass_maze",
                        "--tasks",
                        *tasks,
                        "--anchor",
                        "z_goal",
                        "--g_mode",
                        "max",
                        "--lam",
                        "0.3",
                        "--steps",
                        "20",
                        "--eval_episodes",
                        "3",
                        "--eval_seed_start",
                        "5",
                        "--checkpoint",
                        "fake.pt",
                        "--dataset_path",
                        "fake.npz",
                        "--out_dir",
                        str(out_dir),
                        "--device",
                        "cpu",
                    ]
                )

                csv_path = out_dir / "eval_episodes.csv"
                npz_path = out_dir / "bls_latents.npz"
                self.assertTrue(csv_path.exists())
                self.assertTrue(npz_path.exists())

                with open(csv_path, newline="") as f:
                    rows = list(csv.DictReader(f))
                # 2 tasks * 2 methods (z_goal, bls) * 3 seeds = 12 rows
                self.assertEqual(len(rows), 12)
                self.assertEqual({r["method"] for r in rows}, {"z_goal", "bls"})
                self.assertEqual({r["episode_seed"] for r in rows}, {"5", "6", "7"})

                with np.load(npz_path) as data:
                    for t in tasks:
                        self.assertEqual(data[f"{t}__z_anchor"].shape, (d_z,))
                        self.assertEqual(data[f"{t}__z_bls"].shape, (d_z,))
                        self.assertIn(f"{t}__lam", data)
                        self.assertIn(f"{t}__cos", data)

                # Refuses to overwrite existing outputs
                with self.assertRaises(FileExistsError):
                    bls_z.main(
                        [
                            "--domain",
                            "point_mass_maze",
                            "--tasks",
                            *tasks,
                            "--checkpoint",
                            "fake.pt",
                            "--dataset_path",
                            "fake.npz",
                            "--out_dir",
                            str(out_dir),
                            "--device",
                            "cpu",
                        ]
                    )


if __name__ == "__main__":
    unittest.main()
