"""CPU-only unit tests for BLS offline task inference and its eval entry module."""

import csv
import math
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from zero_shot_rl.agents.fb.agent import FB
import zero_shot_rl.inference.rollout  # noqa: F401
from zero_shot_rl.eval import bls_z
from zero_shot_rl.latent import bls as bls_mod
from zero_shot_rl.latent.anfis import weighted_z
from zero_shot_rl.latent.bls import _partition_rewards, bls_infer_z

# The package exports the function `rollout`, which hides the submodule of the same name from
# attribute lookup (and so from string targets of `patch`); take the module itself.
rollout_module = sys.modules["zero_shot_rl.inference.rollout"]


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

    def test_ties_at_top_frac_cutoff_deterministic(self):
        # k = round(0.3 * 7) = 2 -> 2nd largest value is 3.0; all three 3.0s must be in G.
        rewards = torch.tensor([0.0, 1.0, 2.0, 3.0, 3.0, 3.0, 5.0])
        g_mask, n_mask = _partition_rewards(rewards, top_frac=0.3, g_mode="top_frac")
        self.assertEqual(g_mask.tolist(), [False, False, False, True, True, True, True])
        self.assertEqual(int(n_mask.sum().item()), 3)

        # Permuting rewards must select the exact same multiset of values.
        perm = torch.tensor([3, 0, 6, 4, 1, 5, 2])
        g_perm, _ = _partition_rewards(rewards[perm], top_frac=0.3, g_mode="top_frac")
        self.assertEqual(int(g_perm.sum().item()), 4)
        self.assertTrue(bool((rewards[perm][g_perm] >= 3.0).all()))

    def test_not_converged_flag_when_bisection_stops_before_cos_tol(self):
        torch.manual_seed(5)
        n, d = 200, 10
        features = torch.randn(n, d)
        rewards = (features[:, 0] + 0.1 * torch.randn(n)).clamp_min(0.0)
        z_anchor = math.sqrt(d) * F.normalize(torch.randn(d), dim=0)

        res = bls_infer_z(
            features,
            rewards,
            z_anchor,
            lam=None,
            target_cos=0.95,
            steps=80,
            bisect_iters=1,
            cos_tol=1e-6,
        )
        self.assertFalse(res.target_unreachable)
        self.assertTrue(res.not_converged)
        self.assertGreater(abs(res.cos - 0.95), 1e-6)

    def test_sigma_fixed_anchor_std_and_zero_trust_region_at_anchor(self):
        torch.manual_seed(6)
        n, d = 150, 8
        features = torch.randn(n, d)
        rewards = torch.randn(n)
        z_anchor = math.sqrt(d) * F.normalize(torch.randn(d), dim=0)
        u_anchor = z_anchor / torch.linalg.norm(z_anchor)
        expected_sigma = (features @ u_anchor).std(unbiased=False)

        captured = {}
        orig_opt = bls_mod._optimize_bls_unit

        def _spy_opt(**kwargs):
            captured["sigma"] = kwargs["sigma"].clone()
            captured["sigma_requires_grad"] = kwargs["sigma"].requires_grad
            captured["s_anchor"] = kwargs["s_anchor"].clone()
            return orig_opt(**kwargs)

        with patch.object(bls_mod, "_optimize_bls_unit", side_effect=_spy_opt):
            res_1x = bls_infer_z(features, rewards, z_anchor, lam=0.5, steps=50)

        self.assertFalse(captured["sigma_requires_grad"])
        self.assertTrue(torch.allclose(captured["sigma"], expected_sigma, atol=1e-6))
        s_at_anchor = (features @ u_anchor) / captured["sigma"]
        self.assertAlmostEqual(float(torch.mean((s_at_anchor - captured["s_anchor"]) ** 2).item()), 0.0, places=7)

        # Scaling features by 10x must yield the identical z because sigma scales by 10x.
        res_10x = bls_infer_z(10.0 * features, rewards, z_anchor, lam=0.5, steps=50)
        self.assertTrue(torch.allclose(res_1x.z, res_10x.z, atol=1e-4))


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
                    side_effect=lambda agent, zs, seeds, rfn, domain, dynamics=None: np.ones((zs.shape[0], len(seeds))),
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
                summary_path = out_dir / "task_summary.csv"
                npz_path = out_dir / "bls_latents.npz"
                self.assertTrue(csv_path.exists())
                self.assertTrue(summary_path.exists())
                self.assertTrue(npz_path.exists())

                with open(csv_path, newline="") as f:
                    rows = list(csv.DictReader(f))
                # 2 tasks * 2 methods (z_goal, bls) * 3 seeds = 12 rows
                self.assertEqual(len(rows), 12)
                self.assertEqual({r["method"] for r in rows}, {"z_goal", "bls"})
                self.assertEqual({r["episode_seed"] for r in rows}, {"5", "6", "7"})

                with open(summary_path, newline="") as f:
                    summary_rows = list(csv.DictReader(f))
                self.assertEqual(len(summary_rows), 2)
                self.assertEqual(
                    list(summary_rows[0].keys()),
                    [
                        "task",
                        "anchor",
                        "lam",
                        "cos",
                        "num_g",
                        "num_n",
                        "degenerate_rewards",
                        "target_unreachable",
                        "not_converged",
                    ],
                )

                with np.load(npz_path) as data:
                    for t in tasks:
                        self.assertEqual(data[f"{t}__z_anchor"].shape, (d_z,))
                        self.assertEqual(data[f"{t}__z_bls"].shape, (d_z,))
                        self.assertIn(f"{t}__lam", data)
                        self.assertIn(f"{t}__cos", data)
                        self.assertIn(f"{t}__not_converged", data)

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

    def test_main_zr_anchor_matches_weighted_z(self):
        torch.manual_seed(8)
        d_z = 8
        n = 60
        obs = torch.randn(n, 6)
        tasks = ["stand", "walk"]
        rewards = {
            "stand": torch.rand(n, 1),
            "walk": torch.rand(n, 1),
        }
        reward_fns = {t: (lambda p: 0.0) for t in tasks}
        fake_agent = _FakeFBAgent(d_z=d_z)
        b_repr = fake_agent.FB.backward_representation(obs).detach()

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "bls_zr_out"
            with (
                patch.object(bls_z, "load_agent", return_value=fake_agent),
                patch.object(bls_z, "collect_reference_set", return_value=(obs, None, rewards, reward_fns)),
                patch.object(
                    bls_z,
                    "evaluate_zs",
                    side_effect=lambda agent, zs, seeds, rfn, domain, dynamics=None: np.ones((zs.shape[0], len(seeds))),
                ),
            ):
                bls_z.main(
                    [
                        "--domain",
                        "walker",
                        "--tasks",
                        *tasks,
                        "--anchor",
                        "z_r",
                        "--lam",
                        "0.5",
                        "--steps",
                        "10",
                        "--eval_episodes",
                        "2",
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

            with np.load(out_dir / "bls_latents.npz") as data:
                for t in tasks:
                    expected_zr = weighted_z(rewards[t], b_repr).numpy()
                    self.assertTrue(np.allclose(data[f"{t}__z_anchor"], expected_zr, atol=1e-6))

    def test_trace_off_matches_trace_on_final_z_and_leaves_no_trace_files(self):
        torch.manual_seed(9)
        n, d = 120, 10
        features = torch.randn(n, d)
        rewards = (features[:, 0] + 0.2 * torch.randn(n)).clamp_min(0.0)
        z_anchor = math.sqrt(d) * F.normalize(torch.randn(d), dim=0)

        res_off = bls_infer_z(features, rewards, z_anchor, lam=0.4, steps=15, trace_every=0)
        self.assertIsNone(res_off.trace)
        self.assertIsNone(res_off.snapshots)
        self.assertIsNone(res_off.bisect_history)

        res_on = bls_infer_z(features, rewards, z_anchor, lam=0.4, steps=15, trace_every=6)
        self.assertTrue(torch.allclose(res_off.z, res_on.z, atol=1e-6))
        self.assertEqual(res_off.lam, res_on.lam)
        self.assertAlmostEqual(res_off.cos, res_on.cos, places=6)

        # Steps: 0, 6, 12, 15 (includes final step even when not divisible by trace_every)
        self.assertIsNotNone(res_on.trace)
        self.assertEqual([r["step"] for r in res_on.trace], [0, 6, 12, 15])
        self.assertEqual(len(res_on.snapshots), 4)
        self.assertTrue(torch.allclose(res_on.snapshots[-1], res_on.z, atol=1e-6))

        # Step 0 equals anchor (cos_anchor == 1, l_tr == 0)
        row0 = res_on.trace[0]
        self.assertAlmostEqual(row0["cos_anchor"], 1.0, places=6)
        self.assertAlmostEqual(row0["l_tr"], 0.0, places=7)
        self.assertTrue(torch.allclose(res_on.snapshots[0], z_anchor, atol=1e-5))
        self.assertNotIn("heldout_score_gap", row0)

    def test_trace_heldout_and_bisect_history(self):
        torch.manual_seed(10)
        n, d = 150, 8
        features = torch.randn(n, d)
        rewards = (features[:, 0] + 0.1 * torch.randn(n)).clamp_min(0.0)
        h_features = torch.randn(80, d)
        h_rewards = (h_features[:, 0] + 0.1 * torch.randn(80)).clamp_min(0.0)
        z_anchor = math.sqrt(d) * F.normalize(torch.randn(d), dim=0)

        res = bls_infer_z(
            features,
            rewards,
            z_anchor,
            lam=None,
            target_cos=0.95,
            steps=20,
            bisect_iters=5,
            trace_every=10,
            heldout_features=h_features,
            heldout_rewards=h_rewards,
        )
        self.assertIsNotNone(res.bisect_history)
        self.assertGreaterEqual(len(res.bisect_history), 2)
        self.assertEqual([r["step"] for r in res.trace], [0, 10, 20])
        for row in res.trace:
            self.assertIn("heldout_score_gap", row)
            self.assertIn("heldout_auc_gn", row)

    def test_eval_snapshots_requires_trace_every(self):
        with self.assertRaises(ValueError):
            bls_z.main(
                [
                    "--domain",
                    "walker",
                    "--eval_snapshots",
                    "--checkpoint",
                    "c.pt",
                    "--dataset_path",
                    "d.npz",
                    "--out_dir",
                    "out",
                ]
            )

    def test_cli_trace_heldout_rng_isolation_and_snapshot_eval(self):
        torch.manual_seed(11)
        d_z = 8
        n = 60
        obs_by_seed = {
            42: torch.randn(n, 6),
            99: torch.randn(n, 6),
        }
        tasks = ["stand", "walk"]
        rew_by_seed = {
            s: {
                "stand": (obs_by_seed[s][:, 0] > 0.0).to(torch.float32).unsqueeze(1),
                "walk": (obs_by_seed[s][:, 1] > 0.0).to(torch.float32).unsqueeze(1),
            }
            for s in obs_by_seed
        }
        reward_fns = {t: (lambda p: 0.0) for t in tasks}
        fake_agent = _FakeFBAgent(d_z=d_z)

        def _fake_collect(
            dataset_path, domain, sensor_names, tasks, dataset_transitions, z_inference_steps, seed, discount, device
        ):
            # Mutate global RNG just like real collect_reference_set does via set_seed_everywhere.
            torch.manual_seed(seed)
            np.random.seed(seed)
            return obs_by_seed[seed], None, rew_by_seed[seed], reward_fns

        def _run_cli(out_dir: Path, extra_args: list[str]) -> list[float]:
            seen_rng_draws: list[float] = []

            def _fake_eval(agent, zs, seeds, rfn, domain, dynamics=None):
                seen_rng_draws.append(float(torch.rand(1).item()))
                seen_rng_draws.append(float(np.random.rand()))
                return np.ones((zs.shape[0], len(seeds)))

            with (
                patch.object(bls_z, "load_agent", return_value=fake_agent),
                patch.object(bls_z, "collect_reference_set", side_effect=_fake_collect),
                patch.object(bls_z, "evaluate_zs", side_effect=_fake_eval),
            ):
                bls_z.main(
                    [
                        "--domain",
                        "walker",
                        "--tasks",
                        *tasks,
                        "--lam",
                        "0.5",
                        "--steps",
                        "10",
                        "--eval_episodes",
                        "2",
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
                        *extra_args,
                    ]
                )
            return seen_rng_draws

        with tempfile.TemporaryDirectory() as tmpdir:
            base_dir = Path(tmpdir) / "base"
            traced_dir = Path(tmpdir) / "traced"
            snap_dir = Path(tmpdir) / "snap"

            rng_base = _run_cli(base_dir, [])
            for name in ("bls_trace.csv", "bls_bisect.csv", "bls_snapshots.npz", "snapshot_eval.csv"):
                self.assertFalse((base_dir / name).exists())

            rng_traced = _run_cli(traced_dir, ["--trace_every", "5", "--heldout_ref_seed", "99"])
            # Held-out collection + tracing must not alter evaluation RNG or primary outputs.
            self.assertEqual(rng_base, rng_traced)
            self.assertEqual((base_dir / "eval_episodes.csv").read_text(), (traced_dir / "eval_episodes.csv").read_text())
            self.assertEqual((base_dir / "task_summary.csv").read_text(), (traced_dir / "task_summary.csv").read_text())
            self.assertTrue((traced_dir / "bls_trace.csv").exists())
            self.assertTrue((traced_dir / "bls_bisect.csv").exists())
            self.assertTrue((traced_dir / "bls_snapshots.npz").exists())
            self.assertFalse((traced_dir / "snapshot_eval.csv").exists())

            with open(traced_dir / "bls_trace.csv", newline="") as f:
                tr_rows = list(csv.DictReader(f))
            self.assertEqual(len(tr_rows), 6)  # 2 tasks * 3 steps (0, 5, 10)
            self.assertIn("heldout_score_gap", tr_rows[0])
            self.assertIn("heldout_auc_gn", tr_rows[0])

            with np.load(traced_dir / "bls_snapshots.npz") as snap_npz:
                for t in tasks:
                    self.assertEqual(snap_npz[f"{t}__steps"].tolist(), [0, 5, 10])
                    self.assertEqual(snap_npz[f"{t}__z_snapshots"].shape, (3, d_z))

            _run_cli(snap_dir, ["--trace_every", "5", "--eval_snapshots"])
            self.assertTrue((snap_dir / "snapshot_eval.csv").exists())
            with open(snap_dir / "snapshot_eval.csv", newline="") as f:
                se_rows = list(csv.DictReader(f))
            # 2 tasks * 3 steps * 2 eval episodes = 12 rows
            self.assertEqual(len(se_rows), 12)
            self.assertEqual(
                list(se_rows[0].keys()),
                ["task", "step", "episode_seed", "return"],
            )


class _OneStepEnv:
    """Stand-in env whose episode ends after one step."""

    class _Step:
        def __init__(self, last):
            self.observation = {"observations": np.zeros(6, dtype=np.float32)}
            self._last = last

        def last(self):
            return self._last

    physics = None

    def reset(self):
        return self._Step(False)

    def step(self, action):
        return self._Step(True)

    def close(self):
        pass


class TestBLSDynamicsFlag(unittest.TestCase):
    def _run(self, out_dir, extra_args):
        torch.manual_seed(10)
        obs = torch.randn(60, 6)
        tasks = ["stand", "walk"]
        rewards = {t: torch.rand(60, 1) for t in tasks}
        reward_fns = {t: (lambda p: 1.0) for t in tasks}
        built = []

        def _fake_make_env(domain, seed, dynamics=None):
            built.append((domain, seed, dynamics))
            return _OneStepEnv()

        with (
            patch.object(bls_z, "load_agent", return_value=_FakeFBAgent(d_z=8)),
            patch.object(bls_z, "collect_reference_set", return_value=(obs, None, rewards, reward_fns)),
            patch.object(rollout_module, "make_domain_env", side_effect=_fake_make_env),
            patch.object(
                rollout_module,
                "policy",
                side_effect=lambda agent, s, z: torch.zeros(s.shape[0], 6),
            ),
        ):
            bls_z.main(
                [
                    "--domain", "walker", "--tasks", *tasks, "--lam", "0.5", "--steps", "10",
                    "--eval_episodes", "2", "--checkpoint", "fake.pt", "--dataset_path", "fake.npz",
                    "--out_dir", str(out_dir), "--device", "cpu", *extra_args,
                ]
            )
        return built

    def test_dynamics_rejected_for_unsupported_domain_before_loading(self):
        with (
            patch.object(bls_z, "SHIFTED_DOMAINS", ("walker",)),
            patch.object(bls_z, "load_agent") as load_agent,
            patch.object(bls_z, "load_dynamics") as load_dynamics,
            self.assertRaises(ValueError),
        ):
            bls_z.main(
                [
                    "--domain", "quadruped", "--dynamics", "shift.yaml", "--checkpoint", "c.pt",
                    "--dataset_path", "d.npz", "--out_dir", "out",
                ]
            )
        load_agent.assert_not_called()
        load_dynamics.assert_not_called()

    def test_dynamics_reaches_every_eval_env(self):
        from zero_shot_rl.envs.dynamics import load_dynamics

        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_path = Path(tmpdir) / "shift.yaml"
            yaml_path.write_text("base:\n  geom_friction: {all: 0.1}\n")
            built = self._run(
                Path(tmpdir) / "shifted", ["--dynamics", str(yaml_path), "--trace_every", "5", "--eval_snapshots"]
            )
            # anchor + BLS per task, then 3 snapshots (steps 0, 5, 10) per task, 2 env seeds each
            self.assertEqual(len(built), 2 * (2 + 3) * 2)
            for domain, _, dynamics in built:
                self.assertEqual(domain, "walker")
                self.assertEqual(dynamics, load_dynamics(yaml_path))
            with np.load(Path(tmpdir) / "shifted" / "bls_latents.npz") as data:
                self.assertEqual(str(data["dynamics"]), str(yaml_path))

            built = self._run(Path(tmpdir) / "stock", [])
            self.assertTrue(built)
            self.assertTrue(all(dynamics is None for _, _, dynamics in built))
            with np.load(Path(tmpdir) / "stock" / "bls_latents.npz") as data:
                self.assertNotIn("dynamics", data)


if __name__ == "__main__":
    unittest.main()
