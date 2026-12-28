"""Component tests for the constrained Gaussian membership, per-coordinate CMA-ES scale and MF audit."""

import itertools
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from zero_shot_rl.adapt.cmaes import CmaEsOptimizer, CmaEsUpdater
from zero_shot_rl.adapt.latents import ANFISLatent, DirectZLatent, WhitenedANFISLatent
from zero_shot_rl.latent.anfis import ANFIS, ConstrainedGaussianMembership, load_anfis
from zero_shot_rl.latent.anfis_setup import warmstart_anfis
from zero_shot_rl.latent.mf_audit import audit_anfis_mf

MODES = tuple(itertools.product(("cumulative", "bounded"), ("bounded", "spacing_coupled")))
NUM_TERMS = (1, 2, 3, 4)


def _cases():
    for (center_mode, sigma_mode), num_terms in itertools.product(MODES, NUM_TERMS):
        yield {"center_mode": center_mode, "sigma_mode": sigma_mode, "num_terms": num_terms}


def _constrained_anfis(term_counts, **membership):
    spec = {"type": "constrained_gaussian", **membership}
    sensors = [{"name": f"s{i}", "num_terms": m, "membership": spec} for i, m in enumerate(term_counts)]
    return ANFIS(sensors=sensors, out_dim=1)


class ConstrainedGaussianTest(unittest.TestCase):
    def assert_constraints(self, mem):
        centers, sigma = mem.centers.detach(), mem.sigma.detach()
        self.assertEqual(centers.shape, (mem.num_terms,))
        self.assertEqual(sigma.shape, (mem.num_terms,))
        self.assertTrue(torch.isfinite(centers).all() and torch.isfinite(sigma).all())
        if mem.num_terms > 1:
            # float32 centers of magnitude ~100 carry ~1e-5 rounding
            self.assertGreaterEqual(float(torch.diff(centers).min()), mem.delta_min - 5e-5)
        self.assertGreaterEqual(float(sigma.min()), mem.min_sigma - 1e-6)
        self.assertLessEqual(float(sigma.max()), mem.max_sigma + 1e-6)
        if mem.center_mode == "bounded":
            self.assertGreaterEqual(float(centers[0]), float(mem.bounds_low) - 1e-5)
            self.assertLessEqual(float(centers[-1]), float(mem.bounds_high) + 1e-5)
        if mem.sigma_mode == "spacing_coupled" and mem.num_terms > 1:
            gaps = torch.diff(centers)
            spacing = torch.cat([gaps[:1], 0.5 * (gaps[1:] + gaps[:-1]), gaps[-1:]])
            free = (sigma > mem.min_sigma) & (sigma < mem.max_sigma)
            ratio = (sigma / spacing)[free]
            self.assertTrue(((ratio >= mem.alpha_min - 1e-4) & (ratio <= mem.alpha_max + 1e-4)).all(), ratio)

    def test_constraints_hold_under_extreme_parameters(self):
        gen = torch.Generator().manual_seed(0)
        for case in _cases():
            with self.subTest(**case):
                mem = ConstrainedGaussianMembership(**case)
                self.assert_constraints(mem)
                for trial in range(40):
                    with torch.no_grad():
                        for p in mem.parameters():
                            if trial == 0:
                                p.fill_(50.0)
                            elif trial == 1:
                                p.fill_(-50.0)
                            else:
                                p.copy_(100.0 * torch.rand(p.shape, generator=gen) - 50.0)
                    self.assert_constraints(mem)

    def test_init_from_1d_is_finite_and_constrained(self):
        torch.manual_seed(1)
        data = {
            "normal": torch.randn(512),
            "skewed": torch.randn(512).exp(),
            "near_constant": 2.0 + 1e-7 * torch.randn(512),
            "constant": torch.zeros(64),
            "wide": 500.0 * torch.randn(512),
            "single": torch.tensor([3.0]),
        }
        for case in _cases():
            for name, x in data.items():
                with self.subTest(data=name, **case):
                    mem = ConstrainedGaussianMembership(**case)
                    mem.init_from_1d(x)
                    self.assert_constraints(mem)
                    self.assertTrue(all(torch.isfinite(p).all() for p in mem.parameters()))
                    self.assertTrue(torch.isfinite(mem.membership(x)).all())

    def test_init_from_1d_spreads_close_quantiles_around_their_mean(self):
        x = 2.0 + 1e-7 * torch.arange(100.0)
        mem = ConstrainedGaussianMembership(num_terms=3, delta_min=1.5)
        mem.init_from_1d(x)
        torch.testing.assert_close(mem.centers.detach(), torch.tensor([0.49, 2.0, 3.51]), atol=1e-4, rtol=0)

    def test_set_params_round_trip(self):
        for case in _cases():
            with self.subTest(**case):
                m = case["num_terms"]
                mem = ConstrainedGaussianMembership(**case)
                centers = torch.tensor([-2.0, -0.7, 0.4, 2.1])[:m]
                sigma = torch.tensor([0.5, 0.6, 0.55, 0.7])[:m]
                if mem.sigma_mode == "spacing_coupled" and m > 1:
                    gaps = torch.diff(centers)
                    sigma = 0.5 * torch.cat([gaps[:1], 0.5 * (gaps[1:] + gaps[:-1]), gaps[-1:]])
                mem.set_params(centers, sigma)
                torch.testing.assert_close(mem.centers.detach(), centers, atol=1e-4, rtol=0)
                torch.testing.assert_close(mem.sigma.detach(), sigma, atol=1e-4, rtol=0)

    def test_set_params_clamps_unreachable_targets(self):
        for case in _cases():
            with self.subTest(**case):
                m = case["num_terms"]
                mem = ConstrainedGaussianMembership(**case)
                mem.set_params(torch.linspace(100.0, -100.0, m), torch.linspace(0.0, 1e6, m))
                self.assertTrue(all(torch.isfinite(p).all() for p in mem.parameters()))
                self.assert_constraints(mem)

    def test_gradients_reach_centers_and_sigma_through_warmstart(self):
        torch.manual_seed(2)
        x, rewards, backward = torch.randn(128, 2), torch.rand(128, 1), torch.randn(128, 8)
        for center_mode, sigma_mode in MODES:
            with self.subTest(center_mode=center_mode, sigma_mode=sigma_mode):
                model = _constrained_anfis((3, 2), center_mode=center_mode, sigma_mode=sigma_mode)
                model.init_from_data(x)
                model(x).pow(2).sum().backward()
                for name, p in model.memberships.named_parameters():
                    self.assertIsNotNone(p.grad, name)
                    self.assertTrue(torch.isfinite(p.grad).all(), name)
                    self.assertGreater(float(p.grad.abs().sum()), 0.0, name)
                before = model.memberships[0].centers.detach().clone()
                stats = warmstart_anfis(model, x, rewards, backward, backward.mean(0), steps=20, lr=1e-2)
                self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in stats.values()))
                self.assertFalse(torch.equal(before, model.memberships[0].centers.detach()))
                for mem in model.memberships:
                    self.assert_constraints(mem)

    def test_save_and_load_roundtrip_keeps_data_bounds(self):
        torch.manual_seed(3)
        x = 6.0 * torch.randn(64, 2)
        for center_mode, sigma_mode in MODES:
            with self.subTest(center_mode=center_mode, sigma_mode=sigma_mode):
                model = _constrained_anfis((3, 1), center_mode=center_mode, sigma_mode=sigma_mode)
                model.init_from_data(x)
                with torch.no_grad():
                    expected = model(x)
                with tempfile.TemporaryDirectory() as tmp:
                    model.save(Path(tmp) / "anfis.pt")
                    loaded, _ = load_anfis(Path(tmp) / "anfis.pt")
                with torch.no_grad():
                    torch.testing.assert_close(loaded(x), expected, atol=1e-6, rtol=0)
                if center_mode == "bounded":
                    for old, new in zip(model.memberships, loaded.memberships):
                        self.assertNotEqual(float(new.bounds_high), 3.5)
                        torch.testing.assert_close(new.bounds_low, old.bounds_low, atol=0, rtol=0)
                        torch.testing.assert_close(new.bounds_high, old.bounds_high, atol=0, rtol=0)

    def test_invalid_arguments_raise(self):
        bad = (
            {"num_terms": 0},
            {"num_terms": 2, "center_mode": "free"},
            {"num_terms": 2, "sigma_mode": "free"},
            {"num_terms": 2, "delta_min": 0.0},
            {"num_terms": 2, "min_sigma": 0.0},
            {"num_terms": 2, "min_sigma": 1.0, "max_sigma": 1.0},
            {"num_terms": 2, "alpha_min": 0.0},
            {"num_terms": 2, "alpha_min": 0.5, "alpha_max": 0.5},
            {"num_terms": 4, "center_mode": "bounded", "center_low": 0.0, "center_high": 0.75},
            {"num_terms": 2, "init_alpha": 0.35},
            {"num_terms": 2, "init_alpha": 0.85},
            {"num_terms": 1, "init_sigma": 4.0},
            {"num_terms": 2, "sigma_mode": "bounded", "init_sigma": 0.15},
        )
        for kwargs in bad:
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                ConstrainedGaussianMembership(**kwargs)


    def test_set_params_keeps_reachable_centers_when_another_is_out_of_bounds(self):
        mem = ConstrainedGaussianMembership(num_terms=3, center_mode="bounded")
        for targets, expected in (([0.0, 1.0, 5.0], [0.0, 1.0, 3.5]), ([-5.0, 0.0, 1.0], [-3.5, 0.0, 1.0])):
            with self.subTest(targets=targets):
                mem.set_params(torch.tensor(targets), torch.full((3,), 0.6))
                torch.testing.assert_close(mem.centers.detach(), torch.tensor(expected), atol=1e-2, rtol=0)

    def test_default_bounded_centers_are_spread_inside_shifted_bounds(self):
        for num_terms, expected in ((1, [15.0]), (3, [12.375, 15.0, 17.625])):
            with self.subTest(num_terms=num_terms):
                mem = ConstrainedGaussianMembership(
                    num_terms, center_mode="bounded", center_low=10.0, center_high=20.0
                )
                torch.testing.assert_close(mem.centers.detach(), torch.tensor(expected), atol=1e-4, rtol=0)

    def test_sigma_still_learns_when_one_end_of_its_spacing_interval_is_clipped(self):
        mem = ConstrainedGaussianMembership(num_terms=2)
        # spacing 0.3: alpha_min * spacing is below min_sigma, alpha_max * spacing is not
        mem.set_params(torch.tensor([0.0, 0.3]), torch.full((2,), 0.16))
        with torch.no_grad():
            mem.raw_sigma_logit.fill_(-2.0)
        sigma = mem.sigma
        self.assertTrue(((sigma > mem.min_sigma) & (sigma < 0.85 * 0.3)).all(), sigma)
        sigma.sum().backward()
        self.assertTrue((mem.raw_sigma_logit.grad > 0).all())

    def test_init_from_1d_keeps_init_alpha_for_wide_data(self):
        torch.manual_seed(5)
        mem = ConstrainedGaussianMembership(num_terms=3)
        mem.init_from_1d(500.0 * torch.randn(512))
        with torch.no_grad():
            mem.raw_deltas.fill_(math.log(math.expm1(1.0 - mem.delta_min)))
        torch.testing.assert_close(mem.sigma.detach(), torch.full((3,), 0.6), atol=1e-5, rtol=0)

    def test_init_from_1d_scales_bounded_sigma_to_the_widened_spacing(self):
        torch.manual_seed(6)
        mem = ConstrainedGaussianMembership(num_terms=3, sigma_mode="bounded", delta_min=1.0)
        mem.init_from_1d(1e-3 * torch.randn(512))
        torch.testing.assert_close(mem.sigma.detach(), torch.full((3,), 0.6 * 1.01), atol=1e-4, rtol=0)

    def test_checkpoint_does_not_depend_on_constructor_defaults(self):
        torch.manual_seed(8)
        x = torch.randn(64, 2)
        model = _constrained_anfis((3, 1))
        model.init_from_data(x)
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            model.save(Path(tmp) / "anfis.pt")
            changed = ("bounded", 0.5, -1.0, 1.0, False, 0.1, "bounded", 0.3, 2.0, 0.4, 0.7, 0.5, 0.5)
            with mock.patch.object(ConstrainedGaussianMembership.__init__, "__defaults__", changed):
                loaded, _ = load_anfis(Path(tmp) / "anfis.pt")
            torch.testing.assert_close(loaded(x), model(x), atol=0, rtol=0)


class CmaEsInitScaleTest(unittest.TestCase):
    def test_init_D_scales_each_coordinate_of_the_first_sample(self):
        scale = torch.tensor([0.1, 1.0, 3.0, 0.5])
        for diagonal in (True, False):
            with self.subTest(diagonal=diagonal):
                plain = CmaEsOptimizer(torch.zeros(4), init_sigma=0.3, pop_size=64, seed=5, diagonal=diagonal)
                scaled = CmaEsOptimizer(
                    torch.zeros(4), init_sigma=0.3, pop_size=64, seed=5, diagonal=diagonal, init_D=scale
                )
                torch.testing.assert_close(scaled.ask(), plain.ask() * scale, atol=1e-6, rtol=0)

    def test_full_covariance_keeps_init_D_after_an_update(self):
        scale = torch.tensor([0.01, 1.0, 1.0, 1.0])
        opt = CmaEsOptimizer(torch.zeros(4), pop_size=8, seed=5, init_D=scale)
        opt.tell(opt.ask(), torch.arange(8.0))
        self.assertLess(float(opt.C[0, 0] / opt.C[1, 1]), 0.01)

    def test_default_and_unit_init_D_are_bit_for_bit_identical(self):
        for diagonal in (True, False):
            with self.subTest(diagonal=diagonal):
                runs = []
                for kwargs in ({}, {"init_D": None}, {"init_D": torch.ones(6)}):
                    opt = CmaEsOptimizer(torch.zeros(6), seed=3, diagonal=diagonal, **kwargs)
                    for _ in range(5):
                        xs = opt.ask()
                        opt.tell(xs, -(xs - 1.0).pow(2).sum(-1))
                    runs.append((opt.ask(), opt.mean, opt.D, opt.sigma))
                for other in runs[1:]:
                    for a, b in zip(runs[0][:3], other[:3]):
                        torch.testing.assert_close(a, b, atol=0, rtol=0)
                    self.assertEqual(runs[0][3], other[3])

    def test_invalid_init_D_raises(self):
        for bad in (torch.ones(3), torch.ones(4, 1), torch.tensor([1.0, 0.0, 1.0, 1.0]), torch.full((4,), float("nan"))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                CmaEsOptimizer(torch.zeros(4), init_D=bad)

    def test_anfis_latent_scales_membership_coordinates_only(self):
        torch.manual_seed(4)
        model = _constrained_anfis((3, 2))
        latent = ANFISLatent(model, torch.randn(16, 2), torch.randn(16, 4))
        scales = latent.param_init_scales("all", 0.2)
        flat = latent.get_flat_params("all")
        self.assertEqual(scales.shape, flat.shape)
        latent.set_flat_params(torch.where(scales == 0.2, flat + 1.0, flat))
        for name, p in model.named_parameters():
            moved = not torch.equal(p.detach().reshape(-1), flat[:p.numel()])
            flat = flat[p.numel():]
            self.assertEqual(moved, name.startswith("memberships."), name)
        with self.assertRaises(ValueError):
            latent.param_init_scales("all", 0.0)
        without_memberships = (
            (latent, "consequent"),
            (DirectZLatent(z_dim=4), "all"),
            (WhitenedANFISLatent(latent, ridge_lambda=1e-2), "consequent"),
        )
        for param, scope in without_memberships:
            with self.subTest(param=type(param).__name__, scope=scope):
                self.assertIsNone(param.param_init_scales(scope, None))
                with self.assertRaises(ValueError):
                    param.param_init_scales(scope, 0.2)

    def test_updater_applies_mf_init_scale_to_its_first_candidates(self):
        def first_candidates(cmaes_cfg):
            torch.manual_seed(9)
            latent = ANFISLatent(_constrained_anfis((3, 2)), torch.randn(16, 2), torch.randn(16, 4))
            start = latent.get_flat_params("all")
            seen = []
            to_zs = latent.eval_candidates_to_zs

            def record(candidates, scope="all"):
                seen.append(candidates.clone())
                return to_zs(candidates, scope=scope)

            latent.eval_candidates_to_zs = record
            with mock.patch("zero_shot_rl.adapt.cmaes.CandidateEvaluator") as evaluator:
                evaluator.return_value.evaluate.return_value = (np.arange(6.0), 1)
                CmaEsUpdater({"pop_size": 6, "diagonal": True, **cmaes_cfg}).run(
                    task="stand", domain="walker", agent=None, latent_param=latent, z_r=torch.ones(4),
                    w_r=torch.ones(4), reward_fn=None, dynamics=None, seed=0, eval_callback=lambda steps: None,
                    budget_cfg={"max_env_steps": 1}, device=torch.device("cpu"),
                )
            is_mf = torch.cat([
                torch.full((p.numel(),), name.startswith("memberships.")) for name, p in latent.model.named_parameters()
            ])
            return seen[0] - start, is_mf

        plain, is_mf = first_candidates({})
        unset, _ = first_candidates({"mf_init_scale": None})
        scaled, _ = first_candidates({"mf_init_scale": 0.2})
        torch.testing.assert_close(unset, plain, atol=0, rtol=0)
        torch.testing.assert_close(scaled[:, is_mf], 0.2 * plain[:, is_mf], atol=1e-6, rtol=0)
        torch.testing.assert_close(scaled[:, ~is_mf], plain[:, ~is_mf], atol=0, rtol=0)


class MfAuditTest(unittest.TestCase):
    def _model(self, centers, sigma, **kwargs):
        model = ANFIS(sensors=[{"name": "h", "num_terms": len(centers), "membership": "gaussian"}], **kwargs)
        model.memberships[0].set_params(torch.tensor(centers), torch.tensor(sigma))
        return model

    def test_healthy_model(self):
        report = audit_anfis_mf(self._model([-1.0, 1.0], [1.0, 1.0]), torch.tensor([[-1.0], [1.0]]))
        self.assertEqual(
            (report["num_sensors"], report["num_terms_total"], report["num_rules"], report["order_violations"]),
            (1, 2, 2, 0),
        )
        self.assertEqual(report["order_violation_rate"], 0.0)
        self.assertEqual((report["sigma_collapse_frac"], report["sigma_blowup_frac"]), (0.0, 0.0))
        self.assertAlmostEqual(report["min_center_gap"], 2.0, places=5)
        self.assertAlmostEqual(report["min_adj_overlap"], math.exp(-0.5), places=5)
        self.assertAlmostEqual(report["max_adj_overlap"], math.exp(-0.5), places=5)
        self.assertEqual((report["coverage_min"], report["coverage_p05"], report["dead_rule_frac"]), (1.0, 1.0, 0.0))
        top = 1.0 / (1.0 + math.exp(-2.0))
        perplexity = math.exp(-(top * math.log(top) + (1 - top) * math.log(1 - top)))
        self.assertAlmostEqual(report["top1_rule_mass"], top, places=5)
        self.assertAlmostEqual(report["effective_rules_per_state"], perplexity, places=5)
        self.assertAlmostEqual(report["effective_rules_dataset"], 2.0, places=5)
        self.assertAlmostEqual(report["norm_firing_entropy"], math.log(perplexity) / math.log(2), places=5)

    def test_collapsed_model(self):
        model = self._model([1.0, -1.0, 8.0], [0.1, 0.1, 5.0])
        report = audit_anfis_mf(model, torch.tensor([[1.0], [-1.0], [0.0]]))
        self.assertEqual(report["order_violations"], 1)
        self.assertEqual(report["order_violation_rate"], 0.5)
        self.assertAlmostEqual(report["min_center_gap"], -2.0, places=5)
        self.assertAlmostEqual(report["sigma_collapse_frac"], 2 / 3, places=5)
        self.assertAlmostEqual(report["sigma_blowup_frac"], 1 / 3, places=5)
        self.assertAlmostEqual(report["min_adj_overlap"], math.exp(-50.0), delta=1e-25)
        self.assertAlmostEqual(report["coverage_min"], math.exp(-0.5 * (8.0 / 5.0) ** 2), places=5)
        dead = audit_anfis_mf(self._model([0.0, 50.0], [0.1, 0.1]), torch.zeros(4, 1))
        self.assertEqual(dead["dead_rule_frac"], 0.5)

    def test_unnormalized_firing_reports_the_weights_the_model_uses(self):
        model = self._model([-1.0, 1.0], [1.0, 1.0], normalize_firing=False)
        near = audit_anfis_mf(model, torch.tensor([[-1.0]]))
        self.assertAlmostEqual(near["top1_rule_mass"], 1.0, places=6)
        share = 1.0 / (1.0 + math.exp(-2.0))
        perplexity = math.exp(-(share * math.log(share) + (1 - share) * math.log(1 - share)))
        self.assertAlmostEqual(near["effective_rules_per_state"], perplexity, places=5)
        far = audit_anfis_mf(model, torch.tensor([[10.0]]))
        self.assertEqual(far["dead_rule_frac"], 1.0)
        self.assertAlmostEqual(far["top1_rule_mass"], math.exp(-40.5), delta=1e-22)
        silent = audit_anfis_mf(model, torch.tensor([[100.0]]))
        self.assertEqual((silent["dead_rule_frac"], silent["top1_rule_mass"]), (1.0, 0.0))
        self.assertTrue(math.isfinite(silent["effective_rules_per_state"]))
        self.assertTrue(math.isfinite(silent["effective_rules_dataset"]))

    def test_without_features_single_term_and_unsupported_membership(self):
        report = audit_anfis_mf(_constrained_anfis((1, 1)))
        self.assertNotIn("coverage_min", report)
        self.assertEqual(report["order_violation_rate"], 0.0)
        self.assertTrue(math.isnan(report["min_center_gap"]) and math.isnan(report["max_adj_overlap"]))
        self.assertEqual(audit_anfis_mf(_constrained_anfis((1, 1)), torch.zeros(3, 2))["norm_firing_entropy"], 0.0)
        with self.assertRaises(ValueError):
            audit_anfis_mf(ANFIS(sensors=[{"num_terms": 2, "membership": "bell"}]))


class NullFitnessSearchTest(unittest.TestCase):
    def _random_walk(self, membership, mf_init_scale):
        torch.manual_seed(7)
        features = torch.randn(512, 4)
        sensors = [{"name": f"s{i}", "num_terms": m, "membership": membership} for i, m in enumerate((3, 2, 3, 2))]
        model = ANFIS(sensors=sensors, out_dim=1)
        model.init_from_data(features)
        latent = ANFISLatent(model, features, torch.randn(512, 8))
        start = latent.get_flat_params("all")
        init_D = latent.param_init_scales("all", mf_init_scale)
        opt = CmaEsOptimizer(start, init_sigma=0.5, seed=0, diagonal=True, init_D=init_D)
        noise = torch.Generator().manual_seed(1)
        for _ in range(50):
            candidates = opt.ask()
            opt.tell(candidates, torch.rand(opt.pop_size, generator=noise))
            latent.set_flat_params(opt.mean_tensor())
        self.assertFalse(torch.equal(latent.get_flat_params("all"), start))
        return audit_anfis_mf(model, features)

    def test_random_walk_of_sep_cmaes_keeps_only_constrained_memberships_healthy(self):
        unconstrained = self._random_walk("gaussian", None)
        constrained = self._random_walk("constrained_gaussian", 0.2)
        self.assertGreater(unconstrained["order_violations"], 0)
        self.assertEqual(constrained["order_violations"], 0)
        self.assertEqual(constrained["sigma_collapse_frac"], 0.0)
        self.assertLess(constrained["dead_rule_frac"], 0.1)
        self.assertLessEqual(constrained["dead_rule_frac"], unconstrained["dead_rule_frac"])


if __name__ == "__main__":
    unittest.main()
