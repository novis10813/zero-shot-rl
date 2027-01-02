"""Fast synthetic CPU tests of the Stage A math (docs/posthoc-anfis-projection/stage-a-plan.md)."""

import contextlib
import functools
import io
import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import torch

from zero_shot_rl.analysis.posthoc_anfis_projection import config as C
from zero_shot_rl.analysis.posthoc_anfis_projection import plots
from zero_shot_rl.analysis.posthoc_anfis_projection import reference as R
from zero_shot_rl.analysis.posthoc_anfis_projection import run_stage_a as run
from zero_shot_rl.analysis.posthoc_anfis_projection import solvers as S
from zero_shot_rl.latent.anfis import ANFIS, get_consequent_theta, set_consequent_theta
from zero_shot_rl.provenance import sha256

D, P, K = C.Z_DIM, C.N_PARAMS, C.N_RULES


def synthetic_m(seed: int = 0) -> np.ndarray:
    """A full-rank M [50, 180] with a decaying spectrum like the real one (condition number about 2e3)."""
    rng = np.random.default_rng(seed)
    u, _ = np.linalg.qr(rng.standard_normal((D, D)))
    v, _ = np.linalg.qr(rng.standard_normal((P, D)))
    return (u * np.geomspace(0.25, 1e-4, D)) @ v.T


def random_z(seed: int) -> np.ndarray:
    return S.sphere_samples(1, D, seed)[0]


def synthetic_sensors(n: int = 400, seed: int = 0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 4)) * np.array([0.2, 0.3, 1.5, 2.0]) + np.array([1.0, 0.8, 0.5, 0.0])
    return torch.as_tensor(x, dtype=torch.float32)


class BasisTest(unittest.TestCase):
    def test_design_matrix_reproduces_the_model(self):
        sensors = synthetic_sensors()
        model = S.quantile_model(sensors)
        torch.manual_seed(0)
        set_consequent_theta(model, torch.randn(P, dtype=torch.float64))
        phi = S.feature_matrix(model, sensors)
        self.assertEqual(phi.shape, (400, P))
        theta = get_consequent_theta(model).detach().numpy()
        with torch.no_grad():
            expected = model(sensors.double()).squeeze(-1).numpy()
        np.testing.assert_allclose(phi @ theta, expected, atol=1e-10)

    def test_mapping_matrix_is_mean_outer_product(self):
        rng = np.random.default_rng(1)
        b, phi = rng.standard_normal((30, D)), rng.standard_normal((30, P))
        expected = sum(np.outer(b[n], phi[n]) for n in range(30)) / 30
        np.testing.assert_allclose(S.mapping_matrix(b, phi), expected, atol=1e-12)

    def test_scale_fixed_norm_and_scale_invariance(self):
        m, theta = synthetic_m(), np.random.default_rng(2).standard_normal(P)
        fixed = S.scale_fix(theta, m)
        self.assertAlmostEqual(float(np.linalg.norm(m @ fixed)), C.Z_NORM, places=10)
        np.testing.assert_allclose(S.scale_fix(7.0 * theta, m), fixed, atol=1e-10)
        np.testing.assert_allclose(S.latent_of(3.0 * theta, m), S.latent_of(theta, m), atol=1e-10)
        self.assertAlmostEqual(float(np.linalg.norm(S.latent_of(theta, m))), C.Z_NORM, places=10)

    def test_null_vectors_are_seeded_and_on_the_sphere(self):
        a, b = S.sphere_samples(100, D, 5), S.sphere_samples(100, D, 5)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(np.linalg.norm(a, axis=1), C.Z_NORM, atol=1e-10)
        self.assertFalse(np.allclose(a, S.sphere_samples(100, D, 6)))


class RidgeTest(unittest.TestCase):
    def setUp(self):
        self.m, self.z = synthetic_m(), random_z(3)
        self.path = S.RidgePath(self.m, self.z)

    def test_matches_the_normal_equations_with_dimensionless_alpha(self):
        alpha = 1e-3
        lam = alpha * np.linalg.norm(self.m, 2) ** 2
        direct = np.linalg.solve(self.m.T @ self.m + lam * np.eye(P), self.m.T @ self.z)
        np.testing.assert_allclose(self.path.theta(alpha), direct, rtol=1e-6, atol=1e-9)
        fixed = self.path.solution(alpha)
        self.assertAlmostEqual(self.path.fixed_norm(alpha), float(np.linalg.norm(fixed)), places=6)
        self.assertAlmostEqual(self.path.cosine(alpha), S.cosine(self.m @ fixed, self.z), places=8)

    def test_fixed_norm_falls_and_cosine_falls_with_alpha(self):
        alphas = np.geomspace(1e-9, 1e3, 40)
        norms = [self.path.fixed_norm(a) for a in alphas]
        cosines = [self.path.cosine(a) for a in alphas]
        self.assertTrue(all(x >= y - 1e-9 for x, y in zip(norms, norms[1:])))
        self.assertTrue(all(x >= y - 1e-9 for x, y in zip(cosines, cosines[1:])))


class TrustRegionTest(unittest.TestCase):
    def setUp(self):
        self.m, self.z = synthetic_m(), random_z(4)
        self.path = S.RidgePath(self.m, self.z)

    def test_binding_budget_is_met_exactly(self):
        rho = 0.5 * self.path.fixed_norm(1e-6)
        tr = S.trust_region(self.path, rho)
        self.assertTrue(tr.binding and tr.feasible)
        self.assertAlmostEqual(tr.norm, rho, delta=1e-7 * rho)
        self.assertAlmostEqual(float(np.linalg.norm(self.m @ tr.theta)), C.Z_NORM, places=8)

    def test_no_feasible_competitor_beats_it(self):
        rho = 0.5 * self.path.fixed_norm(1e-6)
        tr = S.trust_region(self.path, rho)
        rng = np.random.default_rng(0)
        best = 0.0
        for scale in (0.02, 0.1, 0.5, 2.0):
            for _ in range(300):
                cand = S.scale_fix(tr.theta + scale * rho * rng.standard_normal(P) / math.sqrt(P), self.m)
                if np.linalg.norm(cand) <= rho:
                    best = max(best, S.cosine(self.m @ cand, self.z))
        self.assertLessEqual(best, tr.cosine + 1e-9)

    def test_looser_budget_never_fits_worse(self):
        rho = 0.5 * self.path.fixed_norm(1e-6)
        self.assertGreaterEqual(S.trust_region(self.path, 2 * rho).cosine, S.trust_region(self.path, rho).cosine)

    def test_slack_and_infeasible_budgets_are_flagged(self):
        slack = S.trust_region(self.path, 1e12)
        self.assertFalse(slack.binding)
        self.assertGreater(slack.cosine, 0.999999)
        tiny = S.trust_region(self.path, 1e-6)
        self.assertFalse(tiny.feasible)


class SparseSolverTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.m = rng.standard_normal((D, P)) / math.sqrt(D)
        self.rules = (3, 17)
        theta = np.zeros(P)
        for r in self.rules:
            theta[5 * r : 5 * r + 5] = rng.standard_normal(5) + 2.0
        self.z = self.m @ theta
        self.theta = theta

    def test_elastic_net_satisfies_kkt_and_is_sparser_when_penalized_harder(self):
        mn, _ = S.standardize_columns(self.m)
        l1_max = float(np.max(np.abs(mn.T @ self.z)))
        l2 = 1e-4 * np.linalg.norm(mn, 2) ** 2
        w = S.elastic_net(mn, self.z, 0.1 * l1_max, l2, tol=1e-10)
        grad = mn.T @ (self.z - mn @ w) - l2 * w
        self.assertLessEqual(np.abs(grad[w == 0]).max(), 0.1 * l1_max + 1e-6)
        np.testing.assert_allclose(grad[w != 0], 0.1 * l1_max * np.sign(w[w != 0]), atol=1e-6)
        heavy = S.elastic_net(mn, self.z, 0.9 * l1_max, l2)
        self.assertLess(np.count_nonzero(heavy), np.count_nonzero(w))
        np.testing.assert_array_equal(S.elastic_net(mn, self.z, 1.0 * l1_max + 1e-9, l2), np.zeros(P))

    def test_sparse_path_returns_scale_fixed_solutions_for_every_beta(self):
        for kind in ("elastic_net", "group_lasso"):
            out = S.sparse_path(self.m, self.z, C.EN_BETAS, kind)
            self.assertEqual(sorted(out), sorted(C.EN_BETAS))
            for theta in out.values():
                self.assertAlmostEqual(float(np.linalg.norm(self.m @ theta)), C.Z_NORM, places=8)

    def test_group_lasso_selects_whole_rules(self):
        out = S.sparse_path(self.m, self.z, (0.25,), "group_lasso")[0.25]
        active = np.flatnonzero(np.linalg.norm(out.reshape(K, 5), axis=1) > 1e-9)
        self.assertTrue(set(self.rules) <= set(active.tolist()))
        self.assertLess(len(active), K)
        self.assertGreater(S.cosine(self.m @ out, self.z), 0.9)

    def test_elastic_net_recovers_a_light_penalty_fit(self):
        out = S.sparse_path(self.m, self.z, (0.01,), "elastic_net")[0.01]
        self.assertGreater(S.cosine(self.m @ out, self.z), 0.99)


class MetricsTest(unittest.TestCase):
    def test_pearson_and_oracle_r2(self):
        rng = np.random.default_rng(6)
        phi = rng.standard_normal((500, 20))
        true = phi @ rng.standard_normal(20)
        self.assertAlmostEqual(S.pearson_r2(2 * true + 5, true), 1.0, places=10)
        self.assertAlmostEqual(S.oracle_r2(phi, true), 1.0, places=10)
        noisy = true + rng.standard_normal(500) * 3
        self.assertLess(S.oracle_r2(phi, noisy), 1.0)
        self.assertEqual(S.pearson_r2(np.ones(5), np.arange(5.0)), 0.0)

    def test_mean_offset_norm_is_the_z_shift_of_an_additive_constant(self):
        rng = np.random.default_rng(7)
        b = rng.standard_normal((200, D)) + 0.3
        r = rng.standard_normal(200)
        shift = np.linalg.norm((b.T @ (r + 2.5)) / 200 - (b.T @ r) / 200)
        self.assertAlmostEqual(S.mean_offset_norm(r + 2.5, r, b.mean(0)), float(shift), places=8)

    def test_retention(self):
        self.assertAlmostEqual(S.retention(np.array([90.0, 110.0]), np.array([100.0, 100.0])), 1.0)


class PhysicalGradientTest(unittest.TestCase):
    def test_matches_finite_differences_including_firing_weight_terms(self):
        sensors = synthetic_sensors(300, seed=3)
        model = S.quantile_model(sensors)
        theta = np.random.default_rng(8).standard_normal(P)

        def reward(x):
            return (S.design_matrix(model, torch.as_tensor(x, dtype=torch.float64)) @ torch.as_tensor(theta)).detach().numpy()

        x = sensors.double().numpy()
        grad = S.expected_physical_gradient(model, sensors, theta, standardize=False)
        eps = 1e-6
        for d in range(4):
            step = np.zeros(4)
            step[d] = eps
            fd = ((reward(x + step) - reward(x - step)) / (2 * eps)).mean()
            self.assertAlmostEqual(float(grad[d]), float(fd), delta=1e-6 * max(1.0, abs(fd)))
        std = reward(x).std()
        np.testing.assert_allclose(S.expected_physical_gradient(model, sensors, theta), grad / std, rtol=1e-10)

    def test_includes_the_membership_derivative_not_just_the_slopes(self):
        sensors = synthetic_sensors(300, seed=4)
        model = S.quantile_model(sensors)
        theta = np.zeros(P)
        theta[4::5] = np.random.default_rng(9).standard_normal(K)  # biases only: slopes are zero
        grad = S.expected_physical_gradient(model, sensors, theta, standardize=False)
        self.assertGreater(np.abs(grad).max(), 1e-3)


class TransplantTest(unittest.TestCase):
    def setUp(self):
        self.m = synthetic_m(11)
        rng = np.random.default_rng(12)
        self.src = S.scale_fix(rng.standard_normal(P), self.m)
        self.tgt = S.scale_fix(rng.standard_normal(P), self.m)
        self.u_src, self.u_tgt = self.m @ self.src, self.m @ self.tgt
        self.du = self.u_tgt - self.u_src
        self.du_k = S.rule_dictionary(self.m, self.tgt) - S.rule_dictionary(self.m, self.src)
        self.scores = S.aligned_scores(self.du_k, self.du)

    def test_rule_dictionary_sums_to_the_latent(self):
        np.testing.assert_allclose(S.rule_dictionary(self.m, self.src).sum(0), self.u_src, atol=1e-12)

    def test_scores_sum_to_the_gap_norm(self):
        self.assertAlmostEqual(float(self.scores.sum()), float(np.linalg.norm(self.du)), places=10)

    def test_transplant_is_linear_in_the_selected_rule_differences(self):
        for k in C.KS:
            rules = S.top_k_rules(self.scores, k)
            mixed = S.transplant(self.src, self.tgt, rules)
            np.testing.assert_allclose(self.m @ mixed, self.u_src + self.du_k[rules].sum(0), atol=1e-12)

    def test_top_k_takes_the_largest_scores_and_full_transplant_is_the_target(self):
        rules = S.top_k_rules(self.scores, 3)
        self.assertEqual(set(rules.tolist()), set(np.argsort(-self.scores)[:3].tolist()))
        np.testing.assert_array_equal(S.transplant(self.src, self.tgt, range(K)), self.tgt)
        np.testing.assert_array_equal(S.transplant(self.src, self.tgt, []), self.src)

    def test_top_k_moves_toward_the_target_faster_than_a_typical_random_k(self):
        k = 6
        top = S.cosine(self.m @ S.transplant(self.src, self.tgt, S.top_k_rules(self.scores, k)), self.u_tgt)
        rng = np.random.default_rng(0)
        random_cos = [S.cosine(self.m @ S.transplant(self.src, self.tgt, s), self.u_tgt) for s in S.uniform_subsets(K, k, 30, rng)]
        self.assertGreater(top, np.median(random_cos))

    def test_uniform_subsets_are_distinct_and_seeded(self):
        a = S.uniform_subsets(K, 3, 10, np.random.default_rng(1))
        b = S.uniform_subsets(K, 3, 10, np.random.default_rng(1))
        self.assertEqual(len({tuple(s) for s in a}), 10)
        self.assertTrue(all((x == y).all() for x, y in zip(a, b)))
        self.assertTrue(all(len(s) == 3 for s in a))

    def test_mass_matched_subsets_match_the_top_mass_and_exclude_the_top_set(self):
        for k in (3, 6):
            top = S.top_k_rules(self.scores, k)
            target = self.scores[top].sum()
            subsets, err = S.mass_matched_subsets(self.scores, k, C.N_MASS_MATCHED, np.random.default_rng(2))
            self.assertEqual(len(subsets), C.N_MASS_MATCHED)
            for subset, e in zip(subsets, err):
                self.assertEqual(len(subset), k)
                self.assertFalse(np.array_equal(subset, top))
                self.assertAlmostEqual(abs(self.scores[subset].sum() - target) / abs(target), e, places=10)
                self.assertLessEqual(e, C.MASS_TOLERANCE)

    def test_mass_matched_falls_back_to_the_closest_subsets_when_none_match(self):
        scores = np.zeros(K)
        scores[0] = 100.0
        subsets, err = S.mass_matched_subsets(scores, 1, 3, np.random.default_rng(0))
        self.assertEqual(len(subsets), 3)
        self.assertTrue(np.all(err > C.MASS_TOLERANCE))

    def test_svd_control_matches_the_requested_cosine_with_a_non_rule_direction(self):
        for k in C.KS:
            rules = S.top_k_rules(self.scores, k)
            target_cos = S.cosine(self.m @ S.transplant(self.src, self.tgt, rules), self.u_tgt)
            ctl = S.svd_control(self.m, self.u_src, self.du, self.u_tgt, target_cos)
            self.assertAlmostEqual(ctl.cosine, target_cos, places=8)
            self.assertAlmostEqual(S.cosine(ctl.z, self.u_tgt), target_cos, places=8)
            self.assertAlmostEqual(float(np.linalg.norm(ctl.z)), C.Z_NORM, places=8)
            self.assertTrue(0.0 <= ctl.t <= 1.0 and 1 <= ctl.m <= D)

    def test_svd_control_with_no_progress_returns_the_source(self):
        ctl = S.svd_control(self.m, self.u_src, self.du, self.u_tgt, S.cosine(self.u_src, self.u_tgt) - 0.1)
        self.assertEqual((ctl.m, ctl.t), (0, 0.0))

    def test_recovery_fraction(self):
        self.assertAlmostEqual(S.recovery_fraction(np.array([150.0]), np.array([100.0]), np.array([200.0])), 0.5)


class GeometryTest(unittest.TestCase):
    def setUp(self):
        self.z1, self.z2 = random_z(20), random_z(21)
        self.basis = S.plane_basis(self.z1, self.z2)

    def test_basis_is_orthonormal(self):
        np.testing.assert_allclose(self.basis @ self.basis.T, np.eye(2), atol=1e-12)

    def test_geodesic_chart_grid_lies_exactly_on_the_sphere_and_round_trips(self):
        hats = np.stack([S.latent_of_vector(random_z(30 + i)) for i in range(8)])
        chart = S.geodesic_chart(hats, 0, 1, 2)
        np.testing.assert_allclose(np.linalg.norm(chart.mu), C.Z_NORM, atol=1e-10)
        np.testing.assert_allclose(chart.basis @ chart.basis.T, np.eye(2), atol=1e-10)
        np.testing.assert_allclose(chart.basis @ chart.mu, 0.0, atol=1e-10)
        self.assertLessEqual(chart.r_max, 0.95 * math.pi)
        coords, z = S.chart_grid(chart)
        self.assertEqual(z.shape, (C.GRID**2, D))
        np.testing.assert_allclose(np.linalg.norm(z, axis=1), C.Z_NORM, atol=1e-5)
        self.assertEqual(float(np.abs(S.sphere_residual(z)).max() < 1e-5), 1.0)
        inside = np.linalg.norm(coords, axis=1) < math.pi - 1e-3
        back, off = S.chart_coordinates(z[inside], chart)
        np.testing.assert_allclose(back, coords[inside], atol=1e-6)
        self.assertLess(float(off.max()), 1e-5)

    def test_chart_axes_follow_the_requested_centroids(self):
        hats = np.stack([S.latent_of_vector(random_z(40 + i)) for i in range(4)])
        chart = S.geodesic_chart(hats, 0, 1, 2)
        (a0, b0), (a1, b1) = S.chart_coordinates(hats[:2], chart)[0]
        self.assertAlmostEqual(float(b0), 0.0, places=8)
        self.assertAlmostEqual(float(b1), 0.0, places=8)
        self.assertAlmostEqual(float(a0), -float(a1), places=8)
        self.assertGreater(float(a1), 0.0)
        self.assertGreater(float(S.chart_coordinates(hats[2:3], chart)[0][0, 1]), 0.0)

    def test_principal_angle_between_planes(self):
        self.assertAlmostEqual(S.principal_angle_deg(self.basis, self.basis), 0.0, places=5)
        e = np.eye(D)
        tilted = np.stack([e[0], math.cos(0.5) * e[1] + math.sin(0.5) * e[2]])
        self.assertAlmostEqual(S.principal_angle_deg(np.stack([e[0], e[1]]), tilted), math.degrees(0.5), places=8)

    def test_collinear_latents_have_no_plane(self):
        with self.assertRaises(ValueError):
            S.plane_basis(self.z1, 2 * self.z1)

    def test_karcher_mean_of_a_symmetric_cluster_is_its_center(self):
        center = random_z(30)
        rng = np.random.default_rng(31)
        offsets = rng.standard_normal((6, D))
        offsets -= (offsets @ center / (center @ center))[:, None] * center
        pts = [S.sphere_exp(center, 0.3 * o / np.linalg.norm(o) * C.Z_NORM) for o in offsets] + [S.sphere_exp(center, -0.3 * o / np.linalg.norm(o) * C.Z_NORM) for o in offsets]
        mean = S.karcher_mean(np.stack(pts))
        np.testing.assert_allclose(mean, center, atol=1e-6)
        np.testing.assert_allclose(S.sphere_exp(center, S.sphere_log(center, pts[0])), pts[0], atol=1e-8)


class SphereInvariantTest(unittest.TestCase):
    def assert_on_sphere(self, z: np.ndarray, label: str):
        np.testing.assert_allclose(np.linalg.norm(np.atleast_2d(z), axis=1), C.Z_NORM, atol=1e-5, err_msg=label)

    def test_rollout_latents_on_sphere(self):
        m = synthetic_m(51)
        ids = [f"x{i}" for i in range(C.N_LATENTS)]
        zs = lambda off: np.stack([random_z(off + i) for i in range(C.N_LATENTS)])  # noqa: E731
        lat = {(method, "walk"): SimpleNamespace(z=zs(100 + 10 * j), ids=ids) for j, method in enumerate([C.FROZEN, C.ANFIS_METHOD, *C.STANDARD_METHODS[1:]])}
        rho = S.RidgePath(m, lat[(C.FROZEN, "walk")].z[0]).fixed_norm(1e-3)
        ctx = SimpleNamespace(m_standard=m, latents=lat, backbone=lambda method: (m, None), rho=lambda task: rho)
        for method in C.STANDARD_METHODS:
            for point, z in run.point_latents(ctx, "walk", method).items():
                self.assert_on_sphere(z, f"point_latents {method} {point}")
        for i in range(2):
            controls, _, mass_err = run.pair_controls(ctx, "walk", C.FROZEN, C.ANFIS_METHOD, i, rho)
            self.assertTrue({"src", "tgt"} <= set(controls) and mass_err)
            for kind in ("src", "tgt", "top", "uniform", "mass", "svd"):
                names = [n for n in controls if n.startswith(kind)]
                self.assertTrue(names, kind)
                for name in names:
                    self.assert_on_sphere(controls[name], f"pair_controls {name}")
        ctx.latents[(C.FROZEN, "walk")] = lat[(C.FROZEN, "walk")]
        hats = np.stack([run.centroid(ctx, method, "walk") for method in C.STANDARD_METHODS])
        self.assert_on_sphere(hats, "View A centroids")
        charts = run.view_a_charts(ctx, "walk")
        for panel, chart in charts.items():
            self.assert_on_sphere(S.chart_grid(chart)[1], f"View A grid {panel}")
            path = np.stack([S.latent_of_vector(z.mean(0)) for z in (controls["top6"][None], controls["src"][None], controls["tgt"][None])])
            self.assert_on_sphere(path, f"View A transplant path {panel}")


class StatsTest(unittest.TestCase):
    def test_bootstrap_ci_is_seeded_and_brackets_the_estimate(self):
        a = np.arange(10.0) + 100
        b = np.arange(10.0)
        est, lo, hi = S.paired_bootstrap(S.mean_diff, a, b, n_boot=2000)
        self.assertEqual((est, lo, hi), (100.0, 100.0, 100.0))
        again = S.paired_bootstrap(S.mean_diff, a, b, n_boot=2000)
        self.assertEqual((est, lo, hi), again)

    def test_bootstrap_ci_excludes_zero_only_for_a_real_difference(self):
        rng = np.random.default_rng(0)
        base = rng.standard_normal(10) * 10
        _, lo, hi = S.paired_bootstrap(S.mean_diff, base + 5 + rng.standard_normal(10), base, n_boot=2000)
        self.assertTrue(S.ci_excludes_zero(lo, hi))
        _, lo, hi = S.paired_bootstrap(S.mean_diff, base + rng.standard_normal(10) * 5, base, n_boot=2000)
        self.assertFalse(S.ci_excludes_zero(lo, hi))

    def test_bootstrap_pairs_resample_the_same_rows(self):
        a = np.arange(10.0)
        est, lo, hi = S.paired_bootstrap(lambda x, y: float(np.mean(x - y)), a, a, n_boot=500)
        self.assertEqual((est, lo, hi), (0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            S.paired_bootstrap(S.mean_diff, a, a[:5])

    def test_wasserstein_of_a_shifted_sample_is_the_shift(self):
        rng = np.random.default_rng(1)
        x = rng.standard_normal((500, 4))
        self.assertAlmostEqual(S.mean_sensor_wasserstein(x, x + 0.7), 0.7, places=10)
        self.assertEqual(S.mean_sensor_wasserstein(x, x), 0.0)
        shifts = np.array([0.0, 1.0, 2.0, 3.0])
        self.assertAlmostEqual(S.mean_sensor_wasserstein(x, x + shifts), 1.5, places=10)


class VerdictTest(unittest.TestCase):
    def test_rq1(self):
        self.assertEqual(S.rq1_verdict(0.99, 0.9, 0.95, 0.8, 0.95, 0.9), "confirmed")
        self.assertEqual(S.rq1_verdict(0.85, 0.9, 0.95, 0.8, 0.95, 0.9), "falsified")
        self.assertEqual(S.rq1_verdict(0.99, 0.9, 0.95, 0.8, 0.70, 0.6), "falsified")
        self.assertEqual(S.rq1_verdict(0.99, 0.9, 0.95, 0.8, 0.82, 0.75), "inconclusive")
        self.assertEqual(S.rq1_verdict(0.99, 0.9, 0.95, 0.8, 0.95, 0.80), "inconclusive")

    def test_rq2a(self):
        self.assertEqual(S.rq2a_verdict(0.8), "optimization_limit")
        self.assertEqual(S.rq2a_verdict(0.6), "mixed")
        self.assertEqual(S.rq2a_verdict(0.2), "basis_norm_limit")

    def test_shares_need_matching_signs_and_a_clear_total(self):
        self.assertTrue(S.shares_reportable(10.0, 20.0, (5.0, 40.0)))
        self.assertFalse(S.shares_reportable(-10.0, 20.0, (5.0, 40.0)))
        self.assertFalse(S.shares_reportable(10.0, 20.0, (-5.0, 40.0)))


class ConfigTest(unittest.TestCase):
    def test_frozen_constants(self):
        self.assertEqual((len(C.METHODS), len(C.STANDARD_METHODS), len(C.TASKS)), (9, 8, 4))
        self.assertEqual(C.EVAL_SEEDS, tuple(range(25, 35)))
        self.assertEqual((C.N_RULES, C.N_PARAMS, C.Z_DIM), (36, 180, 50))
        self.assertEqual(C.KS, (1, 3, 6))
        self.assertEqual(C.ALPHAS, (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1))
        self.assertEqual((C.GRID, C.N_NULL), (15, 100))
        self.assertNotIn(C.SOFT_METHOD, C.STANDARD_METHODS)
        self.assertEqual(math.prod(C.TERM_COUNTS), C.N_RULES)


class RunnerTest(unittest.TestCase):
    def test_row_store_refuses_to_clobber_and_resumes_by_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.csv"
            store = run.RowStore(path, ("task", "method"), resume=False)
            store.add([{"task": "walk", "method": "a", "x": 1}], "walk", "a")
            with self.assertRaises(FileExistsError):
                run.RowStore(path, ("task", "method"), resume=False)
            again = run.RowStore(path, ("task", "method"), resume=True)
            self.assertTrue(again.has("walk", "a"))
            self.assertFalse(again.has("walk", "b"))
            again.add([{"task": "walk", "method": "b", "x": 2}], "walk", "b")
            self.assertEqual(len(pd.read_csv(path)), 2)

    def test_null_linear_rows_resume_by_task_and_null_method(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "null_linear.csv"
            store = run.RowStore(path, ("task", "method"), resume=False)
            store.add([{"task": "walk", "method": "null:standard", "x": 1}], "walk", "null:standard")
            again = run.RowStore(path, ("task", "method"), resume=True)
            self.assertTrue(again.has("walk", "null:standard"))
            self.assertFalse(again.has("walk", "null:soft"))
            again.add([{"task": "walk", "method": "null:soft", "x": 2}], "walk", "null:soft")
            final = run.RowStore(path, ("task", "method"), resume=True)
            self.assertTrue(final.has("walk", "null:soft"))

    def test_publish_is_write_once_unless_resuming(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.json"
            run.publish_json({"a": 1}, path, resume=False)
            with self.assertRaises(FileExistsError):
                run.publish_json({"a": 2}, path, resume=False)
            run.publish_json({"a": 3}, path, resume=True)
            self.assertIn('"a": 3', path.read_text())
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["out.json"])

    def test_planned_episode_counts_match_the_plan(self):
        counts = run.plan(C.TASKS)
        self.assertEqual(counts["rq1"], 10800)
        self.assertEqual(counts["rq2a_learned_mf"], 1200)
        self.assertEqual(counts["rq3_view_a_first_panel"], 9000)

    def test_cli_defaults(self):
        args = run.build_parser().parse_args(["--stage", "linear", "--dry-run"])
        self.assertTrue(args.dry_run and not args.resume)
        self.assertEqual(args.out_dir, C.OUT_DIR)

    def test_rq2b_verdict_follows_the_pre_registered_rules(self):
        def block(task, rec_top, lo_uniform, lo_mass, hi_svd):
            rows = [("top", rec_top, rec_top - 0.1, None, None), ("uniform", 0.1, 0.0, lo_uniform, 1.0), ("mass", 0.1, 0.0, lo_mass, 1.0), ("svd", 0.1, 0.0, 0.0, hi_svd)]
            return [{"task": task, "source": C.FROZEN, "target": "LoLA (z)", "k": 6, "condition": c, "rec": r, "rec_ci_lo": lo, "top_minus_ci_lo": a, "top_minus_ci_hi": b} for c, r, lo, a, b in rows]

        good = pd.DataFrame([r for t in C.TASKS[:3] for r in block(t, 0.7, 0.1, 0.1, 0.2)])
        self.assertEqual(run.rq2b_verdict(good, C.TASKS)["verdict"], "confirmed")  # fewer than 4 eligible: all eligible must pass
        mixed = pd.DataFrame([r for t in C.TASKS[:2] for r in block(t, 0.7, 0.1, 0.1, 0.2)] + [r for t in C.TASKS[2:] for r in block(t, 0.1, 0.1, 0.1, 0.2)])
        self.assertEqual(run.rq2b_verdict(mixed, C.TASKS)["verdict"], "inconclusive")  # 2 of 4 pass, none fail on the controls
        bad = pd.DataFrame([r for t in C.TASKS for r in block(t, 0.7, 0.1, -0.1, 0.2)])
        self.assertEqual(run.rq2b_verdict(bad, C.TASKS)["verdict"], "falsified")
        self.assertEqual(run.rq2b_verdict(pd.DataFrame(), C.TASKS)["verdict"], "no_eligible_pairs")

    def test_recovery_rows_score_the_gap_share_with_a_paired_ci(self):
        rng = np.random.default_rng(0)
        env = rng.standard_normal(10) * 5
        jmap = {"src": np.tile(100 + env, (10, 1)), "tgt": np.tile(300 + env, (10, 1))}
        cosmap = {}
        for k in C.KS:
            names = [f"top{k}", f"svd{k}"] + [f"uniform{k}_{d}" for d in range(C.N_UNIFORM)] + [f"mass{k}_{d}" for d in range(C.N_MASS_MATCHED)]
            for name in names:
                share = 0.5 if name.startswith("top") else 0.1
                jmap[name] = np.tile(100 + share * 200 + env, (10, 1))
                cosmap[name] = 0.9
        rows = pd.DataFrame(run.recovery_rows("walk", C.FROZEN, "LoLA (z)", jmap, cosmap))
        top = rows[(rows["k"] == 6) & (rows["condition"] == "top")].iloc[0]
        self.assertAlmostEqual(top["rec"], 0.5, places=10)
        uniform = rows[(rows["k"] == 6) & (rows["condition"] == "uniform")].iloc[0]
        self.assertAlmostEqual(uniform["top_minus_rec"], 0.4, places=10)
        self.assertGreater(uniform["top_minus_ci_lo"], 0.0)


class PlotsTest(unittest.TestCase):
    def test_view_a_rejects_soft_fb_and_view_b_draws_all_nine_methods(self):
        points = pd.DataFrame([{"task": "walk", "panel": "A", "method": C.SOFT_METHOD, "latent_idx": 0, "a": 0.0, "b": 0.0, "off_plane": 0.0, "J_base": 1.0}])
        axis = np.linspace(-1.2, 1.2, 15)
        grid = {"axis": axis, "mean": np.zeros((15, 15)), "se": np.ones((15, 15)), "planes": np.array(["a", "b"])}
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                plots.plot_view_a("walk", "A", grid, points, pd.DataFrame(), pd.DataFrame(), Path(tmp) / "a.png")
            rng = np.random.default_rng(0)
            grad = pd.DataFrame([{"task": "walk", "method": m, "latent_id": f"x{i}", **{f"g_{s}": rng.standard_normal() for s in C.SENSORS}, "J_base": rng.random() * 100} for m in C.METHODS for i in range(10)])
            plots.plot_view_b(grad, ["walk"], Path(tmp) / "b.png")
            self.assertGreater((Path(tmp) / "b.png").stat().st_size, 1000)


QUAD = C.DOMAIN_SPECS["quadruped"]


def png_width(path: Path) -> int:
    header = path.read_bytes()[:24]
    assert header[:8] == b"\x89PNG\r\n\x1a\n", path
    return int.from_bytes(header[16:20], "big")


def quadruped_reference(n: int = 200) -> R.Reference:
    rng = np.random.default_rng(0)
    return R.Reference(rng.standard_normal((n, 3)), synthetic_sensors(n).numpy(), rng.standard_normal((n, D)), rng.standard_normal((n, D)))


def dry_run(*argv: str) -> dict:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        run.main([*argv, "--dry-run"])
    return json.loads(out.getvalue())


class DomainSpecTest(unittest.TestCase):
    def test_walker_is_the_module_default(self):
        walker = C.get_domain_spec("walker")
        self.assertEqual((walker.tasks, walker.sensors, walker.term_counts), (C.TASKS, C.SENSORS, (3, 2, 3, 2)))
        self.assertEqual((walker.default_out_dir, walker.eval_episodes_csv), (C.OUT_DIR, C.EVAL_EPISODES_CSV))
        self.assertEqual((walker.anfis_config(), walker.view_b_pairs), (C.ANFIS_CONFIG, C.VIEW_B_PAIRS))
        with self.assertRaises(ValueError):
            C.get_domain_spec("point_mass_maze")

    def test_quadruped_basis_and_view_b_axes(self):
        self.assertEqual(QUAD.tasks, ("stand", "jump", "roll", "roll_fast"))
        config = QUAD.anfis_config()
        self.assertEqual([(s["name"], s["num_terms"]) for s in config["sensors"]], [("torso_upright", 2), ("com_height", 3), ("torso_vel_x", 3), ("torso_speed", 2)])
        model = S.quantile_model(synthetic_sensors(), config)
        self.assertEqual((tuple(model.sensor_names), model.term_counts), (QUAD.sensors, (2, 3, 3, 2)))
        self.assertEqual((QUAD.n_rules, QUAD.n_params), (36, 180))
        self.assertEqual(set(QUAD.view_b_pairs), set(QUAD.tasks))
        self.assertTrue(all(set(pair) <= set(QUAD.sensors) for pair in QUAD.view_b_pairs.values()))
        self.assertEqual(QUAD.eval_episodes_csv.parent.name, "stage_a_s2_merged")
        self.assertIsNone(QUAD.v2_reference)

    def test_every_domain_fits_the_shared_parameter_layout_and_task_thresholds(self):
        for spec in C.DOMAIN_SPECS.values():
            self.assertEqual((spec.n_rules, spec.params_per_rule, len(spec.tasks)), (C.N_RULES, C.PARAMS_PER_RULE, len(C.TASKS)), spec.domain)

    def test_path_overrides_drop_the_soft_fb_hash(self):
        args = run.build_parser().parse_args(["--domain", "quadruped", "--soft-fb-ckpt", "/x.pt", "--latents-dir", "/lat"])
        spec = run.effective_spec(args)
        self.assertEqual((spec.soft_fb_ckpt, spec.soft_fb_sha256, spec.eval_episodes_csv), (Path("/x.pt"), None, Path("/lat/eval_episodes.csv")))
        self.assertEqual(run.effective_spec(run.build_parser().parse_args(["--domain", "quadruped"])), QUAD)

    def test_rnd_dataset_override_replaces_only_that_path(self):
        argv = ["--domain", "quadruped", "--rnd-dataset", "datasets/quadruped/rnd/dataset.npz"]
        spec = run.effective_spec(run.build_parser().parse_args(argv))
        self.assertEqual(spec, replace(QUAD, rnd_dataset=Path("datasets/quadruped/rnd/dataset.npz")))
        self.assertEqual(run.effective_spec(run.build_parser().parse_args(argv[:2])).rnd_dataset, QUAD.rnd_dataset)

    def test_fb_checkpoint_with_the_wrong_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "fb.pt"
            ckpt.write_bytes(b"not the checkpoint")
            with self.assertRaisesRegex(ValueError, "sha256 mismatch"):
                R.load_fb_agent(replace(QUAD, fb_ckpt=ckpt))


class VerifyReferenceTest(unittest.TestCase):
    def test_without_a_v2_set_checks_shapes_finiteness_and_norms(self):
        ref = quadruped_reference()
        summary = R.verify_reference(ref, QUAD)
        self.assertEqual(summary["n_states"], 200)
        self.assertGreater(summary["backward_min_row_norm"], 0.0)
        nan = ref.sensors.copy()
        nan[3, 1] = np.nan
        zero_row = ref.backward_soft.copy()
        zero_row[0] = 0.0
        for bad, message in (
            (replace(ref, sensors=nan), "non-finite"),
            (replace(ref, backward=ref.backward[:, :-1]), "shape"),
            (replace(ref, sensors=ref.sensors[:-1]), "shape"),
            (replace(ref, backward_soft=zero_row), "zero-norm"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                R.verify_reference(bad, QUAD)


class DomainCliTest(unittest.TestCase):
    def test_walker_dry_run_defaults(self):
        plan = dry_run()
        self.assertEqual((plan["domain"], plan["tasks"], plan["out_dir"]), ("walker", list(C.TASKS), str(C.OUT_DIR)))
        self.assertEqual(plan["stages"], list(run.STAGES))
        self.assertEqual(plan["planned_episodes"], {"rq1": 10800, "rq2a_learned_mf": 1200, "rq2a_dispersion": 800, "rq2b_upper_bound": 40800, "rq3_view_a_first_panel": 9000, "rq3_centroids": 320})

    def test_quadruped_task_2_1_dry_run(self):
        plan = dry_run("--domain", "quadruped", "--skip-rq2b", "--skip-view-a")
        self.assertEqual((plan["tasks"], plan["out_dir"]), (list(QUAD.tasks), str(QUAD.default_out_dir)))
        self.assertEqual(plan["stages"], ["linear", "rq1", "rq2", "plots"])
        self.assertEqual(plan["planned_episodes"], {"rq1": 10800, "rq2a_learned_mf": 1200, "rq2a_dispersion": 800, "rq2b_upper_bound": 0, "rq3_view_a_first_panel": 0, "rq3_centroids": 0})
        self.assertEqual(sum(plan["planned_episodes"].values()), 12800)

    def test_tasks_are_validated_against_the_domain(self):
        self.assertEqual(dry_run("--domain", "quadruped", "--tasks", "roll_fast")["tasks"], ["roll_fast"])
        for argv in (["--domain", "quadruped", "--tasks", "walk"], ["--tasks", "jump"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run.build_parser().parse_args(argv)

    def test_view_a_stage_alone_with_skip_view_a_does_nothing(self):
        out = io.StringIO()
        with mock.patch.object(run, "build_context", side_effect=AssertionError("must not load anything")), contextlib.redirect_stdout(out):
            run.main(["--domain", "quadruped", "--stage", "rq3", "--skip-view-a"])
        self.assertIn("nothing to do", out.getvalue())


class StagePlotsTest(unittest.TestCase):
    """``stage_plots`` with the plot functions faked: each figure file records what it was drawn from."""

    def draw(self, out: Path, spec: C.DomainSpec, tasks, skip_view_a: bool = False) -> dict:
        for name in ("linear_probe.csv", "null_linear.csv", "view_b_gradients.csv"):
            (out / name).write_text("task\n")
        ctx = SimpleNamespace(out=out, tasks=tasks, spec=spec, rho=lambda task: 1.0)
        with (
            mock.patch.object(plots, "plot_rq1_pareto", lambda *a, **k: a[3].write_text("rq1")),
            mock.patch.object(plots, "plot_view_b", lambda *a, **k: a[2].write_text("view_b")),
            mock.patch.object(plots, "plot_view_a", lambda task, panel, grid, *a: a[-1].write_text(str(grid["source"]))),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            run.stage_plots(ctx, SimpleNamespace(skip_rq2b=True, skip_view_a=skip_view_a))
        return {p.name: p.read_text() for p in (out / "figures").iterdir()}

    def write_grids(self, out: Path) -> None:
        (out / "rq3").mkdir()
        for stem in ("roll_A", "roll_fast_A"):
            np.savez(out / "rq3" / f"{stem}.npz", source=stem)

    def test_view_a_of_roll_never_reads_the_roll_fast_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.write_grids(out)
            figures = self.draw(out, QUAD, ("roll",))
        self.assertEqual({n: v for n, v in figures.items() if "view_a" in n}, {"quadruped_view_a_roll_A.png": "roll_A"})

    def test_skip_view_a_ignores_stale_grids(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.write_grids(out)
            figures = self.draw(out, QUAD, ("roll", "roll_fast"), skip_view_a=True)
        self.assertEqual(sorted(figures), ["quadruped_rq1_pareto.png", "quadruped_view_b.png"])

    def test_only_non_walker_figures_carry_the_domain_prefix(self):
        for domain, names in (("walker", ["rq1_pareto.png", "view_b.png"]), ("quadruped", ["quadruped_rq1_pareto.png", "quadruped_view_b.png"])):
            with tempfile.TemporaryDirectory() as tmp:
                self.assertEqual(sorted(self.draw(Path(tmp), C.get_domain_spec(domain), ("stand",))), names)

    def test_exclude_plot_methods_omits_method_from_legends_and_validates_names(self):
        excluded = "ReLA (z)"
        rng = np.random.default_rng(0)
        probe = pd.DataFrame([
            {"task": "walk", "method": m, "solver": "ridge", "alpha": a, "norm": 10.0 / a, "cosine": 0.9, "r2": 0.8}
            for m in C.METHODS for a in (1e-3, 1e-2)
        ])
        null = pd.DataFrame([
            {"task": "walk", "method": b, "solver": "ridge", "alpha": a, "norm": 10.0 / a, "cosine": 0.2 + 0.05 * i, "r2": 0.1 + 0.05 * i}
            for b in ("null:standard", "null:soft") for a in (1e-3, 1e-2) for i in range(4)
        ])
        grad = pd.DataFrame([
            {"task": "walk", "method": m, "latent_id": f"x{i}", **{f"g_{s}": rng.standard_normal() for s in C.SENSORS}, "J_base": rng.random() * 100}
            for m in C.METHODS for i in range(3)
        ])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            probe.to_csv(out / "linear_probe.csv", index=False)
            null.to_csv(out / "null_linear.csv", index=False)
            grad.to_csv(out / "view_b_gradients.csv", index=False)
            probe_before = (out / "linear_probe.csv").read_text()
            grad_before = (out / "view_b_gradients.csv").read_text()
            ctx = SimpleNamespace(out=out, tasks=("walk",), spec=C.get_domain_spec("walker"), rho=lambda task: 100.0)
            legends = {}
            orig_save = plots._save

            def capture_save(fig, path):
                legends[path.name.replace(".partial", "")] = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
                orig_save(fig, path)

            with mock.patch.object(plots, "_save", side_effect=capture_save), contextlib.redirect_stdout(io.StringIO()):
                run.stage_plots(ctx, SimpleNamespace(skip_rq2b=True, skip_view_a=True), exclude_plot_methods=(excluded,))

            expected_methods = [m for m in C.METHODS if m != excluded]
            self.assertNotIn(excluded, legends["rq1_pareto.png"])
            self.assertTrue(set(expected_methods) <= set(legends["rq1_pareto.png"]))
            self.assertEqual(legends["view_b.png"], expected_methods)
            self.assertEqual((out / "linear_probe.csv").read_text(), probe_before)
            self.assertEqual((out / "view_b_gradients.csv").read_text(), grad_before)

            with self.assertRaises(ValueError):
                run.stage_plots(ctx, SimpleNamespace(skip_rq2b=True, skip_view_a=True), exclude_plot_methods=("Not A Method",))
            with mock.patch.object(run, "build_context", side_effect=AssertionError("must validate before loading")):
                with self.assertRaises(ValueError):
                    run.main(["--stage", "plots", "--exclude-plot-methods", "Not A Method"])
        self.assertEqual(run.build_parser().parse_args(["--exclude-plot-methods", excluded]).exclude_plot_methods, [excluded])
        self.assertEqual(run.build_parser().parse_args([]).exclude_plot_methods, ())


class QuadrupedPipelineTest(unittest.TestCase):
    """``main`` on a synthetic quadruped with real loaders; only the reference regeneration and the rollouts are faked."""

    def write_inputs(self, root: Path) -> C.DomainSpec:
        entries, latents, episodes = [], [], []
        rng = np.random.default_rng(0)
        for method in C.METHODS:
            for task in QUAD.tasks:
                for i in range(C.N_LATENTS):
                    latent_id = f"ref{i}"
                    entries.append({"domain": "quadruped", "group": "g", "method": method, "task": task, "latent_id": latent_id, "row_index": len(latents), "array_key": "Z__quadruped"})
                    latents.append(S.sphere_samples(1, D, len(latents))[0])
                    episodes += [{"domain": "quadruped", "method": method, "task": task, "latent_id": latent_id, "eval_seed": s, "episode_return": 500 + rng.standard_normal()} for s in C.EVAL_SEEDS]
        np.savez(root / "latents.npz", Z__quadruped=np.stack(latents))
        (root / "latents_index.json").write_text(json.dumps(entries))
        pd.DataFrame(episodes).to_csv(root / "eval_episodes.csv", index=False)
        manifest = []
        sensors = synthetic_sensors()
        for i in range(C.N_LATENTS):
            torch.manual_seed(i)
            model = ANFIS(**QUAD.anfis_config())
            model.init_from_data(sensors)
            set_consequent_theta(model, torch.randn(P))
            ckpt = root / f"anfis{i}.pt"
            model.save(ckpt)
            manifest += [{"method": "ANFIS (sep-CMA-ES)", "run_id": f"ft{1000 + 10 * i}", "task": t, "source_type": "pt", "source_path": str(ckpt)} for t in QUAD.tasks]
        (root / "manifest_in.json").write_text(json.dumps(manifest))
        for name in ("fb.pt", "soft.pt"):
            (root / name).write_bytes(name.encode())
        return replace(QUAD, fb_ckpt=root / "fb.pt", soft_fb_ckpt=root / "soft.pt", manifests=(str(root / "manifest_in.json"),), latents_dir=root)

    def test_task_2_1_stages_write_quadruped_outputs(self):
        returns = np.random.default_rng(1)

        def fake_eval(ctx, method, task, zs, chunk=10):
            return 500 + returns.standard_normal((len(zs), len(C.EVAL_SEEDS)))

        def fake_rollout(ctx, method, task, z):
            return 500 + returns.standard_normal(len(C.EVAL_SEEDS)), synthetic_sensors(20).numpy()[None].repeat(len(C.EVAL_SEEDS), 0)

        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp), Path(tmp) / "out"
            spec = self.write_inputs(root)
            fast_bootstrap = functools.partial(S.paired_bootstrap, n_boot=50)
            log = io.StringIO()
            with (
                mock.patch.dict(C.DOMAIN_SPECS, {"quadruped": spec}),
                mock.patch.object(R, "regenerate_reference", lambda s: quadruped_reference()),
                mock.patch.object(run.Context, "eval_zs", fake_eval),
                mock.patch.object(run, "rollout_sensors", fake_rollout),
                mock.patch.object(run, "stage_rq2b", side_effect=AssertionError("RQ2B must be skipped")),
                mock.patch.object(run, "stage_rq3", side_effect=AssertionError("View A must be skipped")),
                mock.patch.object(S, "sparse_path", lambda *a, **k: {}),
                mock.patch.object(S, "paired_bootstrap", fast_bootstrap),
                mock.patch.object(C, "N_NULL", 4),
                contextlib.redirect_stdout(log),
            ):
                run.main(["--domain", "quadruped", "--skip-rq2b", "--skip-view-a", "--device", "cpu", "--out-dir", str(out)])

            for name in ("linear_probe.csv", "view_b_gradients.csv", "rq1_summary.csv", "rq2a_reach.csv"):
                self.assertEqual(set(pd.read_csv(out / name)["task"]), set(QUAD.tasks), name)
            self.assertTrue({f"g_{s}" for s in QUAD.sensors} <= set(pd.read_csv(out / "view_b_gradients.csv").columns))
            skipped = {"verdict": "skipped", "eligible_tasks": [], "passing_tasks": []}
            for name in ("verdicts_rq2.json", "verdicts.json"):
                self.assertEqual(json.loads((out / name).read_text())["rq2b"], skipped, name)
            self.assertIsNone(json.loads((out / "verdicts.json").read_text())["stage_b_gate"]["proceed_to_stage_b"])
            self.assertNotIn("RQ2B eligible", log.getvalue())
            notes = pd.read_csv(out / "rq2a_dispersion_summary.csv").query("method == @C.FROZEN")["note"]
            self.assertTrue(notes.str.startswith("latents differ").all())
            self.assertEqual(sorted(p.name for p in (out / "figures").iterdir()), ["quadruped_rq1_pareto.png", "quadruped_view_b.png"])
            one_task = root / "one.png"
            probe, null = pd.read_csv(out / "linear_probe.csv"), pd.read_csv(out / "null_linear.csv")
            plots.plot_rq1_pareto(probe, null, {t: 100.0 for t in QUAD.tasks}, one_task, tasks=("stand",))
            self.assertEqual(png_width(out / "figures" / "quadruped_rq1_pareto.png"), 4 * png_width(one_task))
            plots.plot_view_b(pd.read_csv(out / "view_b_gradients.csv"), ("stand",), one_task, view_b_pairs=QUAD.view_b_pairs)
            self.assertEqual(png_width(out / "figures" / "quadruped_view_b.png"), 4 * png_width(one_task))
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual((manifest["domain"], manifest["skip_rq2b"], manifest["skip_view_a"], manifest["latents_dir"]), ("quadruped", True, True, str(root)))
            self.assertEqual(manifest["checkpoints"]["soft_fb"]["expected_sha256"], QUAD.soft_fb_sha256)

    def build(self, out: Path, spec: C.DomainSpec, regenerate=lambda s: quadruped_reference()):
        with mock.patch.object(R, "regenerate_reference", regenerate):
            return run.build_context(out, True, torch.device("cpu"), spec.tasks, spec)

    def test_an_out_dir_is_bound_to_the_inputs_of_its_cached_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp), Path(tmp) / "out"
            spec = self.write_inputs(root)
            self.build(out, spec)
            self.build(out, spec)
            for key, value in (("domain", "walker"), ("fb_ckpt", root / "other.pt"), ("soft_fb_ckpt", root / "other.pt"), ("rnd_dataset", root / "other.npz")):
                with self.assertRaisesRegex(ValueError, rf"{key}.*--out-dir"):
                    self.build(out, replace(spec, **{key: value}))

    def test_an_out_dir_is_bound_to_the_inputs_of_its_manifest(self):
        def no_work(spec):
            raise AssertionError("must reject before regenerating the reference")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = self.write_inputs(root)
            recorded = {"domain": "quadruped", "rnd_dataset": str(spec.rnd_dataset), "checkpoints": {"fb": {"path": str(spec.fb_ckpt)}, "soft_fb": {"path": str(spec.soft_fb_ckpt)}}}
            (root / "manifest.json").write_text(json.dumps(recorded))
            for key, value, named in (("domain", "walker", "domain"), ("fb_ckpt", root / "other.pt", "fb_ckpt"), ("soft_fb_ckpt", root / "other.pt", "soft_fb_ckpt"), ("rnd_dataset", root / "other.npz", "rnd_dataset")):
                with self.assertRaisesRegex(ValueError, rf"{named}.*--out-dir"):
                    self.build(root, replace(spec, **{key: value}), no_work)

    def test_held_out_seeds_select_the_baseline_and_bind_the_out_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp), Path(tmp) / "out"
            spec = self.write_inputs(root)
            default = self.build(out, spec)
            self.assertEqual(default.baseline_j(C.FROZEN, "stand").shape, (C.N_LATENTS, 10))
            with self.assertRaisesRegex(ValueError, "env_seeds.*--out-dir"):
                run.build_context(out, True, torch.device("cpu"), spec.tasks, spec, (25, 26))
            with self.assertRaisesRegex(ValueError, r"env seeds \[45, 46\].*--latents-dir"):
                with mock.patch.object(R, "regenerate_reference", lambda s: quadruped_reference()):
                    run.build_context(root / "out45", True, torch.device("cpu"), spec.tasks, spec, (45, 46))
        args = run.build_parser().parse_args(["--eval-seeds-start", "45", "--num-eval-seeds", "20"])
        self.assertEqual((args.eval_seeds_start, args.num_eval_seeds), (45, 20))
        out_json = io.StringIO()
        with contextlib.redirect_stdout(out_json):
            run.main(["--dry-run", "--eval-seeds-start", "45", "--num-eval-seeds", "20"])
        plan = json.loads(out_json.getvalue())
        self.assertEqual(plan["env_seeds"], list(range(45, 65)))
        self.assertEqual(plan["planned_episodes"]["rq2a_learned_mf"], 4 * len(C.TARGETS) * C.N_LATENTS * 20)

    def test_manifest_never_keeps_the_path_of_another_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = self.write_inputs(root)
            stale = {name: {"path": f"/stale/{name}.pt", "sha256": "stale"} for name in ("fb", "soft_fb")}
            (root / "manifest.json").write_text(json.dumps({"checkpoints": stale}))
            ctx = SimpleNamespace(out=root, spec=spec, tasks=(), learned={}, device=torch.device("cpu"), reference_check={}, eval_seeds=C.EVAL_SEEDS)
            run.write_manifest(ctx, SimpleNamespace(skip_rq2b=True, skip_view_a=True, stage="all"), [])
            written = json.loads((root / "manifest.json").read_text())["checkpoints"]
            self.assertEqual((written["fb"]["path"], written["fb"]["sha256"]), (str(spec.fb_ckpt), sha256(spec.fb_ckpt)))
            self.assertEqual((written["soft_fb"]["path"], written["soft_fb"]["sha256"]), (str(spec.soft_fb_ckpt), sha256(spec.soft_fb_ckpt)))


if __name__ == "__main__":
    unittest.main()
