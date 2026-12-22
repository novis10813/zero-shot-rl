"""Priority 1 IF-THEN tables and rule editing on synthetic ANFIS checkpoints (no artifacts needed)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from zero_shot_rl.analysis.anfis_p1 import config as C
from zero_shot_rl.analysis.anfis_p1 import align_o1, if_then, run_editing, run_rollouts, selection_criterion
from zero_shot_rl.analysis.anfis_p1.common import publish_text
from zero_shot_rl.analysis.anfis_semantic_viz.guard import find_rnd_references
from zero_shot_rl.inference.episodes import load_episode
from zero_shot_rl.latent.anfis import ANFIS

WALKER = C.DOMAINS["walker"]


def _model(seed: int = 0):
    torch.manual_seed(seed)
    model = ANFIS(
        [{"name": n, "num_terms": m} for n, m in zip(WALKER.sensor_names, (3, 3, 2, 2))],
        normalize_inputs=True, temperature=2.0,
    )
    x = _states(400, seed)
    model.init_from_data(torch.as_tensor(x))
    with torch.no_grad():
        model.consequent.weight.uniform_(-1, 1)
        model.consequent.bias.uniform_(-1, 1)
    return model.eval()


def _states(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lo, hi = np.array([0.2, -1.0, -1.0, -8.0]), np.array([1.4, 1.0, 3.0, 12.0])
    return (lo + (hi - lo) * rng.random((n, 4))).astype(np.float32)


class _Agent:
    """Deterministic stand-in for FB: the action depends on the latent, so edits change the rollout."""

    class FB:
        @staticmethod
        def backward_representation(obs):
            return obs[:, :8]

    def actor(self, obs, z, std, sample=False):
        return torch.tanh(z[:, :6]).expand(len(obs), -1), None


class IfThenTest(unittest.TestCase):
    def test_centered_then_is_the_rule_output(self):
        model = _model().double()
        x = _states(500, 1).astype(np.float64)
        slope, intercept = if_then.physical_consequent(model)
        x_bar = x[: model.num_rules]
        with torch.no_grad():
            f = model.consequent(model.normalize(torch.as_tensor(x)))[..., 0].numpy()
        for k in range(model.num_rules):
            r_bar = slope[k] @ x_bar[k] + intercept[k]
            np.testing.assert_allclose(r_bar + (x - x_bar[k]) @ slope[k], f[:, k], rtol=0, atol=1e-12)

    def test_analysis_reconstructs_the_model_and_weights_the_interval(self):
        a = if_then.analyse(_model(), _states(800, 2), np.random.default_rng(0).normal(size=(800, 8)), WALKER)
        self.assertLess(a.recon_error, C.RECON_GATE_TABLE)
        for r in a.rules:
            self.assertTrue((r.q10 <= r.q90).all())
        np.testing.assert_array_equal(
            if_then.weighted_quantile(np.array([3.0, 1.0, 2.0]), np.array([0.0, 1.0, 9.0]), (0.05, 0.5)), [1.0, 2.0])

    def test_labels_come_from_fixed_physical_bins(self):
        expected = {
            ("walker", "torso_height"): {0.49: "fallen", 0.5: "crouched", 0.99: "crouched", 1.0: "standing"},
            ("walker", "torso_upright"): {-0.01: "inverted", 0.0: "tilted", 0.7: "upright"},
            ("walker", "horizontal_velocity"): {-0.21: "backward", -0.2: "slow", 0.5: "walk", 2.0: "fast"},
            ("walker", "angmomentum"): {-3.1: "back_spin", -3.0: "neutral", 3.0: "neutral", 3.1: "fwd_spin"},
            ("point_mass_maze", "pos_x"): {-0.06: "left", -0.05: "center", 0.05: "center", 0.06: "right"},
            ("point_mass_maze", "pos_y"): {-0.06: "bottom", 0.0: "middle", 0.06: "top"},
            ("point_mass_maze", "vel_y"): {-0.06: "neg", 0.05: "still", 0.06: "pos"},
        }
        for (domain, name), cases in expected.items():
            sensor = next(s for s in C.DOMAINS[domain].sensors if s.name == name)
            for value, label in cases.items():
                self.assertEqual(sensor.bins.label(value), label, (name, value))

    def test_if_omits_a_sensor_whose_interval_covers_80_percent_of_the_range(self):
        model = _model()
        with torch.no_grad():
            model.memberships[3].set_params(torch.zeros(2), torch.full((2,), 100.0))  # angmomentum never discriminates
            model.memberships[0].set_params(torch.tensor([-1.5, 0.0, 1.5]), torch.full((3,), 0.1))
        a = if_then.analyse(model, _states(2000, 3), np.ones((2000, 4)), WALKER)
        span = a.state_range[1] - a.state_range[0]
        for r in a.rules:
            np.testing.assert_array_equal(r.in_if, (r.q90 - r.q10) < 0.8 * span)
        narrow = [r for r in a.top() if r.in_if[0]]
        self.assertTrue(narrow)
        self.assertTrue(all(not r.in_if[3] and "angmomentum" not in if_then.if_text(r, WALKER) for r in a.rules))

    def test_representative_is_the_median_iqm_seed(self):
        self.assertEqual(if_then.representative_seed({1000: 5.0, 1010: 1.0, 1020: 9.0}), 1000)
        self.assertEqual(if_then.representative_seed({1000: 1.0, 1010: 2.0, 1020: 3.0, 1030: 4.0}), 1010)


class EditingTest(unittest.TestCase):
    def test_random_masks_are_deterministic_and_matched_in_count(self):
        active = [0, 2, 3, 5, 7, 11, 13]
        first = run_editing.random_subsets(active, 3, 1010)
        self.assertEqual(first, run_editing.random_subsets(active, 3, 1010))
        self.assertNotEqual(first, run_editing.random_subsets(active, 3, 1020))
        self.assertEqual(len(first), 5)
        for subset in first:
            self.assertEqual(len(set(subset)), 3)
            self.assertLessEqual(set(subset), set(active))

    def test_edits_reconstruct_and_mask_the_predicate(self):
        x = torch.as_tensor(_states(1000, 4))
        b = torch.as_tensor(np.random.default_rng(1).normal(size=(1000, 8)), dtype=torch.float32)
        model = _model()
        edits = run_editing.build_edits(model, x, b, WALKER, "walk", 1000)
        self.assertLess(edits.recon_error, C.RECON_GATE_DICT)
        self.assertEqual({k: len(v) for k, v in edits.variants.items()},
                         {"full": 1, "channel_zero": 1, "rule_zero": 1, "rule_neg": 1, "random_rule_mask": 5})
        self.assertEqual(edits.selected, align_o1.masked_rules(model.float(), x, b, WALKER, "walk"))
        self.assertTrue(all(len(s) == len(edits.selected) for s in edits.subsets))

    def test_maze_fallback_predicate_applies_only_when_empty(self):
        maze = C.DOMAINS["point_mass_maze"]
        x_bar = torch.tensor([[-0.1, -0.1], [-0.2, 0.1]])
        active = torch.tensor([True, True])
        task = maze.tasks["reach_bottom_right"]
        self.assertFalse(run_editing.predicate_mask(x_bar, active, maze, task.predicate).any())
        self.assertEqual(run_editing.predicate_mask(x_bar, active, maze, task.fallback).tolist(), [True, False])

    def test_confirmation_counts_seeds_beating_the_random_median(self):
        rows = []
        for seed in range(10):
            values = {"rule_zero": [1.0 if seed < 7 else -1.0], "random_rule_mask": [-5.0, 0.0, 0.0, 9.0, 9.0]}
            for arm, subsets in values.items():
                rows += [{"task": "walk", "ft_seed": seed, "arm": arm, "subset": i, "suppression": v,
                          "return_drop_after": 0.0, "height_after": 1.0, "upright_after": 0.9}
                         for i, v in enumerate(subsets)]
        (row,) = run_editing.confirmation(rows, WALKER)
        self.assertEqual((row["rule_zero_wins"], row["confirmed"]), (7, True))


class SelectionTest(unittest.TestCase):
    def test_coverage_is_the_win_share_of_the_broadest_term(self):
        model = _model()
        with torch.no_grad():
            model.set_input_stats(torch.zeros(4), torch.ones(4))
            model.memberships[2].set_params(torch.tensor([0.0, 1.0]), torch.tensor([3.0, 0.2]))
        x = np.tile(np.array([1.0, 0.5, 0.0, 0.0], dtype=np.float32), (100, 1))
        x[:30, 2] = 1.0
        c_max, max_win = selection_criterion.coverage(model, x, 2)
        self.assertAlmostEqual(c_max, 0.7)
        self.assertAlmostEqual(max_win, 0.7)

    def test_coupling_is_the_off_target_variance_share(self):
        model = _model()
        x = _states(600, 5)
        with torch.no_grad():
            model.consequent.weight.zero_()
            model.consequent.weight[:, 0, 0] = 1.0
        masked = list(range(model.num_rules))
        self.assertAlmostEqual(selection_criterion.cross_coupling(model, x, masked, [0]), 0.0)
        self.assertAlmostEqual(selection_criterion.cross_coupling(model, x, masked, [2]), 1.0)
        self.assertTrue(np.isnan(selection_criterion.cross_coupling(model, x, [], [0])))

    def test_verdict_needs_the_sign_to_hold_within_every_task(self):
        def rows(offsets, slopes):
            return [{"task": t, "c_max": o + i, "h_cross": 0.0, "delta_edit": o + s * i}
                    for t, o, s in zip("ab", offsets, slopes) for i in range(10)]

        self.assertTrue(selection_criterion.correlations(rows((0, 100), (1, 1)))[1]["c_max"])
        self.assertFalse(selection_criterion.correlations(rows((0, 100), (1, -1)))[1]["c_max"])


class PipelineTest(unittest.TestCase):
    """Rollout states, tables and editing on a few real walker steps with a stand-in policy."""

    def test_rollout_to_tables_and_editing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            model = _model()
            ckpt = tmp / "walk_best.pt"
            model.save(ckpt, z=torch.linspace(-1, 1, 8), best_iqm=1.0)
            path = tmp / "walk_ft1000.npz"
            reward = lambda p: float(p.torso_height())  # noqa: E731
            run_rollouts.collect(_Agent(), WALKER, "walk", 1000, reward, path, env_seeds=(25, 26), steps=12, ckpt=ckpt)
            arrays, manifest = load_episode(path)
            self.assertEqual(arrays["sensors"].shape, (2, 12, 4))
            self.assertEqual(manifest["ft_seed"], 1000)

            sensors = arrays["sensors"].reshape(-1, 4)
            a = if_then.analyse(model, sensors, arrays["obs_next"].reshape(24, -1)[:, :8], WALKER)
            files = if_then.report(WALKER, {"walk": {1000: a, 1010: a}}, {"walk": {1000: 1.0, 1010: 2.0}})
            self.assertIn("representative seed ft1000", files["main_tables.md"])
            self.assertEqual(len(files["all_rules.csv"].splitlines()), 1 + 2 * model.num_rules)

            x = torch.as_tensor(_states(500, 6))
            b = torch.as_tensor(np.random.default_rng(2).normal(size=(500, 8)), dtype=torch.float32)
            edits = run_editing.build_edits(model, x, b, WALKER, "walk", 1000)
            protocol = run_editing.Protocol(env_seeds=(25, 26), steps=8, switch=4, before=(2, 4), after=(5, 8), draws=2)
            rows = run_editing.edit_cell(_Agent(), WALKER, "walk", 1000, edits, reward, protocol)
            self.assertEqual(len(rows), 4 + 5)
            full = next(r for r in rows if r["arm"] == "full")
            self.assertEqual(full["return_drop_after"], 0.0)
            self.assertEqual({r["target_before"] for r in rows}, {full["target_before"]}, "arms share the pre-switch states")

            run_editing.write_summary(tmp, WALKER, [
                {**r, "task": t, "ft_seed": s} for t in WALKER.tasks for s in (1000, 1010) for r in rows])
            self.assertIn("random_rule_mask", (tmp / "summary.md").read_text())


class PublicationTest(unittest.TestCase):
    def test_publish_never_replaces_different_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.md"
            publish_text(path, "one")
            publish_text(path, "one")
            with self.assertRaises(FileExistsError):
                publish_text(path, "two")

    def test_task11_modules_read_no_rnd_data(self):
        package = Path(if_then.__file__).parent
        self.assertEqual(find_rnd_references([package / f"{m}.py" for m in ("config", "common", "if_then", "run_rollouts")]), [])


if __name__ == "__main__":
    unittest.main()
