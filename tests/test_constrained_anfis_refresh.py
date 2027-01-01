"""Refreshing the three ANFIS report suites with the constrained_t3 checkpoints (synthetic, CPU, no env rollouts)."""

import argparse
import csv
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import torch
import yaml

from zero_shot_rl.agents.fb.agent import FB
from zero_shot_rl.analysis import latent_z_stability as lzs
from zero_shot_rl.analysis.anfis_p1 import config as P1
from zero_shot_rl.analysis.anfis_p1 import if_then, run_editing, run_rollouts
from zero_shot_rl.analysis.anfis_safety_v2 import run_stage_a as v2
from zero_shot_rl.analysis.posthoc_anfis_projection import config as PH
from zero_shot_rl.analysis.posthoc_anfis_projection import reference as R
from zero_shot_rl.analysis.posthoc_anfis_projection import run_stage_a as posthoc
from zero_shot_rl.analysis.posthoc_anfis_projection import solvers as S
from zero_shot_rl.envs.sensors import SENSOR_REGISTRY
from zero_shot_rl.latent import bls
from zero_shot_rl.latent.anfis import ANFIS, ConstrainedGaussianMembership, get_consequent_theta, set_consequent_theta

REPO = Path(__file__).resolve().parents[1]
MANIFESTS = REPO / "configs" / "latent-z-stability" / "manifests" / "constrained_anfis_t3"
STAGE3 = REPO / "configs" / "anfis-mf-constraints" / "stage3"
ANFIS_METHOD = "ANFIS (sep-CMA-ES)"


def constrained_model(spec: PH.DomainSpec, sensors: torch.Tensor, seed: int = 0) -> ANFIS:
    model = ANFIS(**spec.anfis_config())
    model.init_from_data(sensors.float())
    generator = torch.Generator().manual_seed(seed)
    set_consequent_theta(model, torch.randn(spec.n_params, generator=generator))
    return model.eval()


def gaussian_states(n: int, dim: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((n, dim)).astype(np.float32)


def read_rows(directory: Path) -> list:
    with open(directory / "eval_episodes.csv", newline="", encoding="utf-8") as f:
        return sorted(csv.DictReader(f), key=lambda r: tuple(r.values()))


class SyntheticEvalCase(unittest.TestCase):
    """Runs ``latent_z_stability --mode eval`` with fake backbones, data and rollouts."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("fb.pt", "soft.pt"):
            (self.root / name).write_bytes(name.encode())
        self.loaded = []
        self.batch_sizes = []

    def _manifest(self, name: str, methods: dict, seeds=(1000, 1010)) -> Path:
        entries = []
        for method, value in methods.items():
            for seed in seeds:
                pt = self.root / f"{name}_{method[:3]}_{seed}.pt"
                torch.save({"meta": {"z": torch.full((4,), value + seed / 1e4)}}, pt)
                entries.append({"method": method, "run_id": f"ft{seed}", "task": "stand", "source_type": "pt", "source_path": str(pt)})
        path = self.root / f"{name}.json"
        path.write_text(json.dumps(entries))
        return path

    def _eval(self, out: Path, manifest: Path, *extra: str) -> None:
        def load_agent(path, device):
            self.loaded.append(Path(path).name)
            agent = mock.MagicMock(spec=FB)
            agent.FB = SimpleNamespace(backward_representation=lambda obs: obs[:, :4])
            return agent

        config = {
            "fb_checkpoint": str(self.root / "fb.pt"), "softfb_checkpoint": str(self.root / "soft.pt"),
            "dataset_path": str(self.root / "unused.npz"), "tasks": ("stand",), "manifests": (),
        }
        def evaluate_zs(agent, zs, seeds, reward_fn, **kw):
            self.batch_sizes.append(len(zs))
            return np.tile(zs[:, :1].numpy() * 100, (1, len(seeds)))

        rng = np.random.default_rng(0)
        obs, rewards = rng.standard_normal((200, 4)).astype(np.float32), rng.random((200, 1)).astype(np.float32)
        with mock.patch.dict(lzs.DOMAIN_CONFIGS, {"walker": config}), \
                mock.patch.object(lzs, "_load_domain_dataset_once", return_value=(obs, obs, SimpleNamespace(reward_functions={"stand": None}))), \
                mock.patch.object(lzs, "_sample_reference_subset_from_pool", return_value=(obs, {"stand": rewards})), \
                mock.patch("zero_shot_rl.agents.base.load_agent", load_agent), \
                mock.patch("zero_shot_rl.adapt.common.evaluate_zs", evaluate_zs):
            lzs.main(["--mode", "eval", "--domains", "walker", "--device", "cpu", "--ref-seeds", "0", "1",
                      "--num-eval-seeds", "3", "--out-dir", str(out), "--manifest-overrides", f"walker={manifest}", *extra])


class EvalThenReplaceTest(SyntheticEvalCase):
    """``--mode eval --methods ... --manifest-overrides`` spliced into a full eval by ``--mode replace``."""

    def test_only_the_evaluated_method_changes(self):
        base, shard, merged = self.root / "base", self.root / "shard", self.root / "merged"
        self._eval(base, self._manifest("old", {ANFIS_METHOD: 1.0, "CMA-ES (z)": 2.0}))
        self.loaded.clear()
        # the new manifest also lists CMA-ES, which --methods must drop
        self._eval(shard, self._manifest("new", {ANFIS_METHOD: 5.0, "CMA-ES (z)": 9.0}), "--methods", ANFIS_METHOD)
        self.assertEqual(self.loaded, ["fb.pt"])
        self.assertEqual({r["method"] for r in read_rows(shard)}, {ANFIS_METHOD})

        lzs.main(["--mode", "replace", "--base-dir", str(base), "--override-dir", str(shard), "--out-dir", str(merged)])

        before, after, new = read_rows(base), read_rows(merged), read_rows(shard)
        others = lambda rows: [r for r in rows if r["method"] != ANFIS_METHOD]  # noqa: E731
        self.assertEqual(others(after), others(before))
        self.assertEqual({r["method"] for r in others(after)}, {"Frozen FB (z_r)", "BLS", "CMA-ES (z)", "Soft FB (z_r)"})
        self.assertEqual([r for r in after if r["method"] == ANFIS_METHOD], new)
        self.assertEqual(len(after), len(before))

        old_latents, new_latents, out_latents = (lzs.load_latents_bundle(d) for d in (base, shard, merged))
        self.assertEqual(set(out_latents), set(old_latents))
        for key, z in out_latents.items():
            np.testing.assert_array_equal(z, new_latents[key] if key[2] == ANFIS_METHOD else old_latents[key])

        corr = {d: json.loads((d / "implied_rewards_corr.json").read_text()) for d in (base, shard, merged)}
        self.assertEqual(corr[merged], {**corr[base], **corr[shard]})
        meta = json.loads((merged / "metadata.json").read_text())
        self.assertEqual(meta["replaced"], {ANFIS_METHOD: ["walker"]})
        self.assertEqual(meta["base_dir"], str(base.resolve()))
        self.assertEqual((meta["n_episode_rows"], meta["n_latents"], meta["n_implied_corr_entries"]),
                         (len(before), len(old_latents), len(corr[base])))

        with self.assertRaises(FileExistsError):
            lzs.main(["--mode", "replace", "--base-dir", str(base), "--override-dir", str(shard), "--out-dir", str(merged)])

    def test_a_partial_shard_is_refused(self):
        base, shard = self.root / "base", self.root / "shard"
        self._eval(base, self._manifest("old", {ANFIS_METHOD: 1.0}))
        self._eval(shard, self._manifest("half", {ANFIS_METHOD: 5.0}, seeds=(1000,)), "--methods", ANFIS_METHOD)
        with self.assertRaisesRegex(ValueError, "differ from base"):
            lzs.main(["--mode", "replace", "--base-dir", str(base), "--override-dir", str(shard), "--out-dir", str(self.root / "out")])
        self.assertFalse((self.root / "out").exists())


class Step0BestGuardTest(SyntheticEvalCase):
    """A ``*_best.pt`` holding the untrained latent is refused before anything is rolled out."""

    Z_R = torch.tensor([1.0, -1.0, 1.0, -1.0])

    def _checkpoints(self, name: str, cases: dict) -> Path:
        """cases: latent_id -> (file suffix, z, extra meta, table6 scores by step or None)"""
        entries = []
        for latent_id, (suffix, z, meta, table6) in cases.items():
            run = self.root / f"{name}_{latent_id}"
            pt = run / "models" / f"stand_{suffix}.pt"
            pt.parent.mkdir(parents=True)
            torch.save({"meta": {"z": z, "z_r": self.Z_R, **meta}}, pt)
            if table6 is not None:
                (run / "table6.csv").write_text("step,stand\n" + "".join(f"{s},{v:.6f}\n" for s, v in table6.items()))
            entries.append({"method": "CMA-ES (z)", "run_id": latent_id, "task": "stand", "source_type": "pt",
                            "source_path": str(pt), "selected_step": 0})
        path = self.root / f"{name}.json"
        path.write_text(json.dumps(entries))
        return path

    def _fallback_manifest(self) -> Path:
        trained = self.Z_R + 0.5
        return self._checkpoints("step0", {
            "ft1000": ("best", self.Z_R + 1e-7, {}, None),
            "ft1010": ("best", trained, {"best_step": 0}, None),
            # legacy checkpoint without best_step whose score only step 0 reached
            "ft1020": ("best", trained, {"best_iqm": 900.0}, {0: 900.0, 40000: 500.0}),
            # legacy tie (zero-reward task): the manifest says step 0, the latent is a trained one
            "ft1030": ("best", trained, {"best_iqm": 0.0}, {0: 0.0, 40000: 0.0}),
            "ft1040": ("final", self.Z_R, {}, None),
        })

    def test_default_lists_every_offender_and_rolls_nothing_out(self):
        out = self.root / "out"
        with self.assertRaises(ValueError) as caught:
            self._eval(out, self._fallback_manifest())
        message = str(caught.exception)
        for latent_id in ("ft1000", "ft1010", "ft1020"):
            self.assertIn(f"step0_{latent_id}/models/stand_best.pt", message)
        for latent_id in ("ft1030", "ft1040"):
            self.assertNotIn(latent_id, message)
        self.assertIn("walker | CMA-ES (z) | stand", message)
        self.assertEqual(self.loaded, [])
        self.assertFalse(out.exists())

    def test_opt_in_evaluates_and_records_the_fallbacks_through_replace(self):
        base, shard, merged = self.root / "base", self.root / "shard", self.root / "merged"
        manifest = self._fallback_manifest()
        self._eval(base, manifest, "--allow-step0-best")
        recorded = json.loads((base / "metadata.json").read_text())["step0_best_fallbacks"]
        self.assertEqual(recorded["count"], 3)
        self.assertEqual([e["latent_id"] for e in recorded["entries"]], ["ft1000", "ft1010", "ft1020"])

        clean = {i: ("best", self.Z_R + 0.5, {"best_step": 40000}, None) for i in ("ft1000", "ft1010", "ft1020", "ft1030", "ft1040")}
        self._eval(shard, self._checkpoints("clean", clean), "--methods", "CMA-ES (z)")
        self.assertEqual(json.loads((shard / "metadata.json").read_text())["step0_best_fallbacks"]["count"], 0)
        lzs.main(["--mode", "merge", "--in-dirs", str(base), "--out-dir", str(merged)])
        self.assertEqual(json.loads((merged / "metadata.json").read_text())["step0_best_fallbacks"], recorded)
        replaced = self.root / "replaced"
        lzs.main(["--mode", "replace", "--base-dir", str(merged), "--override-dir", str(shard), "--out-dir", str(replaced)])
        self.assertEqual(json.loads((replaced / "metadata.json").read_text())["step0_best_fallbacks"]["count"], 0)


    def test_a_source_without_the_record_leaves_the_count_unknown(self):
        legacy, checked = self.root / "legacy", self.root / "checked"
        manifest = self._fallback_manifest()
        self._eval(legacy, manifest, "--allow-step0-best")
        self._eval(checked, manifest, "--allow-step0-best")
        meta = json.loads((legacy / "metadata.json").read_text())
        del meta["step0_best_fallbacks"]
        (legacy / "metadata.json").write_text(json.dumps(meta))
        known = json.loads((checked / "metadata.json").read_text())["step0_best_fallbacks"]["entries"]

        def record(out: Path) -> dict:
            return json.loads((out / "metadata.json").read_text())["step0_best_fallbacks"]

        def unknown(entries: list) -> dict:
            return {"count": None, "status": "unknown_in_legacy_source", "entries": entries}

        merged = self.root / "merged"
        lzs.main(["--mode", "merge", "--in-dirs", str(legacy), "--out-dir", str(merged)])
        self.assertEqual(record(merged), unknown([]))
        mixed = self.root / "mixed"
        lzs.main(["--mode", "merge", "--in-dirs", str(merged), str(checked), "--out-dir", str(mixed)])
        self.assertEqual(record(mixed), unknown(known))
        for name, base, override, entries in (("legacy_base", legacy, checked, known),
                                              ("legacy_override", checked, legacy, [])):
            out = self.root / name
            lzs.main(["--mode", "replace", "--base-dir", str(base), "--override-dir", str(override), "--out-dir", str(out)])
            self.assertEqual(record(out), unknown(entries), name)


class BackboneAndBlsConfigTest(SyntheticEvalCase):
    """``--bls-config`` / ``--softfb-config`` reach the solver and the loader and are recorded."""

    TUNED = {"target_cos": 0.99, "lr": 0.003, "top_frac": 0.2, "steps": 7}

    def _json(self, name: str, payload: dict) -> str:
        path = self.root / name
        path.write_text(json.dumps(payload))
        return str(path)

    def _eval_recording_bls(self, out: Path, *extra: str) -> list:
        calls = []
        real = bls.bls_infer_z

        def recording(**kwargs):
            calls.append({k: kwargs[k] for k in self.TUNED})
            return real(**kwargs)

        with mock.patch.object(bls, "bls_infer_z", recording):
            self._eval(out, self._manifest(out.name, {ANFIS_METHOD: 1.0}), *extra)
        return calls

    def test_configs_replace_the_defaults_and_soft_fb_keeps_batch_one(self):
        (self.root / "s2.pt").write_bytes(b"s2")
        bls_config = self._json("bls.json", {"walker": {"stand": self.TUNED}})
        softfb_config = self._json("softfb.json", {"walker": str(self.root / "s2.pt")})
        calls = self._eval_recording_bls(self.root / "out", "--bls-config", bls_config, "--softfb-config", softfb_config)

        self.assertEqual(calls, [self.TUNED, self.TUNED])  # one per ref seed
        self.assertEqual(self.loaded, ["fb.pt", "s2.pt"])
        self.assertEqual(set(self.batch_sizes), {1})
        meta = json.loads((self.root / "out" / "metadata.json").read_text())
        self.assertEqual(meta["bls_config"]["params"], {"walker": {"stand": self.TUNED}})
        self.assertEqual(meta["softfb_config"]["checkpoints"], {"walker": str(self.root / "s2.pt")})
        self.assertIn(str(self.root / "s2.pt"), meta["checkpoint_sha256"])

    def test_without_configs_the_defaults_apply(self):
        calls = self._eval_recording_bls(self.root / "out")
        self.assertEqual(calls[0], {"target_cos": 0.95, "lr": 0.03, "top_frac": 0.05, "steps": 500})
        self.assertEqual(self.loaded, ["fb.pt", "soft.pt"])
        meta = json.loads((self.root / "out" / "metadata.json").read_text())
        self.assertEqual((meta["bls_config"], meta["softfb_config"]), (None, None))

    def test_partial_configs_are_refused_before_any_output(self):
        manifest = self._manifest("m", {ANFIS_METHOD: 1.0})
        bad = {
            "--bls-config": [{"walker": {}}, {"walker": {"stand": {"lr": 0.1}}}, {"ant": {}}],
            "--softfb-config": [{}, {"walker": "a.pt", "ant": "b.pt"}],
        }
        for flag, payloads in bad.items():
            for payload in payloads:
                with self.subTest(flag=flag, payload=payload), self.assertRaises(ValueError):
                    self._eval(self.root / "out", manifest, flag, self._json("bad.json", payload))
        self.assertFalse((self.root / "out").exists())

    def test_resume_refuses_another_config(self):
        bls_config = self._json("bls.json", {"walker": {"stand": self.TUNED}})
        manifest = self._manifest("m", {ANFIS_METHOD: 1.0})
        self._eval(self.root / "out", manifest, "--bls-config", bls_config)
        with self.assertRaises(ValueError):
            self._eval(self.root / "out", manifest, "--resume")
        self._eval(self.root / "out", manifest, "--bls-config", bls_config, "--resume")

    def test_tracked_s2_configs_cover_the_tuned_domains_and_all_backbones(self):
        configs = REPO / "configs" / "latent-z-stability"
        tuned = lzs.load_bls_config(configs / "bls_tuned_s2.json")
        self.assertEqual(set(tuned), {"walker", "quadruped"})
        self.assertEqual(tuned["walker"]["flip"], {"target_cos": 0.995, "lr": 0.003, "top_frac": 0.2, "steps": 500})
        self.assertEqual(tuned["quadruped"]["jump"], {"target_cos": 0.98, "lr": 0.03, "top_frac": 0.05, "steps": 500})
        ckpts = lzs.load_softfb_config(configs / "softfb_s2_checkpoints.json", tuple(lzs.DOMAIN_CONFIGS), REPO)
        self.assertEqual({d: p.name for d, p in ckpts.items()},
                         {"walker": "900000.pt", "quadruped": "300000.pt", "point_mass_maze": "820000.pt"})


class CustomMethodLabelTest(SyntheticEvalCase):
    ARM = "bounded_3232 (best)"

    def test_manifest_labels_are_evaluated_without_methods(self):
        out = self.root / "out"
        self._eval(out, self._manifest("m", {self.ARM: 1.0, "LoLA": 2.0}))
        self.assertEqual({r["method"] for r in read_rows(out)},
                         {"Frozen FB (z_r)", "BLS", "Soft FB (z_r)", "LoLA (z)", self.ARM})

    def test_methods_selects_a_manifest_label_and_rejects_a_typo(self):
        manifest = self._manifest("m", {self.ARM: 1.0, "LoLA": 2.0})
        self._eval(self.root / "out", manifest, "--methods", self.ARM)
        self.assertEqual({r["method"] for r in read_rows(self.root / "out")}, {self.ARM})
        with self.assertRaises(ValueError):
            self._eval(self.root / "typo", manifest, "--methods", "bounded_3232 (bset)")


class ManifestTest(unittest.TestCase):
    def test_each_domain_lists_40_benchmark_anfis_checkpoints(self):
        conditions = {"walker": "walker_4d_t3", "quadruped": "quadruped_3d_t3", "point_mass_maze": "maze_2d_t3"}
        for domain, condition in conditions.items():
            specs = lzs.load_online_manifest_specs(domain, manifest_paths=[MANIFESTS / f"{domain}_clean_fb.json"])
            tasks = lzs.DOMAIN_CONFIGS[domain]["tasks"]
            self.assertEqual({(sp.task, sp.latent_id) for sp in specs},
                             {(t, f"ft{s}") for t in tasks for s in range(1000, 1100, 10)})
            self.assertEqual(len(specs), 40)
            for sp in specs:
                self.assertEqual(sp.method, ANFIS_METHOD)
                self.assertEqual(sp.source_path.parts[-4:], (condition, sp.latent_id, "models", f"{sp.task}_best.pt"))
                self.assertGreater(sp.selected_step, 0)

    def test_each_domain_lists_40_final_rela_checkpoints(self):
        for domain in lzs.DOMAIN_CONFIGS:
            path = MANIFESTS.parent / "rela_final" / f"{domain}_clean_fb.json"
            specs = lzs.load_online_manifest_specs(domain, manifest_paths=[path])
            tasks = lzs.DOMAIN_CONFIGS[domain]["tasks"]
            self.assertEqual({(sp.task, sp.latent_id) for sp in specs},
                             {(t, f"ft{s}") for t in tasks for s in range(1000, 1100, 10)})
            self.assertEqual(len(specs), 40)
            for sp in specs:
                self.assertEqual(sp.method, "ReLA (z)")
                self.assertEqual(sp.source_path.name, f"{sp.task}_final.pt")
                self.assertEqual(sp.selected_step, 800000)

    @unittest.skipUnless(Path("/mnt/train-data-1-hdd/sam/zero-shot-rl/artifacts").exists(), "idlab1 artifacts only")
    def test_every_checkpoint_exists(self):
        for path in sorted(MANIFESTS.glob("*.json")):
            missing = [e["source_path"] for e in json.loads(path.read_text()) if not Path(e["source_path"]).is_file()]
            self.assertEqual(missing, [], path.name)


class CheckpointOptionTest(unittest.TestCase):
    def test_v2_default_seeds_follow_the_anfis_root(self):
        tasks = ("stand", "walk", "run", "flip")
        legacy = argparse.Namespace(anfis_root=None, anfis_seeds={})
        picked = {task: v2.anfis_checkpoint(legacy, task) for task in tasks}
        self.assertEqual({t: s for t, (s, _) in picked.items()}, {"stand": 1060, "walk": 1090, "run": 1010, "flip": 1000})
        for task, (seed, path) in picked.items():
            self.assertEqual(path.name, f"{task}_best.pt")
            self.assertIn(f"cmaes_anfis_walker_clean_ft{seed}", path.parts)

        given = argparse.Namespace(anfis_root=Path("/c"), anfis_seeds={})
        picked = {task: v2.anfis_checkpoint(given, task) for task in tasks}
        self.assertEqual({t: s for t, (s, _) in picked.items()}, {"stand": 1000, "walk": 1060, "run": 1070, "flip": 1090})
        for task, (seed, path) in picked.items():
            self.assertEqual(path, Path(f"/c/ft{seed}/models/{task}_best.pt"))

    def test_v2_and_p1_read_a_condition_directory(self):
        args = argparse.Namespace(anfis_root=Path("/c"), anfis_seeds=v2.parse_anfis_seeds("walk=1060,flip=1090"))
        self.assertEqual(v2.anfis_checkpoint(args, "walk"), (1060, Path("/c/ft1060/models/walk_best.pt")))
        self.assertEqual(P1.anfis_ckpt("walker", "walk", 1010, anfis_root=Path("/c")), Path("/c/ft1010/models/walk_best.pt"))
        for bad in ("jump=1000", "walk", "walk=x"):
            with self.assertRaises(argparse.ArgumentTypeError):
                v2.parse_anfis_seeds(bad)


class Maze2DTest(unittest.TestCase):
    def setUp(self):
        self.domain = P1.DOMAINS["point_mass_maze_2d"]
        rng = np.random.default_rng(0)
        self.sensors = (rng.random((600, 2)) * 0.5 - 0.25).astype(np.float32)
        self.backward = rng.standard_normal((600, 8)).astype(np.float32)
        torch.manual_seed(0)
        self.model = ANFIS(
            [{"name": n, "num_terms": 3, "membership": dict(PH.CONSTRAINED_GAUSSIAN)} for n in self.domain.sensor_names],
            normalize_inputs=True,
        )
        self.model.init_from_data(torch.as_tensor(self.sensors))
        with torch.no_grad():
            self.model.consequent.weight.uniform_(-1, 1)
            self.model.consequent.bias.uniform_(-1, 1)
        self.model.eval()

    def test_domain_is_the_maze_read_through_its_positions(self):
        maze = P1.DOMAINS["point_mass_maze"]
        self.assertEqual(self.domain.sensor_names, ("pos_x", "pos_y"))
        self.assertEqual(self.domain.gym_domain, "point_mass_maze")
        self.assertEqual(P1.DOMAINS["walker"].gym_domain, "walker")
        self.assertLessEqual(set(self.domain.sensor_names), set(SENSOR_REGISTRY[self.domain.gym_domain]))
        self.assertEqual((self.domain.tasks, self.domain.fb_ckpt, self.domain.fb_sha256), (maze.tasks, maze.fb_ckpt, maze.fb_sha256))
        self.assertEqual(self.domain.default_reference.name, "point_mass_maze_2d_reference_set.npz")

    def test_if_then_and_edits_on_a_constrained_2d_model(self):
        analysis = if_then.analyse(self.model, self.sensors, self.backward, self.domain)
        self.assertEqual(len(analysis.rules), 9)
        self.assertLess(analysis.recon_error, P1.RECON_GATE_TABLE)
        self.assertTrue(all(if_then.if_text(r, self.domain).startswith("IF ") for r in analysis.rules))

        edits = run_editing.build_edits(self.model, torch.as_tensor(self.sensors), torch.as_tensor(self.backward),
                                        self.domain, "reach_top_left", 1000)
        self.assertLess(edits.recon_error, P1.RECON_GATE_DICT)
        self.assertTrue(edits.selected)
        for k in edits.selected:
            x, y = analysis.rules[k].x_bar
            self.assertTrue(x < 0 < y, (k, x, y))

    def test_default_reference_is_the_position_columns_of_the_maze_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            four = Path(tmp) / "maze.npz"
            wide = gaussian_states(20, 4)
            np.savez(four, sensors=wide, backward=self.backward[:20], obs=wide)
            derived = Path(tmp) / "new" / "maze_2d.npz"
            patched = {
                "point_mass_maze": replace(P1.DOMAINS["point_mass_maze"], default_reference=four),
                "point_mass_maze_2d": replace(self.domain, default_reference=derived),
            }
            with mock.patch.dict(P1.DOMAINS, patched):
                for _ in range(2):
                    path = run_editing.default_reference(P1.DOMAINS["point_mass_maze_2d"])
                    sensors, backward = run_editing.load_reference(path, P1.DOMAINS["point_mass_maze_2d"])
            self.assertEqual(path, derived)
            np.testing.assert_array_equal(sensors.numpy(), wide[:, :2])
            np.testing.assert_array_equal(backward.numpy(), self.backward[:20])

    def test_environments_and_rewards_use_the_maze_name(self):
        edits = run_editing.build_edits(self.model, torch.as_tensor(self.sensors), torch.as_tensor(self.backward),
                                        self.domain, "reach_top_left", 1000)
        protocol = run_editing.Protocol(env_seeds=(25,), steps=4, switch=2, before=(0, 2), after=(2, 4), draws=1)
        seen = []

        def make_envs(domain, seeds):
            seen.append(domain)
            return []

        def rollout(agent, envs, z, reward_fn, probes, max_steps):
            self.assertIn("target_dist", probes)
            return SimpleNamespace(rewards=np.ones((1, max_steps)),
                                   probes={"sensors": np.zeros((1, max_steps, 2)), "target_dist": np.ones((1, max_steps))})

        with mock.patch.object(run_editing, "make_envs", make_envs), mock.patch.object(run_editing, "rollout", rollout):
            rows = run_editing.edit_cell(None, self.domain, "reach_top_left", 1000, edits, None, protocol)
        self.assertEqual(set(seen), {"point_mass_maze"})
        self.assertEqual({r["domain"] for r in rows}, {"point_mass_maze_2d"})

    def test_a_rollout_from_another_checkpoint_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt, other = Path(tmp) / "a.pt", Path(tmp) / "b.pt"
            self.model.save(ckpt, z=torch.ones(8), best_iqm=1.0)
            self.model.save(other, z=torch.zeros(8), best_iqm=1.0)
            path = if_then.rollout_path(Path(tmp), self.domain.name, "reach_top_left", 1000)
            seen = []

            def rollout_latent(agent, z, model, domain, sensor_names, reward_fn, env_seeds, steps):
                seen.append(domain)
                return {"sensors": np.zeros((1, 2, 2), np.float32), "obs_next": np.zeros((1, 2, 4), np.float32)}

            with mock.patch.object(run_rollouts, "rollout_latent", rollout_latent):
                run_rollouts.collect(None, self.domain, "reach_top_left", 1000, None, path, ckpt=ckpt)
            self.assertEqual(seen, ["point_mass_maze"])
            self.assertEqual(if_then.load_rollout(path, ckpt)["sensors"].shape, (1, 2, 2))
            with self.assertRaisesRegex(ValueError, "fresh rollout dir"):
                if_then.load_rollout(path, other)


class PosthocPresetTest(unittest.TestCase):
    def test_basis_is_the_stage3_membership_on_the_reward_sensors(self):
        for domain, name, k, p in (("walker", "walker_4d", 81, 405), ("quadruped", "quadruped_3d", 27, 108)):
            spec = PH.get_domain_spec(domain, "constrained_t3")
            stage3 = yaml.safe_load((STAGE3 / f"cmaes_{name}_t3.yaml").read_text())["anfis"]
            self.assertEqual(dict(spec.membership), stage3["default_membership"])
            self.assertEqual(spec.sensors, tuple(stage3["sensors"]))
            self.assertEqual(spec.term_counts, tuple(s["num_terms"] for s in stage3["sensors"].values()))
            self.assertEqual((spec.n_rules, spec.n_params), (k, p))

            sensors = torch.as_tensor(gaussian_states(500, len(spec.sensors)))
            model = S.quantile_model(sensors, spec.anfis_config())
            self.assertTrue(all(isinstance(m, ConstrainedGaussianMembership) for m in model.memberships))
            self.assertAlmostEqual(model.temperature, len(spec.sensors) ** 0.5)
            set_consequent_theta(model, torch.randn(p, dtype=torch.float64))
            phi = S.feature_matrix(model, sensors)
            self.assertEqual(phi.shape, (500, p))
            with torch.no_grad():
                expected = model(sensors.double()).squeeze(-1).numpy()
            np.testing.assert_allclose(phi @ get_consequent_theta(model).detach().numpy(), expected, atol=1e-10)

    def test_presets_keep_their_upstream_artifacts(self):
        legacy = posthoc.build_parser().parse_args(["--stage", "linear"])
        self.assertEqual(posthoc.effective_spec(legacy), PH.DOMAIN_SPECS["walker"])
        args = posthoc.build_parser().parse_args(["--preset", "constrained_t3", "--domain", "quadruped"])
        spec = posthoc.effective_spec(args)
        self.assertEqual(args.out_dir.name, "quadruped-constrained-t3")
        self.assertEqual(spec.latents_dir.name, "stage_a_s2_optibfm_anfis_merged")
        self.assertEqual([Path(m) for m in spec.manifests], [MANIFESTS / "quadruped_clean_fb.json"])
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "manifest.json").write_text(json.dumps({"domain": "quadruped"}))
            posthoc.check_provenance(Path(tmp), PH.DOMAIN_SPECS["quadruped"])
            with self.assertRaisesRegex(ValueError, "preset"):
                posthoc.check_provenance(Path(tmp), spec)

    def test_linear_stage_and_transplant_with_27_rules_of_4_parameters(self):
        spec = PH.get_domain_spec("quadruped", "constrained_t3")
        task = "stand"
        rng = np.random.default_rng(0)
        sensors = gaussian_states(300, 3)
        unit = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True) * PH.Z_NORM  # noqa: E731
        ref = R.Reference(np.zeros((300, 1)), sensors, unit(rng.standard_normal((300, 50))), unit(rng.standard_normal((300, 50))))
        with tempfile.TemporaryDirectory() as tmp:
            learned = []
            for i in range(PH.N_LATENTS):
                path = Path(tmp) / f"ft{i}.pt"
                constrained_model(spec, torch.as_tensor(sensors), seed=i).save(path)
                online = lzs.OnlineLatentSpec(spec.domain, "primary_online", ANFIS_METHOD, task, f"ft{1000 + 10 * i}", path)
                learned.append(R.load_learned_basis(online, ref, spec))
            model = S.quantile_model(torch.as_tensor(sensors), spec.anfis_config())
            phi = S.feature_matrix(model, torch.as_tensor(sensors))
            ids = [f"ft{1000 + 10 * i}" for i in range(PH.N_LATENTS)]
            latents = {(m, task): R.Latents(ids, S.sphere_samples(10, 50, j)) for j, m in enumerate(PH.METHODS)}
            baseline = pd.DataFrame([
                {"method": m, "task": task, "latent_id": i, "eval_seed": s, "episode_return": float(rng.random())}
                for m in PH.METHODS for i in ids for s in PH.EVAL_SEEDS
            ])
            ctx = posthoc.Context(
                Path(tmp) / "out", False, torch.device("cpu"), (task,), spec, ref, model, phi, S.OracleR2(phi),
                S.mapping_matrix(ref.backward, phi), S.mapping_matrix(ref.backward_soft, phi), latents, baseline,
                {task: learned}, {},
            )
            with mock.patch.object(PH, "METHODS", (PH.FROZEN, PH.SOFT_METHOD)), mock.patch.object(PH, "N_NULL", 2), \
                    mock.patch.object(PH, "EN_BETAS", (0.25,)):
                posthoc.stage_linear(ctx, SimpleNamespace(skip_rq2b=True))
            probe = pd.read_csv(ctx.out / "linear_probe.csv")
            self.assertEqual(set(probe["solver"]), {"ridge", "trust", "elastic_net", "group_lasso"})
            self.assertTrue((probe["active_rules"].between(1, 27)).all())

            zs, _, _ = posthoc.pair_controls(ctx, task, PH.FROZEN, "LoLA (z)", 0, ctx.rho(task), spec)
            for name, z in zs.items():
                self.assertAlmostEqual(float(np.linalg.norm(z)), PH.Z_NORM, places=6, msg=name)
            theta_s = S.trust_region(S.RidgePath(ctx.m_standard, latents[(PH.FROZEN, task)].z[0]), ctx.rho(task)).theta
            theta_t = S.trust_region(S.RidgePath(ctx.m_standard, latents[("LoLA (z)", task)].z[0]), ctx.rho(task)).theta
            np.testing.assert_array_equal(S.transplant(theta_s, theta_t, range(27), 4), theta_t)


if __name__ == "__main__":
    unittest.main()
