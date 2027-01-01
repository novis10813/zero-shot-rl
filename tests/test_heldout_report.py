"""Seed handling and loading of the ``anfis-mf-constraints`` held-out report (synthetic, CPU)."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from zero_shot_rl.analysis import latent_z_stability as lzs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "configs" / "anfis-mf-constraints" / "heldout_manifests"))
import build_heldout_report as report  # noqa: E402
import generate  # noqa: E402

SEEDS = (45, 46)


class HeldoutSeedTest(unittest.TestCase):
    def test_seeds_must_not_touch_the_selection_seeds(self):
        self.assertEqual(generate.heldout_seeds(45, 2), SEEDS)
        for start, num in ((5, 20), (24, 2), (0, 6), (45, 0)):
            with self.subTest(start=start, num=num), self.assertRaises(ValueError):
                generate.heldout_seeds(start, num)

    def test_eval_passes_held_out_seeds_to_the_stability_cli(self):
        with mock.patch.object(lzs, "main") as main, mock.patch.object(lzs, "METHOD_ORDER", lzs.METHOD_ORDER):
            generate.run_eval(["--domains", "walker"])
            generate.run_eval(["--eval-seeds-start", "25", "--num-eval-seeds", "3"])
            with self.assertRaises(ValueError):
                generate.run_eval(["--eval-seeds-start", "10"])
        seeds = [c.args[0][:6] for c in main.call_args_list]
        self.assertEqual(seeds, [["--mode", "eval", "--eval-seeds-start", "45", "--num-eval-seeds", "20"],
                                 ["--mode", "eval", "--eval-seeds-start", "25", "--num-eval-seeds", "3"]])
        self.assertEqual(main.call_args_list[0].args[0][6:], ["--domains", "walker"])


class PublishedDocsGuardTest(unittest.TestCase):
    class Loaded(Exception):
        pass

    def _main(self, *argv: str):
        with mock.patch.object(sys, "argv", ["build_heldout_report.py", *argv]), \
                mock.patch.object(report, "load_heldout", side_effect=self.Loaded):
            report.main()

    def test_other_seeds_need_an_explicit_docs_dir(self):
        for argv in ((), ("--eval-seeds-start", "25", "--num-eval-seeds", "3")):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()) as err, \
                    self.assertRaises(SystemExit):
                self._main(*argv)
            self.assertIn("pass --docs-dir", err.getvalue())
        for argv in (("--eval-seeds-start", "25"), ("--docs-dir", "/tmp/elsewhere")):
            with self.subTest(argv=argv), self.assertRaises(self.Loaded):
                self._main(*argv)


class LoadHeldoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        rows = []

        def add(domain, group, method, task, latent_id, value):
            rows.extend({"domain": domain, "group": group, "method": method, "task": task, "latent_id": latent_id,
                         "eval_seed": seed, "episode_return": value + seed} for seed in SEEDS)

        for i, (label, arm) in enumerate(report.ARM.items()):
            for checkpoint in generate.CHECKPOINTS:
                for task in report.DOMAINS[arm.domain].tasks:
                    for seed in arm.seeds:
                        add(arm.domain, "primary_online", generate.method_label(label, checkpoint), task, f"ft{seed}", i)
        for domain, value in (("walker", 100.0), ("quadruped", 200.0), ("point_mass_maze", 300.0)):
            for task in report.DOMAINS[domain].tasks:
                for ref in range(3):
                    add(domain, "primary_offline", report.ZR_METHOD, task, f"ref{ref}", value)
        pd.DataFrame(rows).to_csv(cls.root / "eval_episodes.csv", index=False)
        shards = [{"metadata": {"eval_seeds": list(SEEDS)}}] * 2
        (cls.root / "metadata.json").write_text(json.dumps({"shards": shards}))
        with contextlib.redirect_stdout(io.StringIO()):
            lzs.main(["--mode", "analyze", "--in-dir", str(cls.root)])

    def test_zr_rows_are_kept_per_domain_and_apart_from_the_arms(self):
        _, domain, _, per_seed, zr = report.load_heldout(self.root, SEEDS)
        self.assertEqual(len(domain), 2 * len(report.ARM))
        self.assertNotIn(report.ZR_METHOD, domain.index)
        self.assertEqual(per_seed["unconstrained_3232", "best"].tolist(), [45.5] * 10)
        self.assertEqual(zr[0]["mean"].to_dict(), {"walker": 145.5, "quadruped": 245.5, "point_mass_maze": 345.5})
        self.assertEqual(zr[1].loc[("quadruped", "stand"), "mean"], 245.5)

    def test_seeds_other_than_the_recorded_ones_are_refused(self):
        with self.assertRaisesRegex(ValueError, "metadata.json has eval seeds 45..46"):
            report.load_heldout(self.root, (25, 26))
