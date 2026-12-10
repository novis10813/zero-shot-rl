"""Phase 0 preflight: checkpoints load, FB sha is verified, and RND references are guarded."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

import zero_shot_rl.analysis.anfis_semantic_viz.loaders as loaders
from zero_shot_rl.analysis.anfis_semantic_viz.guard import find_rnd_references
from zero_shot_rl.analysis.anfis_semantic_viz.paths import FB_CKPT, FB_SHA256, FT_SEEDS, TASKS, T65_RUNS

PKG_DIR = Path(__file__).resolve().parents[1] / "zero_shot_rl" / "analysis" / "anfis_semantic_viz"


class TestAnfisCheckpoints(unittest.TestCase):
    @unittest.skipUnless(T65_RUNS.exists(), "T6.5 checkpoint dir missing")
    def test_all_40_anfis_checkpoints_load(self):
        loaded = loaders.load_all_anfis()
        self.assertEqual(len(loaded), len(TASKS) * len(FT_SEEDS))
        self.assertEqual(len(loaded), 40)
        for (task, seed), (model, meta) in loaded.items():
            self.assertEqual(tuple(model.rule_indices.shape), (36, 4), (task, seed))
            self.assertEqual(tuple(model.consequent.weight.shape), (36, 1, 4), (task, seed))
            self.assertEqual(tuple(model.term_counts), (3, 2, 3, 2), (task, seed))
            self.assertTrue({"z", "z_r"} <= set(meta), (task, seed))


class TestFbSha(unittest.TestCase):
    @unittest.skipUnless(FB_CKPT.exists(), "FB checkpoint missing")
    def test_wrong_sha_raises_before_load(self):
        def _no_load(*args, **kwargs):
            raise AssertionError("load_agent must not run when sha mismatches")

        with mock.patch.object(loaders, "load_agent", _no_load), \
                mock.patch.object(loaders, "FB_SHA256", "0" * 64):
            with self.assertRaisesRegex(ValueError, "sha256 mismatch"):
                loaders.load_fb_agent(torch.device("cpu"))

    @unittest.skipUnless(FB_CKPT.exists(), "FB checkpoint missing")
    def test_real_fb_sha_matches(self):
        self.assertEqual(loaders._sha256(FB_CKPT), FB_SHA256)


class TestRndGuard(unittest.TestCase):
    def test_package_is_clean(self):
        self.assertEqual(find_rnd_references(sorted(PKG_DIR.glob("*.py"))), [])

    def test_planted_references_are_flagged(self):
        cases = {
            "import": "from zero_shot_rl.finetune.anfis_z import collect_reference_set\n",
            "call": "x = FBReplayBuffer(10)\n",
            "keyword": "f(dataset_path=x)\n",
        }
        with tempfile.TemporaryDirectory() as tmp:
            for label, code in cases.items():
                with self.subTest(label=label):
                    src = Path(tmp) / f"planted_{label}.py"
                    src.write_text(code)
                    findings = find_rnd_references([src])
                    self.assertGreaterEqual(len(findings), 1)
                    self.assertEqual(findings[0][0], str(src))


if __name__ == "__main__":
    unittest.main()
