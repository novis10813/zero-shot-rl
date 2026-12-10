"""Tests for unified train/finetune/eval entrypoints and their shell wrappers."""

import os
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


class EntrypointTests(unittest.TestCase):
    def test_unified_python_clis_help(self):
        env = dict(os.environ, PYTHONPATH=str(REPO))
        for mod in ("zero_shot_rl.train", "zero_shot_rl.finetune", "zero_shot_rl.eval"):
            res = subprocess.run([sys.executable, "-m", mod, "--help"], cwd=REPO, env=env,
                                 capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"{mod} failed: {res.stderr}")

    def test_registered_subcommands_import(self):
        import importlib

        from zero_shot_rl.eval.__main__ import COMMANDS as EVAL
        from zero_shot_rl.finetune.__main__ import COMMANDS as FINETUNE
        from zero_shot_rl.train.__main__ import COMMANDS as TRAIN

        for table in (TRAIN, EVAL, FINETUNE):
            for name, (module, _) in table.items():
                with self.subTest(command=name):
                    self.assertIsNotNone(importlib.util.find_spec(module), module)

    def test_shell_scripts_syntax_and_help(self):
        for script in ("scripts/train.sh", "scripts/finetune.sh", "scripts/evaluate.sh"):
            path = REPO / script
            self.assertTrue(path.exists(), f"Missing {script}")
            syntax = subprocess.run(["bash", "-n", str(path)], cwd=REPO, capture_output=True, text=True)
            self.assertEqual(syntax.returncode, 0, syntax.stderr)
            help_res = subprocess.run(["bash", str(path), "--help"], cwd=REPO, capture_output=True, text=True)
            self.assertEqual(help_res.returncode, 0, help_res.stderr)


if __name__ == "__main__":
    unittest.main()
