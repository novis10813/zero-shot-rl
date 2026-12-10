"""Contract of RunDir: run.json provenance, metrics.jsonl and checkpoint paths."""

import json
import tempfile
import unittest
from pathlib import Path

from zero_shot_rl.runs import RunDir


class RunDirTest(unittest.TestCase):
    def test_create_log_and_reopen(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = RunDir.create(Path(tmp) / "fb" / "r1", kind="train/fb", config={"seed": 3, "device": object()})
            info = json.loads((run.path / "run.json").read_text())
            self.assertEqual(info["kind"], "train/fb")
            self.assertEqual(info["config"]["seed"], 3)
            self.assertIn("commit", info["git"])
            run.log(0, {"eval/x": 1.5})
            run.log(10, {"eval/x": 2})
            run.checkpoint(10).parent.mkdir()
            run.checkpoint(10).write_bytes(b"")
            run.checkpoint(0).write_bytes(b"")
            again = RunDir.open(run.path)
            self.assertEqual(again.metrics(), [{"step": 0, "eval/x": 1.5}, {"step": 10, "eval/x": 2.0}])
            self.assertEqual(list(again.checkpoints()), [0, 10])
            with self.assertRaises(FileExistsError):
                RunDir.create(run.path, kind="train/fb", config={})
            with self.assertRaises(FileNotFoundError):
                RunDir.open(Path(tmp))


class Table6InputTest(unittest.TestCase):
    def test_run_dir_and_csv_give_the_same_scores(self):
        from zero_shot_rl.analysis.table6_aggregate import TASKS, load_scores

        with tempfile.TemporaryDirectory() as tmp:
            run = RunDir.create(Path(tmp) / "run", kind="train/fb", config={})
            csv = Path(tmp) / "seed.csv"
            lines = ["step," + ",".join(TASKS)]
            for step in (0, 10):
                scores = {t: step + k for k, t in enumerate(TASKS)}
                run.log(step, {"train/loss": 1.0, **{f"eval/{t}/episode_reward_iqm": v for t, v in scores.items()}})
                lines.append(f"{step}," + ",".join(str(scores[t]) for t in TASKS))
            csv.write_text("\n".join(lines) + "\n")
            from_run, from_csv = load_scores(run.path), load_scores(csv)
            self.assertEqual(from_run.index.tolist(), [0, 10])
            self.assertTrue((from_run[TASKS].to_numpy() == from_csv[TASKS].to_numpy()).all())


if __name__ == "__main__":
    unittest.main()
