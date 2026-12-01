"""Tests for T6.5-more-env Stage 1 and Stage 1.5 summarization."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from analyze.summarize import (
    select_best_step,
    summarize_bls_vs_zsearch,
    summarize_maze_baselines,
    summarize_stage1,
    summarize_stage1_seeds,
    summarize_stage15,
    to_markdown_maze_baselines,
    to_markdown_stage1,
    to_markdown_stage1_seeds,
    to_markdown_stage15,
)


class T65SummarizeTest(unittest.TestCase):
    def test_summarize_stage1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fb_dir = Path(tmp)
            # Two seeds for quadruped: step 20000 is best (IQM = 350.0), step 40000 is 150.0.
            pd.DataFrame({
                "step": [0, 20000, 40000],
                "stand": [100.0, 500.0, 200.0],
                "jump": [100.0, 400.0, 200.0],
                "roll": [100.0, 300.0, 100.0],
                "roll_fast": [100.0, 200.0, 100.0],
            }).to_csv(fb_dir / "eval_fb_quadruped_s0.csv", index=False)
            pd.DataFrame({
                "step": [0, 20000, 40000],
                "stand": [100.0, 500.0, 200.0],
                "jump": [100.0, 400.0, 200.0],
                "roll": [100.0, 300.0, 100.0],
                "roll_fast": [100.0, 200.0, 100.0],
            }).to_csv(fb_dir / "eval_fb_quadruped_s1.csv", index=False)

            df = summarize_stage1(fb_dir)
            self.assertEqual(len(df), 1)
            row = df.iloc[0]
            self.assertEqual(row["domain"], "quadruped")
            self.assertEqual(int(row["n_seeds"]), 2)
            self.assertEqual(int(row["selected_step"]), 20000)
            self.assertAlmostEqual(float(row["select_iqm"]), 350.0, places=5)
            self.assertAlmostEqual(float(row["final_step_iqm"]), 150.0, places=5)

            md = to_markdown_stage1(df)
            self.assertIn("| quadruped | 2 | 20,000 | 350.0 | 150.0 |", md)

            df_seeds = summarize_stage1_seeds(fb_dir)
            self.assertEqual(len(df_seeds), 2)
            s0 = df_seeds[df_seeds["seed"] == 0].iloc[0]
            self.assertEqual(int(s0["selected_step"]), 20000)
            self.assertAlmostEqual(float(s0["selected_step_iqm"]), 350.0, places=5)
            self.assertAlmostEqual(float(s0["final_step_iqm"]), 150.0, places=5)
            self.assertEqual(int(s0["self_best_step"]), 20000)
            self.assertAlmostEqual(float(s0["self_best_iqm"]), 350.0, places=5)
            md_seeds = to_markdown_stage1_seeds(df_seeds)
            self.assertIn("| 0 | 350.0 | 150.0 | 20,000 | 350.0 | 500.0 | 400.0 | 300.0 | 200.0 |", md_seeds)

    def test_summarize_stage15(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inputs_dir = Path(tmp)
            for seed, offset in ((1000, 0.0), (1010, 20.0)):
                d = inputs_dir / "point_mass_maze" / "cmaes_z" / f"ft{seed}"
                d.mkdir(parents=True, exist_ok=True)
                pd.DataFrame({
                    "step": [0],
                    "reach_top_left": [800.0],
                    "reach_top_right": [0.0],
                    "reach_bottom_left": [0.0],
                    "reach_bottom_right": [0.0],
                }).to_csv(d / "baseline_table6.csv", index=False)
                pd.DataFrame({
                    "step": [0, 40000, 80000],
                    "reach_top_left": [800.0, 900.0 + offset, 850.0 + offset],
                    "reach_top_right": [0.0, 700.0 + offset, 650.0 + offset],
                    "reach_bottom_left": [0.0, 500.0 + offset, 450.0 + offset],
                    "reach_bottom_right": [0.0, 300.0 + offset, 250.0 + offset],
                }).to_csv(d / "table6.csv", index=False)

            df = summarize_stage15(inputs_dir)
            self.assertEqual(len(df), 1)
            row = df.iloc[0]
            self.assertEqual(row["domain"], "point_mass_maze")
            self.assertEqual(row["algo"], "CMA-ES (full-cov)")
            self.assertEqual(int(row["n_seeds"]), 2)
            self.assertEqual(row["seeds"], "1000,1010")
            self.assertAlmostEqual(float(row["baseline_iqm"]), 0.0, places=5)
            # At step 40000: means are [910, 710, 510, 310] -> IQM = (710 + 510) / 2 = 610.0
            self.assertEqual(int(row["selected_step"]), 40000)
            self.assertAlmostEqual(float(row["select_iqm"]), 610.0, places=5)
            # At step 80000: means are [860, 660, 460, 260] -> IQM = (660 + 460) / 2 = 560.0
            self.assertAlmostEqual(float(row["final_step_iqm"]), 560.0, places=5)

            md = to_markdown_stage15(df)
            self.assertIn("| point_mass_maze | CMA-ES (full-cov) | 2 | 0.0 | 610.0 | 560.0 | 40,000 |", md)

    def test_summarize_maze_baselines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fb_dir = root / "fb_train"
            fb_dir.mkdir(parents=True)
            pd.DataFrame({
                "step": [0, 40000],
                "reach_top_left": [0.0, 100.0],
                "reach_top_right": [0.0, 700.0],
                "reach_bottom_left": [0.0, 300.0],
                "reach_bottom_right": [0.0, 0.0],
            }).to_csv(fb_dir / "eval_fb_point_mass_maze_s2.csv", index=False)

            inputs_dir = root / "inputs"
            d = inputs_dir / "point_mass_maze" / "cmaes_z" / "ft1000"
            d.mkdir(parents=True)
            pd.DataFrame({
                "step": [0],
                "reach_top_left": [920.0],
                "reach_top_right": [0.0],
                "reach_bottom_left": [0.0],
                "reach_bottom_right": [0.0],
            }).to_csv(d / "baseline_table6.csv", index=False)

            df = summarize_maze_baselines(fb_dir, inputs_dir)
            self.assertEqual(len(df), 2)
            z_goal = df[df["baseline"] == "Zero-shot z_goal (upstream)"].iloc[0]
            self.assertAlmostEqual(float(z_goal["iqm"]), 200.0, places=5)
            self.assertAlmostEqual(float(z_goal["mean"]), 275.0, places=5)
            z_r = df[df["baseline"] == "Zero-shot z_r (CMA-ES (full-cov))"].iloc[0]
            self.assertAlmostEqual(float(z_r["iqm"]), 0.0, places=5)
            self.assertAlmostEqual(float(z_r["mean"]), 230.0, places=5)

            md = to_markdown_maze_baselines(df)
            self.assertIn("| Zero-shot z_goal (upstream) |", md)
            self.assertIn("| Zero-shot z_r (CMA-ES (full-cov)) |", md)

    def test_select_best_step_excludes_step0(self) -> None:
        steps = pd.Index([0, 40000, 80000, 120000])
        per_step = np.array([950.0, 400.0, 650.0, 500.0])
        self.assertEqual(select_best_step(per_step, steps), 2)

        with self.assertRaises(ValueError):
            select_best_step(np.array([500.0]), pd.Index([0]))

    def test_stage15_and_bls_vs_zsearch_exclude_step0(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inputs_dir = Path(tmp)
            for seed in (1000, 1010):
                d = inputs_dir / "quadruped" / "cmaes_z" / f"ft{seed}"
                d.mkdir(parents=True, exist_ok=True)
                pd.DataFrame({
                    "step": [0],
                    "stand": [900.0],
                    "jump": [900.0],
                    "roll": [900.0],
                    "roll_fast": [900.0],
                }).to_csv(d / "baseline_table6.csv", index=False)
                pd.DataFrame({
                    "step": [0, 40000, 80000],
                    "stand": [900.0, 700.0, 600.0],
                    "jump": [900.0, 700.0, 600.0],
                    "roll": [900.0, 700.0, 600.0],
                    "roll_fast": [900.0, 700.0, 600.0],
                }).to_csv(d / "table6.csv", index=False)

            df15 = summarize_stage15(inputs_dir)
            self.assertEqual(len(df15), 1)
            self.assertEqual(int(df15.iloc[0]["selected_step"]), 40000)
            self.assertAlmostEqual(float(df15.iloc[0]["select_iqm"]), 700.0, places=5)

            df_cmp = summarize_bls_vs_zsearch(inputs_dir)
            sel = df_cmp[df_cmp["method"] == "CMA-ES (full-cov) (select)"].iloc[0]
            self.assertEqual(sel["step"], "40,000")
            self.assertAlmostEqual(float(sel["all_task_iqm"]), 700.0, places=5)


if __name__ == "__main__":
    unittest.main()
