"""Tests for T6.5-more-env Stage 1 and Stage 1.5 summarization."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from analyze.summarize import (
    bootstrap_iqm_ci,
    format_result_cell,
    select_best_step,
    summarize_bls_vs_zsearch,
    summarize_clean_table,
    summarize_frozen_fb_references,
    summarize_maze_baselines,
    summarize_ood_table,
    summarize_softfb_stage1,
    summarize_softfb_stage1_seeds,
    summarize_stage1,
    summarize_stage1_seeds,
    summarize_stage15,
    summarize_v2_tables,
    summarize_v3_tables,
    summarize_v4_table,
    to_markdown_clean_table,
    to_markdown_maze_baselines,
    to_markdown_ood_table,
    to_markdown_softfb_stage1,
    to_markdown_stage1,
    to_markdown_stage1_seeds,
    to_markdown_stage15,
    to_markdown_v2_in_progress,
    to_markdown_v2_main,
    to_markdown_v3_in_progress,
    to_markdown_v3_main,
    to_markdown_v4_table,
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

    def test_summarize_softfb_stage1_and_refs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sfb_dir = root / "softfb_train"
            sfb_dir.mkdir(parents=True)
            # Walker: seed 4 at step 580000 wins (IQM = 400.0 vs seed 0 = 200.0).
            pd.DataFrame({
                "step": [0, 580000, 1000000],
                "stand": [10.0, 200.0, 50.0],
                "walk": [10.0, 200.0, 50.0],
                "run": [10.0, 200.0, 50.0],
                "flip": [10.0, 200.0, 50.0],
            }).to_csv(sfb_dir / "eval_soft_fb_walker_s0.csv", index=False)
            pd.DataFrame({
                "step": [0, 580000, 1000000],
                "stand": [10.0, 400.0, 50.0],
                "walk": [10.0, 400.0, 50.0],
                "run": [10.0, 400.0, 50.0],
                "flip": [10.0, 400.0, 50.0],
            }).to_csv(sfb_dir / "eval_soft_fb_walker_s4.csv", index=False)

            inputs_dir = root / "inputs"
            bls_dir = inputs_dir / "walker" / "bls" / "main"
            bls_dir.mkdir(parents=True)
            pd.DataFrame([
                {"task": t, "method": "z_r", "episode_seed": 5, "return": 350.0}
                for t in ("stand", "walk", "run", "flip")
            ]).to_csv(bls_dir / "eval_episodes.csv", index=False)

            df = summarize_softfb_stage1(sfb_dir, inputs_dir=inputs_dir, t61_inputs_dir=None)
            self.assertEqual(len(df), 1)
            row = df.iloc[0]
            self.assertEqual(row["domain"], "walker")
            self.assertEqual(int(row["selected_step"]), 580000)
            self.assertEqual(int(row["best_seed"]), 4)
            self.assertAlmostEqual(float(row["best_seed_iqm"]), 400.0, places=5)
            self.assertIn("soft_fb_walker_s4", str(row["dicos_checkpoint_path"]))
            self.assertTrue(str(row["dicos_checkpoint_path"]).endswith("/580000.pt"))
            self.assertAlmostEqual(float(row["frozen_fb_zr_iqm"]), 350.0, places=5)

            refs = summarize_frozen_fb_references(inputs_dir, t61_inputs_dir=None)
            self.assertEqual(len(refs), 1)
            self.assertEqual(refs.iloc[0]["device"], "idlab1 GPU0 (cuda)")

            seeds_df = summarize_softfb_stage1_seeds(sfb_dir)
            self.assertEqual(len(seeds_df), 2)
            md = to_markdown_softfb_stage1(df, df_refs=refs, df_seeds=seeds_df)
            self.assertIn("## Soft FB Stage-1 Selection", md)
            self.assertIn("## Frozen FB (z_r) References", md)
            self.assertIn("| walker | 2 | 580,000 |", md)

    def test_format_result_cell(self) -> None:
        self.assertEqual(format_result_cell(None, None, None), "")
        self.assertEqual(format_result_cell(410.54, 410.54, None, zero_shot=True), "410.5")
        self.assertEqual(format_result_cell(798.64, 790.61, 10), "798.6 / 790.6")
        self.assertEqual(format_result_cell(612.34, 590.12, 9), "612.3 / 590.1 (9)")

    def test_summarize_clean_and_ood_tables(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fb_dir = root / "fb_train"
            fb_dir.mkdir(parents=True)
            pd.DataFrame({
                "step": [0, 840000],
                "reach_top_left": [0.0, 100.0],
                "reach_top_right": [0.0, 700.0],
                "reach_bottom_left": [0.0, 300.0],
                "reach_bottom_right": [0.0, 0.0],
            }).to_csv(fb_dir / "eval_fb_point_mass_maze_s2.csv", index=False)

            inputs_dir = root / "inputs"
            # Walker BLS + Soft FB
            w_bls = inputs_dir / "walker" / "bls" / "main"
            w_bls.mkdir(parents=True)
            pd.DataFrame([
                {"task": t, "method": m, "episode_seed": 5, "return": v}
                for m, v in (("z_r", 410.0), ("bls", 275.0))
                for t in ("stand", "walk", "run", "flip")
            ]).to_csv(w_bls / "eval_episodes.csv", index=False)

            w_sfb = inputs_dir / "walker" / "soft_fb_zr"
            w_sfb.mkdir(parents=True)
            pd.DataFrame({
                "step": [0],
                "stand": [400.0],
                "walk": [400.0],
                "run": [400.0],
                "flip": [400.0],
            }).to_csv(w_sfb / "table6.csv", index=False)

            # Quadruped ReLA (2 seeds)
            for seed in (1000, 1030):
                q_rela = inputs_dir / "quadruped" / "rela_z" / f"ft{seed}"
                q_rela.mkdir(parents=True)
                pd.DataFrame({
                    "step": [0, 40000, 80000],
                    "stand": [500.0, 600.0, 550.0],
                    "jump": [500.0, 600.0, 550.0],
                    "roll": [500.0, 600.0, 550.0],
                    "roll_fast": [500.0, 600.0, 550.0],
                }).to_csv(q_rela / "table6.csv", index=False)

            df_clean = summarize_clean_table(inputs_dir, fb_dir)
            md_clean = to_markdown_clean_table(df_clean)
            self.assertIn("| Frozen FB z_r | 410.0 |  |  |", md_clean)
            self.assertIn("| Frozen FB z_goal |  |  | 200.0 |", md_clean)
            self.assertIn("| BLS (z_r anchor) | 275.0 |  |  |", md_clean)
            self.assertIn("| ReLA |  | 600.0 / 550.0 (2) |  |", md_clean)
            self.assertIn("| Soft FB z_r (frozen) | 400.0 |  |  |", md_clean)

            # OOD: T6.2 ref + Walker BLS + Walker OpTI-BFM UCB (1 seed)
            t62_csv = root / "t62.csv"
            pd.DataFrame([
                {
                    "dynamics": "friction_mild",
                    "condition": "t61_frozen_fb_zr",
                    "algo": "Frozen FB z_r (T6.1)",
                    "search_space": "z (zero-shot)",
                    "n_seeds": 10,
                    "selected_step": 0,
                    "select_iqm": 188.53,
                    "final_step_iqm": 188.53,
                },
                {
                    "dynamics": "friction_mild",
                    "condition": "cmaes_z",
                    "algo": "CMA-ES (full-cov)",
                    "search_space": "z",
                    "n_seeds": 10,
                    "selected_step": 760000,
                    "select_iqm": 616.64,
                    "final_step_iqm": 615.06,
                },
            ]).to_csv(t62_csv, index=False)

            w_ucb = inputs_dir / "walker" / "optibfm_z_friction_mild" / "ft1000"
            w_ucb.mkdir(parents=True)
            pd.DataFrame({
                "step": [0, 40000, 80000],
                "stand": [200.0, 300.0, 250.0],
                "walk": [200.0, 300.0, 250.0],
                "run": [200.0, 300.0, 250.0],
                "flip": [200.0, 300.0, 250.0],
            }).to_csv(w_ucb / "table6.csv", index=False)

            df_ood = summarize_ood_table(inputs_dir, t62_csv)
            md_ood = to_markdown_ood_table(df_ood)
            self.assertIn("| Frozen FB z_r | 188.5 |", md_ood)
            self.assertIn("| CMA-ES (full-cov) | 616.6 / 615.1 |", md_ood)
            self.assertIn("| OpTI-BFM UCB | 300.0 / 250.0 (1) |", md_ood)

    def test_bootstrap_iqm_ci_and_v2_own_zr_delta(self) -> None:
        # Bootstrap CI should be deterministic and bracket the point IQM.
        arr_final = np.array([
            [[100.0, 200.0, 300.0, 400.0]],
            [[200.0, 300.0, 400.0, 500.0]],
            [[300.0, 400.0, 500.0, 600.0]],
        ])
        lo1, hi1 = bootstrap_iqm_ci(arr_final, n_resamples=500, seed=0)
        lo2, hi2 = bootstrap_iqm_ci(arr_final, n_resamples=500, seed=0)
        self.assertEqual((lo1, hi1), (lo2, hi2))
        self.assertLessEqual(lo1, 350.0)
        self.assertGreaterEqual(hi1, 350.0)

        # Delta must use each method's own same-run z_r, not another row's z_r.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs_dir = root / "inputs"
            # CEM (CPU, 10 seeds) with z_r=500, final=700 -> delta = +200.0
            for i in range(10):
                d = inputs_dir / "quadruped" / "cem_z" / f"ft{1000 + i * 10}"
                d.mkdir(parents=True)
                pd.DataFrame({
                    "step": [0],
                    "stand": [500.0],
                    "jump": [500.0],
                    "roll": [500.0],
                    "roll_fast": [500.0],
                }).to_csv(d / "baseline_table6.csv", index=False)
                pd.DataFrame({
                    "step": [0, 40000, 80000],
                    "stand": [500.0, 750.0, 700.0],
                    "jump": [500.0, 750.0, 700.0],
                    "roll": [500.0, 750.0, 700.0],
                    "roll_fast": [500.0, 750.0, 700.0],
                }).to_csv(d / "table6.csv", index=False)

            # LoLA (GPU, 10 seeds) with z_r=680, final=720 -> delta = +40.0 (not +220.0)
            for i in range(10):
                d = inputs_dir / "quadruped" / "lola_z" / f"ft{1000 + i * 10}"
                d.mkdir(parents=True)
                pd.DataFrame({
                    "step": [0],
                    "stand": [680.0],
                    "jump": [680.0],
                    "roll": [680.0],
                    "roll_fast": [680.0],
                }).to_csv(d / "baseline_table6.csv", index=False)
                pd.DataFrame({
                    "step": [0, 40000, 80000],
                    "stand": [680.0, 740.0, 720.0],
                    "jump": [680.0, 740.0, 720.0],
                    "roll": [680.0, 740.0, 720.0],
                    "roll_fast": [680.0, 740.0, 720.0],
                }).to_csv(d / "table6.csv", index=False)

            # OpTI-BFM TS (CPU, 10 seeds) with z_r=500, select=730, final=710
            for i in range(10):
                d = inputs_dir / "quadruped" / "optibfm_ts_z" / f"ft{1000 + i * 10}"
                d.mkdir(parents=True)
                pd.DataFrame({
                    "step": [0],
                    "stand": [500.0],
                    "jump": [500.0],
                    "roll": [500.0],
                    "roll_fast": [500.0],
                }).to_csv(d / "baseline_table6.csv", index=False)
                pd.DataFrame({
                    "step": [0, 40000, 80000],
                    "stand": [500.0, 730.0, 710.0],
                    "jump": [500.0, 730.0, 710.0],
                    "roll": [500.0, 730.0, 710.0],
                    "roll_fast": [500.0, 730.0, 710.0],
                }).to_csv(d / "table6.csv", index=False)

            # ReLA (GPU, 2 seeds, n < 10) with disagreeing z_r (600 vs 700) -> in-progress + flagged
            for seed, zr_v in ((1000, 600.0), (1030, 700.0)):
                d = inputs_dir / "quadruped" / "rela_z" / f"ft{seed}"
                d.mkdir(parents=True)
                pd.DataFrame({
                    "step": [0],
                    "stand": [zr_v],
                    "jump": [zr_v],
                    "roll": [zr_v],
                    "roll_fast": [zr_v],
                }).to_csv(d / "baseline_table6.csv", index=False)
                pd.DataFrame({
                    "step": [0, 40000, 80000],
                    "stand": [zr_v, 500.0, 450.0],
                    "jump": [zr_v, 500.0, 450.0],
                    "roll": [zr_v, 500.0, 450.0],
                    "roll_fast": [zr_v, 500.0, 450.0],
                }).to_csv(d / "table6.csv", index=False)

            df_main, df_inp = summarize_v2_tables(inputs_dir, root / "missing.csv", root / "missing2.csv")
            cem_row = df_main[(df_main["section"] == "Clean quadruped") & (df_main["method"] == "CEM")].iloc[0]
            lola_row = df_main[(df_main["section"] == "Clean quadruped") & (df_main["method"] == "LoLA")].iloc[0]
            self.assertAlmostEqual(float(cem_row["delta_vs_zr"]), 200.0, places=5)
            self.assertAlmostEqual(float(lola_row["delta_vs_zr"]), 40.0, places=5)

            rela_row = df_inp[(df_inp["section"] == "Clean quadruped") & (df_inp["method"] == "ReLA")].iloc[0]
            self.assertEqual(int(rela_row["n_seeds"]), 2)
            self.assertTrue(bool(rela_row["zr_disagree"]))
            self.assertAlmostEqual(float(rela_row["zr_iqm"]), 650.0, places=5)
            self.assertAlmostEqual(float(rela_row["delta_vs_zr"]), -200.0, places=5)

            md_main = to_markdown_v2_main(df_main)
            md_inp = to_markdown_v2_in_progress(df_inp)
            self.assertIn("| CEM | 10 | 500.0 (CPU) | 700.0 | +200.0 |", md_main)
            self.assertIn("| LoLA | 10 | 680.0 (GPU) | 720.0 | +40.0 |", md_main)
            self.assertIn("| Clean quadruped | ReLA | 2 | 650.0* (GPU) | 450.0 | -200.0 |", md_inp)

            # v3: picks highest per-method z_r (LoLA 680.0, not CEM 500.0 or single-seed 700.0),
            # drops CEM/CMA-ES, computes delta vs 680.0, and routes n<10 to in-progress.
            df_v3_main, df_v3_inp, _ = summarize_v3_tables(
                inputs_dir, root / "missing.csv", root / "missing2.csv", t61_inputs_dir=None
            )
            md_v3_main = to_markdown_v3_main(df_v3_main)
            md_v3_inp = to_markdown_v3_in_progress(df_v3_inp)
            self.assertNotIn("CEM", md_v3_main)
            self.assertIn("| Frozen FB z_r | 680.0 | — | — | — |", md_v3_main)
            self.assertIn("| LoLA | 720.0 | 740.0 | [720.0, 720.0] | +40.0 |", md_v3_main)
            self.assertIn("| Clean quadruped | ReLA | 2 | 450.0 | 500.0 | [450.0, 450.0] | -230.0 |", md_v3_inp)

            # v4: single IQM table (Frozen FB = 680.0, LoLA = select IQM 740.0, ReLA n=2 -> '-')
            df_v4 = summarize_v4_table(
                inputs_dir, root / "missing.csv", root / "missing2.csv", t61_inputs_dir=None
            )
            md_v4 = to_markdown_v4_table(df_v4)
            self.assertIn("| Frozen FB |  |  |  |  | 680.0 |  |  |", md_v4)
            self.assertIn("| OpTI-BFM (TS) |  |  |  |  | 730.0 |  |  |", md_v4)
            self.assertIn("| ReLA |  |  |  |  | - |  |  |", md_v4)
            self.assertIn("| LoLA |  |  |  |  | 740.0 |  |  |", md_v4)


if __name__ == "__main__":
    unittest.main()
