"""Unit tests for analyze.test_eval and the test-seed summarize path in analyze.summarize."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import torch

from agents.fb.agent import FB
from analyze.summarize import (
    MAIN_DELTA_COLUMNS,
    bootstrap_mean_ci,
    summarize_test_eval_tables,
    to_markdown_test_eval_tables,
)
from analyze.test_eval import (
    EvalSpec,
    load_manifest,
    load_z_from_bls_npz,
    load_z_from_pt,
    main as test_eval_main,
    run_test_eval,
)


class _FakeFB(FB):
    """Lightweight FB subclass for CPU unit tests without network construction."""

    def __init__(self, z_dim: int = 8) -> None:
        self._z_dim = z_dim
        self.FB = mock.MagicMock()
        self.FB.backward_representation = lambda obs: torch.ones((obs.shape[0], z_dim), dtype=torch.float32)

    def eval(self):
        return self


class TestTestEvalModule(unittest.TestCase):
    def test_load_manifest_json_and_csv(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            entries = [
                {
                    "method": "CMA-ES (z)",
                    "run_id": "ft1000",
                    "task": "stand",
                    "source_type": "pt",
                    "source_path": "/tmp/stand_best.pt",
                    "selected_step": 120000,
                },
                {
                    "method": "BLS",
                    "run_id": "single",
                    "task": "walk",
                    "source_type": "bls_npz",
                    "source_path": "/tmp/bls_latents.npz",
                    "bls_key": "z_bls",
                },
                {
                    "method": "Frozen FB z_r",
                    "run_id": "single",
                    "task": "stand",
                    "source_type": "zr",
                },
            ]
            jpath = root / "m.json"
            jpath.write_text(json.dumps(entries))
            specs_j = load_manifest(jpath)
            self.assertEqual(len(specs_j), 3)
            self.assertEqual(specs_j[0].selected_step, 120000)
            self.assertEqual(specs_j[1].bls_key, "z_bls")
            self.assertIsNone(specs_j[2].source_path)

            cpath = root / "m.csv"
            with open(cpath, "w", newline="") as f:
                w = csv.DictWriter(
                    f, fieldnames=["method", "run_id", "task", "source_type", "source_path", "bls_key", "selected_step"]
                )
                w.writeheader()
                for e in entries:
                    w.writerow(e)
            specs_c = load_manifest(cpath)
            self.assertEqual(specs_j, specs_c)

    def test_load_z_from_pt_and_bls_npz(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            z_pt = torch.arange(6, dtype=torch.float32)
            pt_path = root / "stand_best.pt"
            torch.save({"meta": {"z": z_pt, "best_iqm": 123.4}}, pt_path)
            loaded_pt = load_z_from_pt(pt_path, torch.device("cpu"))
            self.assertTrue(torch.allclose(loaded_pt, z_pt))

            z_bls = np.linspace(0.0, 1.0, 6, dtype=np.float32)
            npz_path = root / "bls_latents.npz"
            np.savez(npz_path, stand__z_bls=z_bls, stand__z_anchor=z_bls * 2.0)
            loaded_bls = load_z_from_bls_npz(npz_path, "stand", torch.device("cpu"))
            self.assertTrue(np.allclose(loaded_bls.numpy(), z_bls))
            loaded_anc = load_z_from_bls_npz(npz_path, "stand", torch.device("cpu"), bls_key="z_anchor")
            self.assertTrue(np.allclose(loaded_anc.numpy(), z_bls * 2.0))

    def test_run_test_eval_enforces_m1_and_supports_all_sources(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            z_pt = torch.full((8,), 2.0, dtype=torch.float32)
            pt_path = root / "stand_best.pt"
            torch.save({"meta": {"z": z_pt, "best_iqm": 500.0}}, pt_path)

            z_bls = np.full((8,), 3.0, dtype=np.float32)
            npz_path = root / "bls_latents.npz"
            np.savez(npz_path, stand__z_bls=z_bls)

            specs = [
                EvalSpec("Frozen FB z_r", "single", "stand", "zr"),
                EvalSpec("BLS", "single", "stand", "bls_npz", str(npz_path)),
                EvalSpec("直接搜 z (CMA-ES full-cov)", "ft1000", "stand", "pt", str(pt_path), selected_step=80000),
            ]
            seen_shapes = []
            seen_seeds = []

            def fake_eval_zs(agent, zs, env_seeds, reward_fn, domain="walker", dynamics=None):
                seen_shapes.append(tuple(zs.shape))
                seen_seeds.append(list(env_seeds))
                # Return deterministic values scaled by z[0, 0]
                val = float(zs[0, 0].item())
                return np.array([[val * 100.0 + float(s) for s in env_seeds]], dtype=np.float64)

            fake_obs = torch.zeros((4, 24), dtype=torch.float32)
            fake_rews = {"stand": torch.ones((4, 1), dtype=torch.float32)}
            fake_rfns = {"stand": mock.MagicMock()}

            with (
                mock.patch("analyze.test_eval.load_agent", return_value=_FakeFB(z_dim=8)),
                mock.patch(
                    "analyze.test_eval.collect_reference_set",
                    return_value=(fake_obs, None, fake_rews, fake_rfns),
                ),
                mock.patch("analyze.test_eval.evaluate_zs", side_effect=fake_eval_zs),
            ):
                rows = run_test_eval(
                    checkpoint=root / "fb.pt",
                    domain="walker",
                    specs=specs,
                    test_seeds=[25, 26, 27, 28],
                    device=torch.device("cpu"),
                    dataset_path=root / "dataset.npz",
                )

            # Strict M=1 for every call
            self.assertEqual(seen_shapes, [(1, 8), (1, 8), (1, 8)])
            self.assertEqual(seen_seeds, [[25, 26, 27, 28]] * 3)
            self.assertEqual(len(rows), 3 * 4)
            self.assertEqual({r["column"] for r in rows}, {"walker / clean"})
            self.assertEqual({r["source_type"] for r in rows}, {"zr", "bls_npz", "pt"})

            # CLI refuses to overwrite existing output
            out_csv = root / "out.csv"
            out_csv.write_text("existing")
            mpath = root / "m.json"
            mpath.write_text(json.dumps([{"method": "Frozen FB z_r", "run_id": "s", "task": "stand", "source_type": "zr"}]))
            with self.assertRaises(FileExistsError):
                test_eval_main(
                    [
                        "--domain", "walker",
                        "--checkpoint", str(root / "fb.pt"),
                        "--manifest", str(mpath),
                        "--out_csv", str(out_csv),
                    ]
                )


class TestSummarizeTestEvalTables(unittest.TestCase):
    def test_per_env_per_task_tables_no_cross_task_avg(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows = []
            test_seeds = list(range(25, 45))  # 20 seeds

            def add_run(col: str, domain: str, shift: str, method: str, run_id: str, task_scores: dict):
                for task, score in task_scores.items():
                    # Constant across 20 seeds -> IQM == score exactly
                    for s in test_seeds:
                        rows.append(
                            {
                                "column": col,
                                "domain": domain,
                                "shift": shift,
                                "method": method,
                                "run_id": run_id,
                                "task": task,
                                "source_type": "pt",
                                "source_path": "",
                                "selected_step": 40000,
                                "episode_seed": s,
                                "return": float(score),
                                "device": "cuda",
                                "checkpoint": "fb.pt",
                            }
                        )

            # Populate walker / clean
            add_run("walker / clean", "walker", "clean", "Frozen FB z_r", "single",
                    {"stand": 500.0, "walk": 300.0, "run": 100.0, "flip": 300.0})
            add_run("walker / clean", "walker", "clean", "BLS", "single",
                    {"stand": 480.0, "walk": 280.0, "run": 110.0, "flip": 290.0})
            add_run("walker / clean", "walker", "clean", "Soft FB", "single",
                    {"stand": 520.0, "walk": 320.0, "run": 120.0, "flip": 320.0})
            # Online method with 4 runs having known deltas:
            # stand deltas: +10, +20, +30, +40 -> mean +25
            # walk deltas:  +10, +10, +10, +10 -> mean +10
            # run deltas:   +0,  +0,  +0,  +0  -> mean  0
            # flip deltas:  +20, +20, +20, +20 -> mean +20
            for idx, d_stand in enumerate([10.0, 20.0, 30.0, 40.0]):
                add_run("walker / clean", "walker", "clean", "直接搜 z (CMA-ES full-cov)", f"ft10{idx}0",
                        {"stand": 500.0 + d_stand, "walk": 310.0, "run": 100.0, "flip": 320.0})

            # Populate quadruped / clean
            add_run("quadruped / clean", "quadruped", "clean", "Frozen FB z_r", "single",
                    {"stand": 600.0, "jump": 400.0, "roll": 500.0, "roll_fast": 300.0})
            add_run("quadruped / clean", "quadruped", "clean", "Soft FB", "single",
                    {"stand": 500.0, "jump": 300.0, "roll": 400.0, "roll_fast": 200.0})

            csv_path = root / "test_eval.csv"
            pd.DataFrame(rows).to_csv(csv_path, index=False)

            per_env = summarize_test_eval_tables([csv_path], n_resamples=2000, seed=0)

            # No cross-task "平均" rows in per_env
            self.assertNotIn("平均", set(per_env["metric"].tolist()))
            self.assertEqual(len(per_env), len(MAIN_DELTA_COLUMNS) * 9 * 4)

            # Check Frozen FB z_r per-task on walker / clean
            zr_stand = per_env[
                (per_env["column"] == "walker / clean")
                & (per_env["method"] == "Frozen FB z_r")
                & (per_env["metric"] == "stand")
            ].iloc[0]
            self.assertAlmostEqual(float(zr_stand["abs_mean"]), 500.0)
            self.assertTrue(pd.isna(zr_stand["delta_mean"]))
            self.assertEqual(zr_stand["cell"], "500.0")

            # Check Soft FB delta on walker / clean stand: +20.0
            sfb_stand = per_env[
                (per_env["column"] == "walker / clean")
                & (per_env["method"] == "Soft FB")
                & (per_env["metric"] == "stand")
            ].iloc[0]
            self.assertAlmostEqual(float(sfb_stand["delta_mean"]), 20.0)
            self.assertTrue(pd.isna(sfb_stand["ci_low"]))

            # Check Soft FB delta on quadruped / clean jump: -100.0
            sfb_q = per_env[
                (per_env["column"] == "quadruped / clean")
                & (per_env["method"] == "Soft FB")
                & (per_env["metric"] == "jump")
            ].iloc[0]
            self.assertAlmostEqual(float(sfb_q["delta_mean"]), -100.0)

            # Check online CMA-ES stand with bootstrap CI and 4/10 tag
            cma_stand = per_env[
                (per_env["column"] == "walker / clean")
                & (per_env["method"] == "直接搜 z (CMA-ES full-cov)")
                & (per_env["metric"] == "stand")
            ].iloc[0]
            self.assertAlmostEqual(float(cma_stand["delta_mean"]), 25.0)
            lo, hi = bootstrap_mean_ci(np.array([10.0, 20.0, 30.0, 40.0]), n_resamples=2000, seed=0)
            self.assertAlmostEqual(float(cma_stand["ci_low"]), lo)
            self.assertAlmostEqual(float(cma_stand["ci_high"]), hi)
            self.assertEqual(int(cma_stand["n_runs"]), 4)
            self.assertIn("4/10", str(cma_stand["cell"]))
            self.assertFalse(bool(cma_stand["seed_mismatch"]))

            # Check Markdown output has no overview section, no 平均 column, all 7 environment sections,
            # and no seed_mismatch warning
            md = to_markdown_test_eval_tables(per_env)
            self.assertNotIn("## 總表", md)
            self.assertNotIn("| 平均 |", md)
            self.assertNotIn("seed_mismatch=True", md)
            for col_label, _, _ in MAIN_DELTA_COLUMNS:
                self.assertIn(f"## {col_label}", md)

    def test_seed_mismatch_per_task_and_md_warning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows = []
            normal_seeds = [25, 26, 27, 28]
            mismatched_seeds = [25, 26, 27, 99]

            def add_task_rows(method: str, run_id: str, task: str, seeds: list, score: float):
                for s in seeds:
                    rows.append(
                        {
                            "column": "walker / clean",
                            "domain": "walker",
                            "shift": "clean",
                            "method": method,
                            "run_id": run_id,
                            "task": task,
                            "source_type": "pt",
                            "source_path": "",
                            "selected_step": 40000,
                            "episode_seed": s,
                            "return": float(score),
                            "device": "cpu",
                            "checkpoint": "fb.pt",
                        }
                    )

            for t in ("stand", "walk", "run", "flip"):
                add_task_rows("Frozen FB z_r", "single", t, normal_seeds, 100.0)
            # Only 'stand' has mismatched seeds; 'walk', 'run', 'flip' match Frozen FB z_r
            add_task_rows("BLS", "single", "stand", mismatched_seeds, 110.0)
            for t in ("walk", "run", "flip"):
                add_task_rows("BLS", "single", t, normal_seeds, 110.0)

            csv_path = root / "mismatch.csv"
            pd.DataFrame(rows).to_csv(csv_path, index=False)

            per_env = summarize_test_eval_tables([csv_path], n_resamples=200, seed=0)
            bls_rows = per_env[
                (per_env["column"] == "walker / clean") & (per_env["method"] == "BLS")
            ].set_index("metric")
            self.assertNotIn("平均", bls_rows.index)
            self.assertTrue(bool(bls_rows.loc["stand", "seed_mismatch"]))
            self.assertFalse(bool(bls_rows.loc["walk", "seed_mismatch"]))
            self.assertFalse(bool(bls_rows.loc["run", "seed_mismatch"]))
            self.assertFalse(bool(bls_rows.loc["flip", "seed_mismatch"]))

            md = to_markdown_test_eval_tables(per_env)
            self.assertIn("seed_mismatch=True", md)
            self.assertIn("walker / clean / BLS (stand)", md)
            self.assertNotIn("walker / clean / BLS (walk)", md)

    def test_merge_batch1_and_batch2_csvs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            test_seeds = list(range(25, 45))

            def make_rows(col: str, domain: str, shift: str, method: str, run_id: str, task_scores: dict) -> list:
                out = []
                for task, score in task_scores.items():
                    for s in test_seeds:
                        out.append(
                            {
                                "column": col,
                                "domain": domain,
                                "shift": shift,
                                "method": method,
                                "run_id": run_id,
                                "task": task,
                                "source_type": "zr" if method == "Frozen FB z_r" else "pt",
                                "source_path": "",
                                "selected_step": "" if method == "Frozen FB z_r" else 40000,
                                "episode_seed": s,
                                "return": float(score),
                                "device": "cuda",
                                "checkpoint": "fb.pt",
                            }
                        )
                return out

            # Batch 1 CSVs: contain Frozen FB z_r and partial runs (4/10 TS on friction_high_mild, 0/10 on actuator_mild)
            b1_fhm_rows = []
            b1_fhm_rows.extend(
                make_rows(
                    "walker / friction_high_mild", "walker", "friction_high_mild",
                    "Frozen FB z_r", "single",
                    {"stand": 400.0, "walk": 200.0, "run": 100.0, "flip": 300.0},
                )
            )
            for rid, delta in [("ft1000", 10.0), ("ft1040", 20.0), ("ft1060", 30.0), ("ft1090", 40.0)]:
                b1_fhm_rows.extend(
                    make_rows(
                        "walker / friction_high_mild", "walker", "friction_high_mild",
                        "OpTI-BFM (TS)", rid,
                        {"stand": 400.0 + delta, "walk": 210.0, "run": 105.0, "flip": 315.0},
                    )
                )

            b1_am_rows = make_rows(
                "walker / actuator_mild", "walker", "actuator_mild",
                "Frozen FB z_r", "single",
                {"stand": 350.0, "walk": 180.0, "run": 90.0, "flip": 220.0},
            )

            # Batch 2 CSVs: NO Frozen FB z_r; remaining 6 TS runs on friction_high_mild + 10 TS runs on actuator_mild
            b2_fhm_rows = []
            for rid, delta in [
                ("ft1010", 50.0), ("ft1020", 60.0), ("ft1030", 70.0),
                ("ft1050", 80.0), ("ft1070", 90.0), ("ft1080", 100.0),
            ]:
                b2_fhm_rows.extend(
                    make_rows(
                        "walker / friction_high_mild", "walker", "friction_high_mild",
                        "OpTI-BFM (TS)", rid,
                        {"stand": 400.0 + delta, "walk": 210.0, "run": 105.0, "flip": 315.0},
                    )
                )

            b2_am_rows = []
            for i in range(10):
                b2_am_rows.extend(
                    make_rows(
                        "walker / actuator_mild", "walker", "actuator_mild",
                        "OpTI-BFM (TS)", f"ft10{i}0",
                        {"stand": 370.0, "walk": 190.0, "run": 100.0, "flip": 240.0},
                    )
                )

            b1_fhm = root / "walker_friction_high_mild_fb.csv"
            b1_am = root / "walker_actuator_mild_fb.csv"
            b2_fhm = root / "batch2_walker_friction_high_mild_fb.csv"
            b2_am = root / "batch2_walker_actuator_mild_fb.csv"
            pd.DataFrame(b1_fhm_rows).to_csv(b1_fhm, index=False)
            pd.DataFrame(b1_am_rows).to_csv(b1_am, index=False)
            pd.DataFrame(b2_fhm_rows).to_csv(b2_fhm, index=False)
            pd.DataFrame(b2_am_rows).to_csv(b2_am, index=False)

            merged = summarize_test_eval_tables([b1_fhm, b1_am, b2_fhm, b2_am], n_resamples=1000, seed=0)
            merged_rev = summarize_test_eval_tables([b2_am, b2_fhm, b1_am, b1_fhm], n_resamples=1000, seed=0)

            # friction_high_mild TS: 4 + 6 = 10 runs, deltas 10..100 -> mean +55.0 vs batch1 z_r=400.0
            ts_fhm = merged[
                (merged["column"] == "walker / friction_high_mild")
                & (merged["method"] == "OpTI-BFM (TS)")
                & (merged["metric"] == "stand")
            ].iloc[0]
            self.assertEqual(int(ts_fhm["n_runs"]), 10)
            self.assertAlmostEqual(float(ts_fhm["zr_iqm"]), 400.0)
            self.assertAlmostEqual(float(ts_fhm["abs_mean"]), 455.0)
            self.assertAlmostEqual(float(ts_fhm["delta_mean"]), 55.0)
            self.assertFalse(bool(ts_fhm["seed_mismatch"]))
            self.assertNotIn("/10", str(ts_fhm["cell"]))

            expected_deltas = np.array([10.0, 50.0, 60.0, 70.0, 20.0, 80.0, 30.0, 90.0, 100.0, 40.0])
            lo, hi = bootstrap_mean_ci(expected_deltas, n_resamples=1000, seed=0)
            self.assertAlmostEqual(float(ts_fhm["ci_low"]), lo)
            self.assertAlmostEqual(float(ts_fhm["ci_high"]), hi)

            # actuator_mild TS: 0 + 10 = 10 runs, uses batch1 z_r=350.0 -> delta +20.0
            ts_am = merged[
                (merged["column"] == "walker / actuator_mild")
                & (merged["method"] == "OpTI-BFM (TS)")
                & (merged["metric"] == "stand")
            ].iloc[0]
            self.assertEqual(int(ts_am["n_runs"]), 10)
            self.assertAlmostEqual(float(ts_am["zr_iqm"]), 350.0)
            self.assertAlmostEqual(float(ts_am["delta_mean"]), 20.0)
            self.assertFalse(bool(ts_am["seed_mismatch"]))

            # Order invariance across CSV input ordering
            pd.testing.assert_frame_equal(merged, merged_rev)


if __name__ == "__main__":
    unittest.main()
