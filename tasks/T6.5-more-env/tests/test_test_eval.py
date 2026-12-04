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
    def test_per_env_and_overview_tables(self) -> None:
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
            # per-run avg deltas: 10.0, 12.5, 15.0, 17.5 -> mean +13.75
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

            per_env, overview = summarize_test_eval_tables([csv_path], n_resamples=2000, seed=0)

            # Check Frozen FB z_r avg on walker / clean: (500+300+100+300)/4 = 300.0
            zr_avg = overview[(overview["column"] == "walker / clean") & (overview["method"] == "Frozen FB z_r")].iloc[0]
            self.assertAlmostEqual(float(zr_avg["abs_mean"]), 300.0)
            self.assertTrue(pd.isna(zr_avg["delta_mean"]))
            self.assertEqual(zr_avg["cell"], "300.0")

            zr_stand = per_env[
                (per_env["column"] == "walker / clean")
                & (per_env["method"] == "Frozen FB z_r")
                & (per_env["metric"] == "stand")
            ].iloc[0]
            self.assertAlmostEqual(float(zr_stand["abs_mean"]), 500.0)
            self.assertTrue(pd.isna(zr_stand["delta_mean"]))
            self.assertEqual(zr_stand["cell"], "500.0")

            # Check Soft FB delta on walker / clean: +20.0 on every task -> avg +20.0
            sfb_avg = overview[(overview["column"] == "walker / clean") & (overview["method"] == "Soft FB")].iloc[0]
            self.assertAlmostEqual(float(sfb_avg["delta_mean"]), 20.0)
            self.assertTrue(pd.isna(sfb_avg["ci_low"]))

            # Check Soft FB delta on quadruped / clean: -100.0 on every task
            sfb_q = overview[(overview["column"] == "quadruped / clean") & (overview["method"] == "Soft FB")].iloc[0]
            self.assertAlmostEqual(float(sfb_q["delta_mean"]), -100.0)

            # Check online CMA-ES stand & avg with bootstrap CI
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
            self.assertFalse(bool(cma_stand["seed_mismatch"]))

            cma_avg = overview[
                (overview["column"] == "walker / clean")
                & (overview["method"] == "直接搜 z (CMA-ES full-cov)")
            ].iloc[0]
            self.assertAlmostEqual(float(cma_avg["delta_mean"]), 13.75)
            self.assertIn("4/10", str(cma_avg["cell"]))

            # Check Markdown output contains overview + all 7 environment sections and no seed_mismatch warning
            md = to_markdown_test_eval_tables(per_env, overview)
            self.assertIn("## 總表（各環境任務差值平均）", md)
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

            per_env, overview = summarize_test_eval_tables([csv_path], n_resamples=200, seed=0)
            bls_rows = per_env[
                (per_env["column"] == "walker / clean") & (per_env["method"] == "BLS")
            ].set_index("metric")
            self.assertTrue(bool(bls_rows.loc["stand", "seed_mismatch"]))
            self.assertFalse(bool(bls_rows.loc["walk", "seed_mismatch"]))
            self.assertFalse(bool(bls_rows.loc["run", "seed_mismatch"]))
            self.assertFalse(bool(bls_rows.loc["flip", "seed_mismatch"]))
            self.assertTrue(bool(bls_rows.loc["平均", "seed_mismatch"]))

            bls_ov = overview[
                (overview["column"] == "walker / clean") & (overview["method"] == "BLS")
            ].iloc[0]
            self.assertTrue(bool(bls_ov["seed_mismatch"]))

            md = to_markdown_test_eval_tables(per_env, overview)
            self.assertIn("seed_mismatch=True", md)
            self.assertIn("walker / clean / BLS (stand)", md)
            self.assertNotIn("walker / clean / BLS (walk)", md)


if __name__ == "__main__":
    unittest.main()
