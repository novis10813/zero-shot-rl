"""Unit tests for Stage A latent-z stability evaluation and analysis script."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

import zero_shot_rl.analysis.latent_z_stability as lzs

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestAnovaVarianceDecomposition(unittest.TestCase):
    def test_zero_between_z_variance(self) -> None:
        # All 10 latents have the exact same seed pattern -> MS_B == 0, MS_W > 0
        row = np.linspace(100.0, 119.0, 20)
        mat = np.tile(row, (10, 1))
        res = lzs.anova_variance_decomposition(mat)
        self.assertAlmostEqual(res["sigma_z"], 0.0, places=10)
        self.assertAlmostEqual(res["sigma_z2"], 0.0, places=10)
        self.assertAlmostEqual(res["std_z_mean"], 0.0, places=10)
        self.assertAlmostEqual(res["icc"], 0.0, places=10)
        expected_sigma_e = float(np.std(row, ddof=1))
        self.assertAlmostEqual(res["sigma_e"], expected_sigma_e, places=8)
        self.assertAlmostEqual(res["mean"], float(np.mean(row)), places=8)

    def test_pure_between_z_variance(self) -> None:
        # Constant across eval seeds, varying across latents -> MS_W == 0, ICC == 1
        means = np.array([100.0, 200.0, 300.0, 400.0, 500.0])
        mat = np.repeat(means[:, None], 20, axis=1)
        res = lzs.anova_variance_decomposition(mat)
        expected_std = float(np.std(means, ddof=1))
        self.assertAlmostEqual(res["sigma_e"], 0.0, places=10)
        self.assertAlmostEqual(res["sigma_z"], expected_std, places=8)
        self.assertAlmostEqual(res["std_z_mean"], expected_std, places=8)
        self.assertAlmostEqual(res["icc"], 1.0, places=10)
        self.assertAlmostEqual(res["cv"], expected_std / 300.0, places=8)

    def test_mixed_variance_exact(self) -> None:
        # Exact analytical check: M=4 latents with means [10, 20, 30, 40], E=4 seeds
        # Within-z offsets [-3, -1, 1, 3] have sample variance 20/3 for every latent
        offsets = np.array([-3.0, -1.0, 1.0, 3.0])
        means = np.array([10.0, 20.0, 30.0, 40.0])
        mat = means[:, None] + offsets[None, :]
        res = lzs.anova_variance_decomposition(mat)

        expected_ms_w = float(np.var(offsets, ddof=1))  # 20 / 3
        expected_var_means = float(np.var(means, ddof=1))  # 500 / 3
        expected_ms_b = 4.0 * expected_var_means
        expected_sigma_z2 = (expected_ms_b - expected_ms_w) / 4.0
        expected_icc = expected_sigma_z2 / (expected_sigma_z2 + expected_ms_w)

        self.assertAlmostEqual(res["ms_w"], expected_ms_w, places=10)
        self.assertAlmostEqual(res["ms_b"], expected_ms_b, places=10)
        self.assertAlmostEqual(res["sigma_e2"], expected_ms_w, places=10)
        self.assertAlmostEqual(res["sigma_z2"], expected_sigma_z2, places=10)
        self.assertAlmostEqual(res["sigma_z"], math.sqrt(expected_sigma_z2), places=10)
        self.assertAlmostEqual(res["sigma_e"], math.sqrt(expected_ms_w), places=10)
        self.assertAlmostEqual(res["icc"], expected_icc, places=10)


class TestTailGeometryAndImpliedRewards(unittest.TestCase):
    def test_tail_robustness_metrics(self) -> None:
        # M = 10 -> worst 20% = 2 latents (10.0, 20.0) -> CVaR-20% = 15.0
        vals = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0])
        res = lzs.tail_robustness_metrics(vals[::-1])  # unsorted input
        self.assertAlmostEqual(res["min_z"], 10.0, places=10)
        self.assertAlmostEqual(res["cvar_20"], 15.0, places=10)
        self.assertAlmostEqual(res["median"], 55.0, places=10)
        self.assertAlmostEqual(res["iqm"], 55.0, places=10)
        self.assertAlmostEqual(res["iqr"], 45.0, places=10)

    def test_latent_geometry_identical_and_known_angle(self) -> None:
        # Identical vectors (scaled to sqrt(d)) -> cos=1, ang=0
        z_same = np.tile(np.array([1.0, 2.0, -1.0, 0.5]), (5, 1))
        g_same = lzs.latent_geometry_metrics(z_same)
        self.assertAlmostEqual(g_same["mean_pairwise_cos"], 1.0, places=10)
        self.assertAlmostEqual(g_same["angular_std_rad"], 0.0, places=10)
        self.assertAlmostEqual(g_same["angular_std_deg"], 0.0, places=10)

        # Two vectors at +/- 30 degrees around x-axis -> Fréchet mean is x-axis,
        # pairwise cos = cos(60 deg) = 0.5, angular std = 30 deg
        theta = math.radians(30.0)
        z_pair = np.array(
            [
                [math.cos(theta), math.sin(theta), 0.0],
                [math.cos(theta), -math.sin(theta), 0.0],
            ]
        )
        g_pair = lzs.latent_geometry_metrics(z_pair)
        self.assertAlmostEqual(g_pair["mean_pairwise_cos"], 0.5, places=10)
        self.assertAlmostEqual(g_pair["angular_std_deg"], 30.0, places=8)
        self.assertAlmostEqual(g_pair["angular_std_rad"], theta, places=10)

    def test_implied_reward_correlation(self) -> None:
        rng = np.random.default_rng(123)
        b_ref = rng.standard_normal((500, 8))
        z0 = rng.standard_normal(8)
        # Positive multiple gives corr == 1.0, negative multiple gives corr == -1.0
        z_pos = np.stack([z0, 2.5 * z0, 0.4 * z0], axis=0)
        res_pos = lzs.implied_reward_correlation(b_ref, z_pos)
        self.assertAlmostEqual(res_pos["mean_offdiag_corr"], 1.0, places=10)
        self.assertEqual(res_pos["corr_matrix"].shape, (3, 3))

        z_opp = np.stack([z0, -z0], axis=0)
        res_opp = lzs.implied_reward_correlation(b_ref, z_opp)
        self.assertAlmostEqual(res_opp["mean_offdiag_corr"], -1.0, places=10)


class TestManifestLoadingAndNormalization(unittest.TestCase):
    def test_method_name_normalization(self) -> None:
        self.assertEqual(lzs.normalize_method_name("直接搜 z (CMA-ES full-cov)"), "CMA-ES (z)")
        self.assertEqual(lzs.normalize_method_name("LoLA"), "LoLA (z)")
        self.assertEqual(lzs.normalize_method_name("ReLA"), "ReLA (z)")
        self.assertEqual(lzs.normalize_method_name("ANFIS (sep-CMA-ES)"), "ANFIS (sep-CMA-ES)")
        self.assertEqual(lzs.normalize_method_name("OpTI-BFM (UCB)"), "OpTI-BFM (UCB)")
        self.assertEqual(lzs.normalize_method_name("OpTI-BFM (TS)"), "OpTI-BFM (TS)")

    def test_real_t65_clean_manifests(self) -> None:
        expected_online_methods = {
            "CMA-ES (z)",
            "ANFIS (sep-CMA-ES)",
            "LoLA (z)",
            "ReLA (z)",
            "OpTI-BFM (UCB)",
            "OpTI-BFM (TS)",
        }
        expected_seeds = {f"ft{1000 + 10 * i}" for i in range(10)}

        for domain in ("walker", "quadruped", "point_mass_maze"):
            specs = lzs.load_online_manifest_specs(domain, repo_root=REPO_ROOT)
            # 6 online methods x 4 tasks x 10 finetune seeds = 240
            self.assertEqual(len(specs), 240, msg=f"Unexpected spec count for {domain}")
            methods_seen = {sp.method for sp in specs}
            self.assertEqual(methods_seen, expected_online_methods)
            self.assertTrue(all(sp.group == lzs.GROUP_PRIMARY_ONLINE for sp in specs))

            # Verify no duplicates and exact 10 seeds per (method, task)
            by_mt: dict[tuple[str, str], set[str]] = {}
            for sp in specs:
                by_mt.setdefault((sp.method, sp.task), set()).add(sp.latent_id)
            self.assertEqual(len(by_mt), 24)
            for (meth, tsk), seeds in by_mt.items():
                self.assertEqual(seeds, expected_seeds, msg=f"Missing seeds for {domain}/{meth}/{tsk}")


class TestEndToEndAnalyzeAndResume(unittest.TestCase):
    def test_resume_helper_filters_partial_latents(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "eval_episodes.csv"
            rows = []
            # Complete latent (seeds 25..29)
            for s in range(25, 30):
                rows.append(
                    {
                        "domain": "walker",
                        "group": lzs.GROUP_PRIMARY_OFFLINE,
                        "method": "Frozen FB (z_r)",
                        "task": "stand",
                        "latent_id": "ref0",
                        "eval_seed": s,
                        "episode_return": 500.0 + s,
                    }
                )
            # Partial latent (only seeds 25..26)
            for s in range(25, 27):
                rows.append(
                    {
                        "domain": "walker",
                        "group": lzs.GROUP_PRIMARY_OFFLINE,
                        "method": "Frozen FB (z_r)",
                        "task": "stand",
                        "latent_id": "ref1",
                        "eval_seed": s,
                        "episode_return": 450.0 + s,
                    }
                )
            lzs.atomic_write_csv(csv_path, lzs.EVAL_EPISODE_FIELDS, rows)
            kept, completed = lzs._load_existing_eval_rows(csv_path, list(range(25, 30)))
            self.assertEqual(len(completed), 1)
            self.assertIn(("walker", lzs.GROUP_PRIMARY_OFFLINE, "Frozen FB (z_r)", "stand", "ref0"), completed)
            self.assertEqual(len(kept), 5)

    def test_end_to_end_analyze_mode(self) -> None:
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as tmp:
            in_dir = Path(tmp) / "stage_a"
            out_dir = Path(tmp) / "summary"
            in_dir.mkdir(parents=True, exist_ok=True)

            eval_rows = []
            latents_map = {}
            implied_corr = {}

            arms = [
                (lzs.GROUP_PRIMARY_OFFLINE, "Frozen FB (z_r)", 45.0),  # > 30.0 gate
                (lzs.GROUP_PRIMARY_OFFLINE, "BLS", 20.0),
                (lzs.GROUP_PRIMARY_ONLINE, "CMA-ES (z)", 10.0),
                (lzs.GROUP_SECONDARY_BACKBONE, "Soft FB (z_r)", 15.0),
            ]
            tasks = ("stand", "walk")
            eval_seeds = list(range(25, 45))
            b_ref = rng.standard_normal((200, 12))

            for grp, meth, spread in arms:
                for task in tasks:
                    lids = [f"ref{i}" if grp != lzs.GROUP_PRIMARY_ONLINE else f"ft{1000 + 10 * i}" for i in range(10)]
                    base_dir = rng.standard_normal(12)
                    z_list = []
                    for i, lid in enumerate(lids):
                        z_vec = (base_dir + 0.05 * rng.standard_normal(12)).astype(np.float32)
                        latents_map[("walker", grp, meth, task, lid)] = z_vec
                        z_list.append(z_vec)
                        latent_mean = 500.0 + (i - 4.5) * (spread / 3.0)
                        for s in eval_seeds:
                            ret = latent_mean + float(rng.normal(0.0, 5.0))
                            eval_rows.append(
                                {
                                    "domain": "walker",
                                    "group": grp,
                                    "method": meth,
                                    "task": task,
                                    "latent_id": lid,
                                    "eval_seed": s,
                                    "episode_return": ret,
                                }
                            )
                    corr_info = lzs.implied_reward_correlation(b_ref, np.stack(z_list, axis=0))
                    implied_corr[f"walker|{grp}|{meth}|{task}"] = {
                        "domain": "walker",
                        "group": grp,
                        "method": meth,
                        "task": task,
                        "latent_ids": lids,
                        "mean_offdiag_corr": corr_info["mean_offdiag_corr"],
                        "corr_matrix": corr_info["corr_matrix"].tolist(),
                    }

            lzs.atomic_write_csv(in_dir / "eval_episodes.csv", lzs.EVAL_EPISODE_FIELDS, eval_rows)
            lzs.save_latents_bundle(in_dir, latents_map)
            lzs.atomic_write_text(in_dir / "implied_rewards_corr.json", json.dumps(implied_corr, indent=2))

            lzs.main(["--mode", "analyze", "--in-dir", str(in_dir), "--out-dir", str(out_dir)])

            expected_files = [
                "stability_per_task.csv",
                "stability_domain_summary.csv",
                "stability_report_tables.md",
                "variance_decomposition.png",
                "per_z_return_spread.png",
            ]
            for fname in expected_files:
                fpath = out_dir / fname
                self.assertTrue(fpath.exists(), msg=f"Missing output file {fname}")
                self.assertGreater(fpath.stat().st_size, 0, msg=f"Empty output file {fname}")

            with open(out_dir / "stability_domain_summary.csv", newline="", encoding="utf-8") as f:
                dom_rows = list(csv.DictReader(f))
            self.assertEqual(len(dom_rows), 4)
            by_method = {r["method"]: r for r in dom_rows}
            self.assertEqual(by_method["Soft FB (z_r)"]["group"], lzs.GROUP_SECONDARY_BACKBONE)
            self.assertEqual(by_method["BLS"]["group"], lzs.GROUP_PRIMARY_OFFLINE)

            md_text = (out_dir / "stability_report_tables.md").read_text(encoding="utf-8")
            self.assertIn("Stage A -> Stage B Gate", md_text)
            self.assertIn("Secondary (Backbone Reference)", md_text)
            self.assertIn("TRIGGERED", md_text)



class TestTasksFilterAndMergeRoundtrip(unittest.TestCase):
    def test_resolve_domain_tasks_and_manifest_filtering(self) -> None:
        self.assertEqual(
            lzs.resolve_domain_tasks("walker", ["walk", "stand"]),
            ["stand", "walk"],
        )
        with self.assertRaises(ValueError):
            lzs.resolve_domain_tasks("walker", ["nonexistent_task"])
        with self.assertRaises(ValueError):
            lzs.resolve_domain_tasks("walker", ["stand", "bad_task"], strict_unknown=True)

        specs = lzs.load_online_manifest_specs("walker", repo_root=REPO_ROOT, tasks=["stand", "flip"])
        # 6 online methods x 2 tasks x 10 seeds = 120
        self.assertEqual(len(specs), 120)
        self.assertEqual({sp.task for sp in specs}, {"stand", "flip"})

    def test_merge_shards_and_analyze_roundtrip(self) -> None:
        rng = np.random.default_rng(19)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard1 = root / "shard_stand"
            shard2 = root / "shard_walk"
            merged = root / "merged"
            summary = root / "summary"

            arms = [
                (lzs.GROUP_PRIMARY_OFFLINE, "Frozen FB (z_r)"),
                (lzs.GROUP_PRIMARY_ONLINE, "CMA-ES (z)"),
                (lzs.GROUP_SECONDARY_BACKBONE, "Soft FB (z_r)"),
            ]
            eval_seeds = list(range(25, 35))
            b_ref = rng.standard_normal((120, 8))

            def _write_shard(shard_dir: Path, task: str, duplicate_row: dict | None = None) -> dict:
                shard_dir.mkdir(parents=True, exist_ok=True)
                rows = []
                latents = {}
                corr = {}
                for grp, meth in arms:
                    lids = [f"ref{i}" if grp != lzs.GROUP_PRIMARY_ONLINE else f"ft{1000 + 10 * i}" for i in range(5)]
                    base = rng.standard_normal(8)
                    zs = []
                    for i, lid in enumerate(lids):
                        z_vec = (base + 0.05 * rng.standard_normal(8)).astype(np.float32)
                        latents[("walker", grp, meth, task, lid)] = z_vec
                        zs.append(z_vec)
                        for s in eval_seeds:
                            rows.append(
                                {
                                    "domain": "walker",
                                    "group": grp,
                                    "method": meth,
                                    "task": task,
                                    "latent_id": lid,
                                    "eval_seed": s,
                                    "episode_return": 400.0 + 10.0 * i + float(rng.normal(0.0, 2.0)),
                                }
                            )
                    cinfo = lzs.implied_reward_correlation(b_ref, np.stack(zs, axis=0))
                    corr[f"walker|{grp}|{meth}|{task}"] = {
                        "domain": "walker",
                        "group": grp,
                        "method": meth,
                        "task": task,
                        "latent_ids": lids,
                        "mean_offdiag_corr": cinfo["mean_offdiag_corr"],
                        "corr_matrix": cinfo["corr_matrix"].tolist(),
                    }
                if duplicate_row is not None:
                    rows.append(dict(duplicate_row))
                lzs.atomic_write_csv(shard_dir / "eval_episodes.csv", lzs.EVAL_EPISODE_FIELDS, rows)
                lzs.save_latents_bundle(shard_dir, latents)
                lzs.atomic_write_text(shard_dir / "implied_rewards_corr.json", json.dumps(corr, indent=2))
                lzs.atomic_write_text(
                    shard_dir / "metadata.json",
                    json.dumps({"domains": ["walker"], "tasks": [task]}, indent=2),
                )
                return rows[0]

            first_row = _write_shard(shard1, "stand")
            # Include an overlapping duplicate row from shard1 to verify deduplication
            _write_shard(shard2, "walk", duplicate_row=first_row)

            lzs.main(
                [
                    "--mode",
                    "merge",
                    "--in-dirs",
                    str(shard1),
                    str(shard2),
                    "--out-dir",
                    str(merged),
                ]
            )

            # Expected unique rows: 2 tasks x 3 arms x 5 latents x 10 seeds = 300
            with open(merged / "eval_episodes.csv", newline="", encoding="utf-8") as f:
                merged_rows = list(csv.DictReader(f))
            self.assertEqual(len(merged_rows), 300)
            merged_meta = json.loads((merged / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(len(merged_meta["shards"]), 2)
            self.assertEqual(merged_meta["n_episode_rows"], 300)
            self.assertEqual(merged_meta["n_latents"], 30)
            self.assertEqual(merged_meta["n_implied_corr_entries"], 6)

            # Run --mode analyze directly on merged directory
            lzs.main(["--mode", "analyze", "--in-dir", str(merged), "--out-dir", str(summary)])
            with open(summary / "stability_per_task.csv", newline="", encoding="utf-8") as f:
                per_task = list(csv.DictReader(f))
            self.assertEqual(len(per_task), 6)
            self.assertEqual({r["task"] for r in per_task}, {"stand", "walk"})
            self.assertTrue((summary / "variance_decomposition.png").exists())
            self.assertTrue((summary / "per_z_return_spread.png").exists())



    def test_merge_heterogeneous_latent_dims_and_legacy_single_z_compat(self) -> None:
        rng = np.random.default_rng(29)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard_walker = root / "shard_walker_d50"
            shard_maze = root / "shard_maze_d100"
            merged = root / "merged"
            summary = root / "summary"

            eval_seeds = list(range(25, 31))

            def _write_legacy_shard(shard_dir: Path, domain: str, task: str, dz: int) -> None:
                shard_dir.mkdir(parents=True, exist_ok=True)
                rows = []
                z_list = []
                idx_entries = []
                b_ref = rng.standard_normal((150, dz))
                base = rng.standard_normal(dz)
                lids = [f"ref{i}" for i in range(4)]
                for i, lid in enumerate(lids):
                    z_vec = (base + 0.05 * rng.standard_normal(dz)).astype(np.float32)
                    z_list.append(z_vec)
                    # Intentionally write legacy format (single "Z" array, no "array_key")
                    idx_entries.append(
                        {
                            "domain": domain,
                            "group": lzs.GROUP_PRIMARY_OFFLINE,
                            "method": "Frozen FB (z_r)",
                            "task": task,
                            "latent_id": lid,
                            "row_index": i,
                        }
                    )
                    for s in eval_seeds:
                        rows.append(
                            {
                                "domain": domain,
                                "group": lzs.GROUP_PRIMARY_OFFLINE,
                                "method": "Frozen FB (z_r)",
                                "task": task,
                                "latent_id": lid,
                                "eval_seed": s,
                                "episode_return": 300.0 + 15.0 * i + float(rng.normal(0.0, 2.0)),
                            }
                        )
                cinfo = lzs.implied_reward_correlation(b_ref, np.stack(z_list, axis=0))
                corr = {
                    f"{domain}|{lzs.GROUP_PRIMARY_OFFLINE}|Frozen FB (z_r)|{task}": {
                        "domain": domain,
                        "group": lzs.GROUP_PRIMARY_OFFLINE,
                        "method": "Frozen FB (z_r)",
                        "task": task,
                        "latent_ids": lids,
                        "mean_offdiag_corr": cinfo["mean_offdiag_corr"],
                        "corr_matrix": cinfo["corr_matrix"].tolist(),
                    }
                }
                lzs.atomic_write_csv(shard_dir / "eval_episodes.csv", lzs.EVAL_EPISODE_FIELDS, rows)
                np.savez(shard_dir / "latents.npz", Z=np.stack(z_list, axis=0))
                lzs.atomic_write_text(shard_dir / "latents_index.json", json.dumps(idx_entries, indent=2))
                lzs.atomic_write_text(shard_dir / "implied_rewards_corr.json", json.dumps(corr, indent=2))
                lzs.atomic_write_text(
                    shard_dir / "metadata.json",
                    json.dumps({"domains": [domain], "tasks": [task]}, indent=2),
                )

            _write_legacy_shard(shard_walker, "walker", "stand", dz=50)
            _write_legacy_shard(shard_maze, "point_mass_maze", "reach_top_left", dz=100)

            lzs.main(
                [
                    "--mode",
                    "merge",
                    "--in-dirs",
                    str(shard_walker),
                    str(shard_maze),
                    "--out-dir",
                    str(merged),
                ]
            )

            loaded = lzs.load_latents_bundle(merged)
            self.assertEqual(len(loaded), 8)
            self.assertEqual(loaded[("walker", lzs.GROUP_PRIMARY_OFFLINE, "Frozen FB (z_r)", "stand", "ref0")].shape, (50,))
            self.assertEqual(
                loaded[("point_mass_maze", lzs.GROUP_PRIMARY_OFFLINE, "Frozen FB (z_r)", "reach_top_left", "ref0")].shape,
                (100,),
            )

            lzs.main(["--mode", "analyze", "--in-dir", str(merged), "--out-dir", str(summary)])
            with open(summary / "stability_per_task.csv", newline="", encoding="utf-8") as f:
                per_task = list(csv.DictReader(f))
            self.assertEqual(len(per_task), 2)
            self.assertEqual({r["domain"] for r in per_task}, {"walker", "point_mass_maze"})
            for r in per_task:
                self.assertTrue(np.isfinite(float(r["mean_pairwise_cos"])))
                self.assertTrue(np.isfinite(float(r["mean_implied_reward_corr"])))


if __name__ == "__main__":
    unittest.main()
