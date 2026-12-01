"""Summarize T6.5-more-env Stage 1 (FB pretraining) and Stage 1.5 (clean env z search) results.

Usage (repo root):
    PYTHONPATH=.:tasks/T6.5-more-env uv run python -m analyze.summarize
"""

from argparse import ArgumentParser
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from analysis.table6_aggregate import aggregate as table6_aggregate
from analysis.table6_aggregate import iqm

DOMAIN_TASKS: Dict[str, Tuple[str, ...]] = {
    "point_mass_maze": (
        "reach_top_left",
        "reach_top_right",
        "reach_bottom_left",
        "reach_bottom_right",
    ),
    "quadruped": ("stand", "jump", "roll", "roll_fast"),
}

DOMAIN_ORDER: Tuple[str, ...] = ("point_mass_maze", "quadruped")

WALKER_TASKS: Tuple[str, ...] = ("stand", "walk", "run", "flip")

SOFTFB_DOMAIN_ORDER: Tuple[str, ...] = ("walker", "quadruped", "point_mass_maze")
ALL_DOMAIN_TASKS: Dict[str, Tuple[str, ...]] = {
    "walker": WALKER_TASKS,
    **DOMAIN_TASKS,
}

# Exact DiCOS model directories recorded in /tmp/orchestrator/softfb-logs/soft_fb_<domain>_s<seed>.log.
DICOS_SOFTFB_MODEL_DIRS: Dict[Tuple[str, int], str] = {
    ("walker", 0): "/ceph/sharedfs/work/IDLAB/zhizhongz895253/zsrl-t65/runs/soft_fb_walker_s0/agents/soft_fb/saved_models/local-run-Y-11-30-08-25-18",
    ("walker", 1): "/ceph/sharedfs/work/IDLAB/zhizhongz895253/zsrl-t65/runs/soft_fb_walker_s1/agents/soft_fb/saved_models/local-run-Y-11-30-08-25-16",
    ("walker", 2): "/ceph/sharedfs/work/IDLAB/zhizhongz895253/zsrl-t65/runs/soft_fb_walker_s2/agents/soft_fb/saved_models/local-run-Y-11-30-08-25-16",
    ("walker", 3): "/ceph/sharedfs/work/IDLAB/zhizhongz895253/zsrl-t65/runs/soft_fb_walker_s3/agents/soft_fb/saved_models/local-run-Y-11-30-08-25-16",
    ("walker", 4): "/ceph/sharedfs/work/IDLAB/zhizhongz895253/zsrl-t65/runs/soft_fb_walker_s4/agents/soft_fb/saved_models/local-run-Y-11-30-10-04-00",
    ("quadruped", 0): "/ceph/sharedfs/work/IDLAB/zhizhongz895253/zsrl-t65/runs/soft_fb_quadruped_s0/agents/soft_fb/saved_models/local-run-Y-11-30-10-10-56",
    ("quadruped", 1): "/ceph/sharedfs/work/IDLAB/zhizhongz895253/zsrl-t65/runs/soft_fb_quadruped_s1/agents/soft_fb/saved_models/local-run-Y-11-30-10-22-56",
    ("quadruped", 2): "/ceph/sharedfs/work/IDLAB/zhizhongz895253/zsrl-t65/runs/soft_fb_quadruped_s2/agents/soft_fb/saved_models/local-run-Y-11-30-10-22-59",
    ("quadruped", 3): "/ceph/sharedfs/work/IDLAB/zhizhongz895253/zsrl-t65/runs/soft_fb_quadruped_s3/agents/soft_fb/saved_models/local-run-Y-11-30-10-37-46",
    ("quadruped", 4): "/ceph/sharedfs/work/IDLAB/zhizhongz895253/zsrl-t65/runs/soft_fb_quadruped_s4/agents/soft_fb/saved_models/local-run-Y-11-30-12-27-58",
    ("point_mass_maze", 0): "/ceph/sharedfs/work/IDLAB/zhizhongz895253/zsrl-t65/runs/soft_fb_point_mass_maze_s0/agents/soft_fb/saved_models/local-run-Y-11-30-12-26-58",
    ("point_mass_maze", 1): "/ceph/sharedfs/work/IDLAB/zhizhongz895253/zsrl-t65/runs/soft_fb_point_mass_maze_s1/agents/soft_fb/saved_models/local-run-Y-11-30-12-27-08",
    ("point_mass_maze", 2): "/ceph/sharedfs/work/IDLAB/zhizhongz895253/zsrl-t65/runs/soft_fb_point_mass_maze_s2/agents/soft_fb/saved_models/local-run-Y-11-30-13-49-49",
    ("point_mass_maze", 3): "/ceph/sharedfs/work/IDLAB/zhizhongz895253/zsrl-t65/runs/soft_fb_point_mass_maze_s3/agents/soft_fb/saved_models/local-run-Y-11-30-13-49-49",
    ("point_mass_maze", 4): "/ceph/sharedfs/work/IDLAB/zhizhongz895253/zsrl-t65/runs/soft_fb_point_mass_maze_s4/agents/soft_fb/saved_models/local-run-Y-11-30-15-32-50",
}

ALGO_ORDER: Tuple[Tuple[str, str], ...] = (
    ("cmaes_z", "CMA-ES (full-cov)"),
    ("cem_z", "CEM"),
    ("lola_z", "LoLA"),
    ("rela_z", "ReLA"),
)


def select_best_step(per_step: np.ndarray, steps: Union[pd.Index, np.ndarray, Sequence[int]]) -> int:
    """Return index of max per_step among steps > 0 (excludes unchanged step 0)."""
    steps_arr = np.asarray(steps)
    valid = np.flatnonzero(steps_arr > 0)
    if valid.size == 0:
        raise ValueError("No evaluation steps > 0 available for selection")
    return int(valid[int(np.argmax(per_step[valid]))])


def _load_stage1_runs(
    train_dir: Path,
    domain: str,
    file_prefix: str = "eval_fb",
    tasks_map: Dict[str, Tuple[str, ...]] = DOMAIN_TASKS,
) -> Tuple[List[Path], pd.Index, np.ndarray]:
    """Load per-seed Stage 1 eval CSVs for a domain into [seeds, steps, tasks]."""
    tasks = list(tasks_map[domain])
    csv_paths = sorted(train_dir.glob(f"{file_prefix}_{domain}_s*.csv"))
    if not csv_paths:
        return [], pd.Index([]), np.empty((0, 0, len(tasks)), dtype=np.float64)
    runs = [pd.read_csv(p).set_index("step")[tasks] for p in csv_paths]
    steps = runs[0].index
    assert all(r.index.equals(steps) for r in runs), (
        f"{domain}: Stage 1 runs must share eval steps"
    )
    arr = np.stack([r.to_numpy(dtype=np.float64) for r in runs])
    return csv_paths, steps, arr


def _summarize_stage1_domain(
    train_dir: Path,
    domain_order: Sequence[str],
    file_prefix: str = "eval_fb",
    tasks_map: Dict[str, Tuple[str, ...]] = DOMAIN_TASKS,
) -> pd.DataFrame:
    """Aggregate Stage 1 pretraining eval CSVs per domain using Table-6 IQM."""
    rows: List[Dict[str, object]] = []
    for domain in domain_order:
        tasks = list(tasks_map[domain])
        csv_paths, steps, arr = _load_stage1_runs(
            train_dir, domain, file_prefix=file_prefix, tasks_map=tasks_map
        )
        if not csv_paths:
            continue
        per_step = table6_aggregate(arr)
        best = int(np.argmax(per_step))

        seed_iqms = [iqm(arr[s, best]) for s in range(len(csv_paths))]
        best_seed_idx = int(np.argmax(seed_iqms))
        best_seed_name = csv_paths[best_seed_idx].stem.split("_s")[-1]

        row: Dict[str, object] = {
            "domain": domain,
            "n_seeds": len(csv_paths),
            "selected_step": int(steps[best]),
            "select_iqm": float(per_step[best]),
            "final_step_iqm": float(per_step[-1]),
            "best_seed": int(best_seed_name) if best_seed_name.isdigit() else best_seed_name,
            "best_seed_iqm": float(seed_iqms[best_seed_idx]),
        }
        for i, task in enumerate(tasks):
            row[f"task{i + 1}_name"] = task
            row[f"task{i + 1}_score"] = float(arr[:, best, i].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _summarize_stage1_per_seed(
    train_dir: Path,
    domain_order: Sequence[str],
    file_prefix: str = "eval_fb",
    tasks_map: Dict[str, Tuple[str, ...]] = DOMAIN_TASKS,
) -> pd.DataFrame:
    """Summarize per-seed Stage 1 scores at the domain-selected step and final step."""
    rows: List[Dict[str, object]] = []
    for domain in domain_order:
        tasks = list(tasks_map[domain])
        csv_paths, steps, arr = _load_stage1_runs(
            train_dir, domain, file_prefix=file_prefix, tasks_map=tasks_map
        )
        if not csv_paths:
            continue
        per_step = table6_aggregate(arr)
        best = int(np.argmax(per_step))

        for s_idx, csv_path in enumerate(csv_paths):
            seed_str = csv_path.stem.split("_s")[-1]
            seed_val: object = int(seed_str) if seed_str.isdigit() else seed_str
            per_step_seed = np.array([iqm(arr[s_idx, t]) for t in range(len(steps))])
            self_best = int(np.argmax(per_step_seed))

            row: Dict[str, object] = {
                "domain": domain,
                "seed": seed_val,
                "selected_step": int(steps[best]),
                "selected_step_iqm": float(iqm(arr[s_idx, best])),
                "final_step_iqm": float(iqm(arr[s_idx, -1])),
                "self_best_step": int(steps[self_best]),
                "self_best_iqm": float(per_step_seed[self_best]),
            }
            for i, task in enumerate(tasks):
                row[f"task{i + 1}_name"] = task
                row[f"task{i + 1}_score"] = float(arr[s_idx, best, i])
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_stage1(fb_train_dir: Path) -> pd.DataFrame:
    """Aggregate Stage 1 FB pretraining eval CSVs using Table-6 IQM."""
    return _summarize_stage1_domain(fb_train_dir, DOMAIN_ORDER)


def summarize_stage1_seeds(fb_train_dir: Path) -> pd.DataFrame:
    """Summarize per-seed Stage 1 scores at the domain-selected step and final step."""
    return _summarize_stage1_per_seed(fb_train_dir, DOMAIN_ORDER)


def _dicos_softfb_checkpoint_path(domain: str, best_seed: object, selected_step: int) -> str:
    """Resolve the DiCOS checkpoint path for a selected Soft FB (domain, seed, step)."""
    if not isinstance(best_seed, (int, np.integer)):
        return ""
    model_dir = DICOS_SOFTFB_MODEL_DIRS.get((domain, int(best_seed)))
    return f"{model_dir}/{int(selected_step)}.pt" if model_dir else ""


def summarize_frozen_fb_references(
    inputs_dir: Path,
    t61_inputs_dir: Optional[Path] = Path("tasks/T6.1-ood-fuzzy/data/inputs"),
) -> pd.DataFrame:
    """Collect Frozen FB (z_r) reference IQMs per domain with source, device, and eval protocol."""
    rows: List[Dict[str, object]] = []

    def _append_ref(
        domain: str,
        label: str,
        checkpoint: str,
        iqm_val: float,
        task_vals: Sequence[float],
        source: str,
        device: str,
        protocol: str,
        is_primary: bool,
    ) -> None:
        tasks = list(ALL_DOMAIN_TASKS[domain])
        row: Dict[str, object] = {
            "domain": domain,
            "reference": label,
            "checkpoint": checkpoint,
            "all_task_iqm": float(iqm_val),
            "source": source,
            "device": device,
            "protocol": protocol,
            "is_primary": is_primary,
        }
        for i, t in enumerate(tasks):
            row[f"task{i + 1}_name"] = t
            row[f"task{i + 1}_score"] = float(task_vals[i])
        rows.append(row)

    walker_bls_csv = inputs_dir / "walker" / "bls" / "main" / "eval_episodes.csv"
    if walker_bls_csv.exists():
        df_wb = pd.read_csv(walker_bls_csv)
        t_iqms = [
            float(iqm(df_wb[(df_wb["task"] == t) & (df_wb["method"] == "z_r")]["return"].to_numpy(dtype=np.float64)))
            for t in WALKER_TASKS
        ]
        all_iqm = float(table6_aggregate(np.asarray(t_iqms, dtype=np.float64).reshape(1, 1, len(WALKER_TASKS)))[0])
        _append_ref(
            "walker",
            "Frozen FB (z_r) (T6.5 BLS)",
            "660000.pt (T4.1.3.1 zero-shot-rl-297)",
            all_iqm,
            t_iqms,
            "data/inputs/walker/bls/main/eval_episodes.csv",
            "idlab1 GPU0 (cuda)",
            "zero_shot_rl.eval.bls_z (20 envs seeds 5..24, batch 2)",
            True,
        )

    if t61_inputs_dir is not None:
        t61_csv = t61_inputs_dir / "frozen_fb" / "clean" / "frozen_fb_clean" / "table6.csv"
        if t61_csv.exists():
            t61_df = pd.read_csv(t61_csv).set_index("step")[list(WALKER_TASKS)]
            t_vals = t61_df.iloc[0].to_numpy(dtype=np.float64)
            all_iqm = float(table6_aggregate(t_vals.reshape(1, 1, len(WALKER_TASKS)))[0])
            _append_ref(
                "walker",
                "Frozen FB (z_r) (T6.1)",
                "660000.pt (T4.1.3.1 zero-shot-rl-297)",
                all_iqm,
                t_vals.tolist(),
                str(t61_csv),
                "idlab (unrecorded in config_resolved.yaml)",
                "zero_shot_rl.finetune.anfis_z --eval_zr_only (20 envs seeds 5..24, batch 1)",
                False,
            )

    for domain, ckpt_name in (
        ("quadruped", "quadruped_s3_220000.pt"),
        ("point_mass_maze", "point_mass_maze_s2_840000.pt"),
    ):
        tasks = list(DOMAIN_TASKS[domain])
        for cond, label, device, protocol, is_primary in (
            (
                "lola_z",
                "Frozen FB (z_r) (Stage 1.5 LoLA baseline)",
                "idlab1 GPU0 (cuda)",
                "zero_shot_rl.finetune.anfis_z baseline_table6 (20 envs seeds 5..24, batch 1)",
                True,
            ),
            (
                "cmaes_z",
                "Frozen FB (z_r) (Stage 1.5 CMA-ES/CEM/BLS baseline)",
                "idlab1 CPU (--device cpu)",
                "zero_shot_rl.finetune.anfis_z baseline_table6 (20 envs seeds 5..24, batch 1)",
                False,
            ),
        ):
            seed_dirs = sorted((inputs_dir / domain / cond).glob("ft*"))
            base_runs = [
                pd.read_csv(d / "baseline_table6.csv").set_index("step")[tasks]
                for d in seed_dirs
                if (d / "baseline_table6.csv").exists()
            ]
            if not base_runs:
                continue
            base_arr = np.stack([b.to_numpy(dtype=np.float64) for b in base_runs])
            all_iqm = float(table6_aggregate(base_arr)[0])
            t_means = base_arr.mean(axis=0)[0].tolist()
            _append_ref(
                domain,
                label,
                ckpt_name,
                all_iqm,
                t_means,
                f"data/inputs/{domain}/{cond}/ft*/baseline_table6.csv",
                device,
                protocol,
                is_primary,
            )

    return pd.DataFrame(rows)


def summarize_softfb_stage1(
    softfb_train_dir: Path,
    inputs_dir: Optional[Path] = None,
    t61_inputs_dir: Optional[Path] = Path("tasks/T6.1-ood-fuzzy/data/inputs"),
) -> pd.DataFrame:
    """Aggregate Stage 1 Soft FB pretraining CSVs using Table-6 IQM across all 3 domains."""
    df = _summarize_stage1_domain(
        softfb_train_dir,
        SOFTFB_DOMAIN_ORDER,
        file_prefix="eval_soft_fb",
        tasks_map=ALL_DOMAIN_TASKS,
    )
    if df.empty:
        return df

    df["dicos_checkpoint_path"] = [
        _dicos_softfb_checkpoint_path(str(r["domain"]), r["best_seed"], int(r["selected_step"]))
        for _, r in df.iterrows()
    ]

    refs = summarize_frozen_fb_references(inputs_dir, t61_inputs_dir) if inputs_dir else pd.DataFrame()
    primary_map: Dict[str, pd.Series] = {}
    if not refs.empty:
        for _, r in refs[refs["is_primary"]].iterrows():
            primary_map[str(r["domain"])] = r

    ref_iqms, ref_sources, ref_devices, ref_protocols = [], [], [], []
    for _, r in df.iterrows():
        ref = primary_map.get(str(r["domain"]))
        if ref is None:
            ref_iqms.append(float("nan"))
            ref_sources.append("")
            ref_devices.append("")
            ref_protocols.append("")
        else:
            ref_iqms.append(float(ref["all_task_iqm"]))
            ref_sources.append(str(ref["source"]))
            ref_devices.append(str(ref["device"]))
            ref_protocols.append(str(ref["protocol"]))

    df["frozen_fb_zr_iqm"] = ref_iqms
    df["frozen_fb_zr_source"] = ref_sources
    df["frozen_fb_zr_device"] = ref_devices
    df["frozen_fb_zr_protocol"] = ref_protocols
    return df


def summarize_softfb_stage1_seeds(softfb_train_dir: Path) -> pd.DataFrame:
    """Summarize per-seed Soft FB Stage 1 scores at the domain-selected step and final step."""
    return _summarize_stage1_per_seed(
        softfb_train_dir,
        SOFTFB_DOMAIN_ORDER,
        file_prefix="eval_soft_fb",
        tasks_map=ALL_DOMAIN_TASKS,
    )


def summarize_stage15(inputs_dir: Path) -> pd.DataFrame:
    """Aggregate Stage 1.5 clean-env z search runs using Table-6 IQM."""
    rows: List[Dict[str, object]] = []
    for domain in DOMAIN_ORDER:
        tasks = list(DOMAIN_TASKS[domain])
        for cond, algo_label in ALGO_ORDER:
            seed_dirs = sorted((inputs_dir / domain / cond).glob("ft*"))
            valid_dirs = [d for d in seed_dirs if (d / "table6.csv").exists()]
            if not valid_dirs:
                continue
            runs = [pd.read_csv(d / "table6.csv").set_index("step")[tasks] for d in valid_dirs]
            steps = runs[0].index
            assert all(r.index.equals(steps) for r in runs), (
                f"{domain}/{cond}: runs must share eval steps"
            )
            arr = np.stack([r.to_numpy(dtype=np.float64) for r in runs])  # [seeds, steps, tasks]
            per_step = table6_aggregate(arr)
            best = select_best_step(per_step, steps)

            base_runs = [
                pd.read_csv(d / "baseline_table6.csv").set_index("step")[tasks]
                for d in valid_dirs
                if (d / "baseline_table6.csv").exists()
            ]
            if len(base_runs) == len(valid_dirs):
                base_arr = np.stack([b.to_numpy(dtype=np.float64) for b in base_runs])
                baseline_iqm = float(table6_aggregate(base_arr)[0])
            else:
                baseline_iqm = float("nan")

            seeds_str = ",".join(d.name.removeprefix("ft") for d in valid_dirs)
            row: Dict[str, object] = {
                "domain": domain,
                "condition": cond,
                "algo": algo_label,
                "search_space": "z",
                "n_seeds": len(valid_dirs),
                "seeds": seeds_str,
                "baseline_iqm": baseline_iqm,
                "selected_step": int(steps[best]),
                "select_iqm": float(per_step[best]),
                "final_step_iqm": float(per_step[-1]),
                "delta_select": float(per_step[best] - baseline_iqm),
                "delta_final": float(per_step[-1] - baseline_iqm),
            }
            for i, task in enumerate(tasks):
                row[f"task{i + 1}_name"] = task
                row[f"task{i + 1}_select"] = float(arr[:, best, i].mean())
                row[f"task{i + 1}_final"] = float(arr[:, -1, i].mean())
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_maze_baselines(fb_train_dir: Path, inputs_dir: Path) -> pd.DataFrame:
    """Compare point_mass_maze zero-shot z_goal (Stage 1) and z_r (Stage 1.5) baselines."""
    tasks = list(DOMAIN_TASKS["point_mass_maze"])
    rows: List[Dict[str, object]] = []

    csv_paths, steps, arr = _load_stage1_runs(fb_train_dir, "point_mass_maze")
    if csv_paths:
        per_step = table6_aggregate(arr)
        best = int(np.argmax(per_step))
        seed_iqms = [iqm(arr[s, best]) for s in range(len(csv_paths))]
        best_seed_idx = int(np.argmax(seed_iqms))
        best_seed_name = csv_paths[best_seed_idx].stem.split("_s")[-1]
        task_vals = arr[best_seed_idx, best]
        rows.append({
            "baseline": "Zero-shot z_goal (upstream)",
            "source": f"fb_train (seed {best_seed_name}, step {int(steps[best])})",
            "n_seeds": 1,
            "iqm": float(iqm(task_vals)),
            "mean": float(task_vals.mean()),
            **{t: float(task_vals[i]) for i, t in enumerate(tasks)},
        })

    for cond, algo_label in ALGO_ORDER:
        seed_dirs = sorted((inputs_dir / "point_mass_maze" / cond).glob("ft*"))
        base_runs = [
            pd.read_csv(d / "baseline_table6.csv").set_index("step")[tasks]
            for d in seed_dirs
            if (d / "baseline_table6.csv").exists()
        ]
        if not base_runs:
            continue
        base_arr = np.stack([b.to_numpy(dtype=np.float64) for b in base_runs])
        task_means = base_arr.mean(axis=0)[0]
        rows.append({
            "baseline": f"Zero-shot z_r ({algo_label})",
            "source": f"inputs/point_mass_maze/{cond}",
            "n_seeds": len(base_runs),
            "iqm": float(table6_aggregate(base_arr)[0]),
            "mean": float(task_means.mean()),
            **{t: float(task_means[i]) for i, t in enumerate(tasks)},
        })

    return pd.DataFrame(rows)


def to_markdown_stage1(df: pd.DataFrame) -> str:
    """Format Stage 1 summary DataFrame as a Markdown table."""
    lines = [
        "| Domain | Seeds | Selected step | Select IQM | Final step IQM (1M) | Best seed | Best seed IQM |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['domain']} | {int(r['n_seeds'])} | {int(r['selected_step']):,} | "
            f"{r['select_iqm']:.1f} | {r['final_step_iqm']:.1f} | "
            f"{r['best_seed']} | {r['best_seed_iqm']:.1f} |"
        )
    return "\n".join(lines) + "\n"


def _format_stage1_seeds_md(
    df: pd.DataFrame,
    domain_order: Sequence[str],
    tasks_map: Dict[str, Tuple[str, ...]],
) -> str:
    """Format Stage 1 per-seed DataFrame as per-domain Markdown tables."""
    sections: List[str] = []
    for domain in domain_order:
        sub = df[df["domain"] == domain]
        if sub.empty:
            continue
        tasks = list(tasks_map[domain])
        sel_step = int(sub.iloc[0]["selected_step"])
        header = (
            f"### {domain} (selected step {sel_step:,})\n\n"
            f"| Seed | Selected step IQM | Final step IQM (1M) | Self-best step | Self-best IQM | "
            + " | ".join(tasks)
            + " |\n|---:|---:|---:|---:|---:|"
            + "|".join("---:" for _ in tasks)
            + "|"
        )
        lines = [header]
        for _, r in sub.iterrows():
            task_vals = " | ".join(f"{r[f'task{i + 1}_score']:.1f}" for i in range(len(tasks)))
            lines.append(
                f"| {r['seed']} | {r['selected_step_iqm']:.1f} | {r['final_step_iqm']:.1f} | "
                f"{int(r['self_best_step']):,} | {r['self_best_iqm']:.1f} | {task_vals} |"
            )
        sections.append("\n".join(lines))
    return "\n\n".join(sections) + ("\n" if sections else "")


def to_markdown_stage1_seeds(df: pd.DataFrame) -> str:
    """Format Stage 1 per-seed DataFrame as per-domain Markdown tables."""
    return _format_stage1_seeds_md(df, DOMAIN_ORDER, DOMAIN_TASKS)


def to_markdown_stage15(df: pd.DataFrame) -> str:
    """Format Stage 1.5 summary DataFrame as a Markdown table."""
    lines = [
        "| Domain | Algo | Seeds | Zero-shot z_r IQM | Select IQM | Final step IQM | Selected step |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['domain']} | {r['algo']} | {int(r['n_seeds'])} | "
            f"{r['baseline_iqm']:.1f} | {r['select_iqm']:.1f} | "
            f"{r['final_step_iqm']:.1f} | {int(r['selected_step']):,} |"
        )
    return "\n".join(lines) + "\n"


def to_markdown_maze_baselines(df: pd.DataFrame) -> str:
    """Format point_mass_maze zero-shot baselines (z_goal vs z_r) as a Markdown table."""
    tasks = list(DOMAIN_TASKS["point_mass_maze"])
    lines = [
        "| Baseline | Source | IQM | Mean | " + " | ".join(tasks) + " |",
        "|---|---|---:|---:|" + "|".join("---:" for _ in tasks) + "|",
    ]
    for _, r in df.iterrows():
        task_vals = " | ".join(f"{r[t]:.1f}" for t in tasks)
        lines.append(
            f"| {r['baseline']} | {r['source']} | {r['iqm']:.1f} | {r['mean']:.1f} | {task_vals} |"
        )
    return "\n".join(lines) + "\n"


def summarize_walker_bls(inputs_dir: Path) -> pd.DataFrame:
    """Summarize clean Walker Frozen FB (z_r) vs BLS and T6.1 clean ANFIS reference rows."""
    eval_csv = inputs_dir / "walker" / "bls" / "main" / "eval_episodes.csv"
    if not eval_csv.exists():
        return pd.DataFrame()
    df = pd.read_csv(eval_csv)
    rows: List[Dict[str, object]] = []
    for method, label in (("z_r", "Frozen FB (z_r)"), ("bls", "BLS")):
        task_iqms: List[float] = []
        row: Dict[str, object] = {
            "method": label,
            "source": "data/inputs/walker/bls/main/eval_episodes.csv",
        }
        for task in WALKER_TASKS:
            vals = df[(df["task"] == task) & (df["method"] == method)]["return"].to_numpy(dtype=np.float64)
            t_iqm = float(iqm(vals))
            row[task] = t_iqm
            task_iqms.append(t_iqm)
        arr = np.asarray(task_iqms, dtype=np.float64).reshape(1, 1, len(WALKER_TASKS))
        row["all_task_iqm"] = float(table6_aggregate(arr)[0])
        rows.append(row)

    # T6.1 clean Walker reference rows (same 660k checkpoint, 20 eval envs seeds 5..24)
    t61_inputs = Path("tasks/T6.1-ood-fuzzy/data/inputs")
    t61_fb_csv = t61_inputs / "frozen_fb" / "clean" / "frozen_fb_clean" / "table6.csv"
    if t61_fb_csv.exists():
        fb_df = pd.read_csv(t61_fb_csv).set_index("step")[list(WALKER_TASKS)]
        fb_vals = fb_df.iloc[0].to_numpy(dtype=np.float64)
        rows.append({
            "method": "Frozen FB (z_r) (T6.1)",
            "source": str(t61_fb_csv),
            **{t: float(fb_vals[i]) for i, t in enumerate(WALKER_TASKS)},
            "all_task_iqm": float(table6_aggregate(fb_vals.reshape(1, 1, len(WALKER_TASKS)))[0]),
        })

    t61_anfis_dirs = sorted((t61_inputs / "clean" / "baseline").glob("ft*"))
    valid_t61 = [d for d in t61_anfis_dirs if (d / "table6.csv").exists()]
    if valid_t61:
        runs = [pd.read_csv(d / "table6.csv").set_index("step")[list(WALKER_TASKS)] for d in valid_t61]
        steps = runs[0].index
        assert all(r.index.equals(steps) for r in runs), (
            "T6.1 ANFIS runs must share eval steps"
        )
        arr = np.stack([r.to_numpy(dtype=np.float64) for r in runs])  # [seeds, steps, tasks]
        per_step = table6_aggregate(arr)
        best = select_best_step(per_step, steps)
        rows.append({
            "method": "ANFIS-z (T6.1)",
            "source": "tasks/T6.1-ood-fuzzy/data/inputs/clean/baseline",
            **{t: float(arr[:, best, i].mean()) for i, t in enumerate(WALKER_TASKS)},
            "all_task_iqm": float(per_step[best]),
        })

    return pd.DataFrame(rows)


def summarize_walker_bls_trace(inputs_dir: Path) -> pd.DataFrame:
    """Summarize clean Walker BLS trace and snapshot rollout returns."""
    trace_csv = inputs_dir / "walker" / "bls" / "trace" / "bls_trace.csv"
    snap_csv = inputs_dir / "walker" / "bls" / "trace" / "snapshot_eval.csv"
    if not trace_csv.exists() or not snap_csv.exists():
        return pd.DataFrame()
    df_tr = pd.read_csv(trace_csv)
    df_sn = pd.read_csv(snap_csv)
    rows: List[Dict[str, object]] = []
    for task in WALKER_TASKS:
        sub_tr = df_tr[df_tr["task"] == task].sort_values("step")
        sub_sn = df_sn[df_sn["task"] == task]
        conv = sub_tr[(sub_tr["step"] > 0) & (sub_tr["step_cos"] > 0.999)]
        conv_step = int(conv.iloc[0]["step"]) if not conv.empty else -1
        final_step = int(sub_tr.iloc[-1]["step"])
        snap_means = sub_sn.groupby("step")["return"].mean()
        rows.append({
            "task": task,
            "auc_step0": float(sub_tr.iloc[0]["auc_gn"]),
            "auc_final": float(sub_tr.iloc[-1]["auc_gn"]),
            "heldout_auc_final": float(sub_tr.iloc[-1]["heldout_auc_gn"]),
            "snap_step0": float(snap_means.loc[0]),
            "snap_step10": float(snap_means.loc[10]),
            "snap_final": float(snap_means.loc[final_step]),
            "converge_step": conv_step,
        })
    return pd.DataFrame(rows)


def summarize_bls_ext(inputs_dir: Path) -> pd.DataFrame:
    """Summarize BLS on quadruped (z_r) and point_mass_maze (z_r, z_goal)."""
    runs_spec = (
        ("quadruped", "z_r"),
        ("point_mass_maze", "z_r"),
        ("point_mass_maze", "z_goal"),
    )
    rows: List[Dict[str, object]] = []
    for domain, anchor in runs_spec:
        run_dir = inputs_dir / domain / "bls" / anchor
        eval_csv = run_dir / "eval_episodes.csv"
        sum_csv = run_dir / "task_summary.csv"
        if not eval_csv.exists() or not sum_csv.exists():
            continue
        df_ev = pd.read_csv(eval_csv)
        df_sum = pd.read_csv(sum_csv).set_index("task")
        tasks = list(DOMAIN_TASKS[domain])
        anchor_iqms: List[float] = []
        bls_iqms: List[float] = []
        for task in tasks:
            a_vals = df_ev[(df_ev["task"] == task) & (df_ev["method"] == anchor)]["return"].to_numpy(dtype=np.float64)
            b_vals = df_ev[(df_ev["task"] == task) & (df_ev["method"] == "bls")]["return"].to_numpy(dtype=np.float64)
            a_iqm = float(iqm(a_vals))
            b_iqm = float(iqm(b_vals))
            anchor_iqms.append(a_iqm)
            bls_iqms.append(b_iqm)
            ts = df_sum.loc[task]
            rows.append({
                "domain": domain,
                "anchor": anchor,
                "task": task,
                "anchor_iqm": a_iqm,
                "bls_iqm": b_iqm,
                "delta": b_iqm - a_iqm,
                "lam": float(ts["lam"]),
                "cos": float(ts["cos"]),
                "num_g": int(ts["num_g"]),
                "degenerate_rewards": bool(ts["degenerate_rewards"]),
                "target_unreachable": bool(ts["target_unreachable"]),
                "not_converged": bool(ts["not_converged"]),
            })
        a_all = float(table6_aggregate(np.asarray(anchor_iqms, dtype=np.float64).reshape(1, 1, len(tasks)))[0])
        b_all = float(table6_aggregate(np.asarray(bls_iqms, dtype=np.float64).reshape(1, 1, len(tasks)))[0])
        rows.append({
            "domain": domain,
            "anchor": anchor,
            "task": "all_task_iqm",
            "anchor_iqm": a_all,
            "bls_iqm": b_all,
            "delta": b_all - a_all,
            "lam": np.nan,
            "cos": np.nan,
            "num_g": np.nan,
            "degenerate_rewards": np.nan,
            "target_unreachable": np.nan,
            "not_converged": np.nan,
        })
    return pd.DataFrame(rows)


def to_markdown_bls_ext(df: pd.DataFrame) -> str:
    """Format quadruped and point_mass_maze BLS summary DataFrame as a Markdown table."""
    lines = [
        "| Domain | Anchor | Task | Anchor IQM | BLS IQM | Delta | lam | cos | num_g | Flags |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, r in df.iterrows():
        if r["task"] == "all_task_iqm":
            lam_s, cos_s, ng_s, flags_s = "—", "—", "—", "—"
        else:
            lam_s = f"{float(r['lam']):.2f}" if float(r["lam"]) < 1000 else f"{float(r['lam']):.1e}"
            cos_s = f"{float(r['cos']):.3f}"
            ng_s = str(int(r["num_g"]))
            flags = [
                name
                for name in ("degenerate_rewards", "target_unreachable", "not_converged")
                if bool(r[name])
            ]
            flags_s = ", ".join(flags) if flags else "—"
        lines.append(
            f"| {r['domain']} | {r['anchor']} | {r['task']} | "
            f"{r['anchor_iqm']:.1f} | {r['bls_iqm']:.1f} | {r['delta']:+.1f} | "
            f"{lam_s} | {cos_s} | {ng_s} | {flags_s} |"
        )
    return "\n".join(lines) + "\n"


def summarize_bls_vs_zsearch(inputs_dir: Path) -> pd.DataFrame:
    """Compare BLS against Stage 1.5 CMA-ES and CEM (select step and 800k) on quadruped and maze."""
    rows: List[Dict[str, object]] = []
    for domain in ("quadruped", "point_mass_maze"):
        tasks = list(DOMAIN_TASKS[domain])

        def _append_row(method: str, step_label: str, task_vals: List[float], all_iqm: float, source: str) -> None:
            row: Dict[str, object] = {
                "domain": domain,
                "method": method,
                "step": step_label,
                "all_task_iqm": all_iqm,
                "source": source,
            }
            for i, task in enumerate(tasks):
                row[f"task{i + 1}_name"] = task
                row[f"task{i + 1}_iqm"] = task_vals[i]
            rows.append(row)

        anchors = ("z_r",) if domain == "quadruped" else ("z_r", "z_goal")
        for anchor in anchors:
            eval_csv = inputs_dir / domain / "bls" / anchor / "eval_episodes.csv"
            if not eval_csv.exists():
                continue
            df_ev = pd.read_csv(eval_csv)
            for m_key, m_label in (
                (anchor, f"Frozen FB ({anchor})（同次 BLS 執行）"),
                ("bls", f"BLS ({anchor} 錨點)"),
            ):
                t_vals = [
                    float(iqm(df_ev[(df_ev["task"] == t) & (df_ev["method"] == m_key)]["return"].to_numpy(dtype=np.float64)))
                    for t in tasks
                ]
                all_iqm = float(table6_aggregate(np.asarray(t_vals, dtype=np.float64).reshape(1, 1, len(tasks)))[0])
                _append_row(m_label, "—", t_vals, all_iqm, str(eval_csv))

        for cond, algo_label in (("cmaes_z", "CMA-ES (full-cov)"), ("cem_z", "CEM")):
            seed_dirs = sorted((inputs_dir / domain / cond).glob("ft*"))
            valid_dirs = [d for d in seed_dirs if (d / "table6.csv").exists()]
            if not valid_dirs:
                continue
            runs = [pd.read_csv(d / "table6.csv").set_index("step")[tasks] for d in valid_dirs]
            steps = runs[0].index
            assert all(r.index.equals(steps) for r in runs), (
                f"{domain}/{cond}: runs must share eval steps"
            )
            arr = np.stack([r.to_numpy(dtype=np.float64) for r in runs])
            per_step = table6_aggregate(arr)
            best = select_best_step(per_step, steps)
            src = f"data/inputs/{domain}/{cond}/ft* (10 seeds)"
            _append_row(
                f"{algo_label} (select)",
                f"{int(steps[best]):,}",
                [float(arr[:, best, i].mean()) for i in range(len(tasks))],
                float(per_step[best]),
                src,
            )
            _append_row(
                f"{algo_label} (800k)",
                f"{int(steps[-1]):,}",
                [float(arr[:, -1, i].mean()) for i in range(len(tasks))],
                float(per_step[-1]),
                src,
            )
    return pd.DataFrame(rows)


def to_markdown_bls_vs_zsearch(df: pd.DataFrame) -> str:
    """Format BLS vs CMA-ES/CEM comparison DataFrame as per-domain Markdown tables."""
    sections: List[str] = []
    for domain in ("quadruped", "point_mass_maze"):
        sub = df[df["domain"] == domain]
        if sub.empty:
            continue
        tasks = list(DOMAIN_TASKS[domain])
        lines = [
            f"### {domain}",
            "",
            "| Method | Step | " + " | ".join(tasks) + " | All-task IQM | Source |",
            "|---|---:|" + "|".join("---:" for _ in tasks) + "|---:|---|",
        ]
        for _, r in sub.iterrows():
            t_vals = " | ".join(f"{r[f'task{i + 1}_iqm']:.1f}" for i in range(len(tasks)))
            lines.append(
                f"| {r['method']} | {r['step']} | {t_vals} | {r['all_task_iqm']:.1f} | {r['source']} |"
            )
        sections.append("\n".join(lines))
    return "\n\n".join(sections) + ("\n" if sections else "")


def to_markdown_walker_bls(df: pd.DataFrame) -> str:
    """Format clean Walker BLS summary DataFrame as a Markdown table."""
    lines = [
        "| Method | " + " | ".join(WALKER_TASKS) + " | All-task IQM | Source |",
        "|---|" + "|".join("---:" for _ in WALKER_TASKS) + "|---:|---|",
    ]
    for _, r in df.iterrows():
        t_vals = " | ".join(f"{r[t]:.1f}" for t in WALKER_TASKS)
        lines.append(f"| {r['method']} | {t_vals} | {r['all_task_iqm']:.1f} | {r['source']} |")
    return "\n".join(lines) + "\n"


def to_markdown_walker_bls_trace(df: pd.DataFrame) -> str:
    """Format clean Walker BLS trace summary DataFrame as a Markdown table."""
    lines = [
        "| Task | AUC (step 0) | AUC (final) | Held-out AUC (final) | Snap return (0) | Snap return (10) | Snap return (final) | Step (step_cos > 0.999) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['task']} | {r['auc_step0']:.3f} | {r['auc_final']:.3f} | "
            f"{r['heldout_auc_final']:.3f} | {r['snap_step0']:.1f} | {r['snap_step10']:.1f} | "
            f"{r['snap_final']:.1f} | {int(r['converge_step'])} |"
        )
    return "\n".join(lines) + "\n"


def to_markdown_softfb_stage1(
    df: pd.DataFrame,
    df_refs: Optional[pd.DataFrame] = None,
    df_seeds: Optional[pd.DataFrame] = None,
) -> str:
    """Format Soft FB Stage 1 selection, Frozen FB (z_r) references, and per-seed breakdown."""
    sections: List[str] = [
        "## Soft FB Stage-1 Selection",
        "",
        "| Domain | Seeds | Selected step | 5-seed IQM | Final step IQM (1M) | Best seed | Best seed IQM | Frozen FB (z_r) ref IQM | DiCOS checkpoint path |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, r in df.iterrows():
        ref_val = r.get("frozen_fb_zr_iqm", float("nan"))
        ref_str = f"{ref_val:.1f}" if pd.notna(ref_val) else "—"
        ckpt = r.get("dicos_checkpoint_path", "") or "—"
        sections.append(
            f"| {r['domain']} | {int(r['n_seeds'])} | {int(r['selected_step']):,} | "
            f"{r['select_iqm']:.1f} | {r['final_step_iqm']:.1f} | "
            f"{r['best_seed']} | {r['best_seed_iqm']:.1f} | {ref_str} | `{ckpt}` |"
        )

    if df_refs is not None and not df_refs.empty:
        sections.extend([
            "",
            "## Frozen FB (z_r) References (Expected Result 8 Comparison)",
            "",
            "| Domain | Reference | Checkpoint | All-task IQM | Device | Eval protocol | Source |",
            "|---|---|---|---:|---|---|---|",
        ])
        for _, r in df_refs.iterrows():
            tag = " (primary GPU match)" if bool(r["is_primary"]) else ""
            sections.append(
                f"| {r['domain']} | {r['reference']}{tag} | `{r['checkpoint']}` | "
                f"{r['all_task_iqm']:.1f} | {r['device']} | {r['protocol']} | `{r['source']}` |"
            )

    if df_seeds is not None and not df_seeds.empty:
        sections.extend([
            "",
            "## Soft FB Stage-1 Per-Seed Breakdown",
            "",
            _format_stage1_seeds_md(df_seeds, SOFTFB_DOMAIN_ORDER, ALL_DOMAIN_TASKS).rstrip("\n"),
        ])

    return "\n".join(sections) + "\n"


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fb_train_dir",
        type=Path,
        default=Path("tasks/T6.5-more-env/data/fb_train"),
    )
    parser.add_argument(
        "--softfb_train_dir",
        type=Path,
        default=Path("tasks/T6.5-more-env/data/softfb_train"),
    )
    parser.add_argument(
        "--inputs_dir",
        type=Path,
        default=Path("tasks/T6.5-more-env/data/inputs"),
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("tasks/T6.5-more-env/data"),
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    df1 = summarize_stage1(args.fb_train_dir)
    if not df1.empty:
        df1.to_csv(args.out_dir / "summary_stage1.csv", index=False)
        (args.out_dir / "summary_stage1.md").write_text(to_markdown_stage1(df1))
        print("=== Stage 1 ===")
        print(to_markdown_stage1(df1))

    df1_seeds = summarize_stage1_seeds(args.fb_train_dir)
    if not df1_seeds.empty:
        df1_seeds.to_csv(args.out_dir / "summary_stage1_seeds.csv", index=False)
        (args.out_dir / "summary_stage1_seeds.md").write_text(to_markdown_stage1_seeds(df1_seeds))
        print("=== Stage 1 (per-seed) ===")
        print(to_markdown_stage1_seeds(df1_seeds))

    df_softfb = summarize_softfb_stage1(args.softfb_train_dir, inputs_dir=args.inputs_dir)
    if not df_softfb.empty:
        df_softfb_refs = summarize_frozen_fb_references(args.inputs_dir)
        df_softfb_seeds = summarize_softfb_stage1_seeds(args.softfb_train_dir)
        df_softfb.to_csv(args.out_dir / "summary_softfb_stage1.csv", index=False)
        softfb_md = to_markdown_softfb_stage1(
            df_softfb, df_refs=df_softfb_refs, df_seeds=df_softfb_seeds
        )
        (args.out_dir / "summary_softfb_stage1.md").write_text(softfb_md)
        print("=== Soft FB Stage 1 ===")
        print(softfb_md)

    df15 = summarize_stage15(args.inputs_dir)
    if not df15.empty:
        df15.to_csv(args.out_dir / "summary_stage15.csv", index=False)
        (args.out_dir / "summary_stage15.md").write_text(to_markdown_stage15(df15))
        print("=== Stage 1.5 ===")
        print(to_markdown_stage15(df15))

    df_maze = summarize_maze_baselines(args.fb_train_dir, args.inputs_dir)
    if not df_maze.empty:
        df_maze.to_csv(args.out_dir / "summary_maze_baselines.csv", index=False)
        (args.out_dir / "summary_maze_baselines.md").write_text(
            to_markdown_maze_baselines(df_maze)
        )
        print("=== Point Mass Maze Zero-Shot Baselines ===")
        print(to_markdown_maze_baselines(df_maze))

    df_bls = summarize_walker_bls(args.inputs_dir)
    if not df_bls.empty:
        df_bls.to_csv(args.out_dir / "summary_walker_bls.csv", index=False)
        (args.out_dir / "summary_walker_bls.md").write_text(to_markdown_walker_bls(df_bls))
        print("=== Clean Walker BLS ===")
        print(to_markdown_walker_bls(df_bls))

    df_bls_trace = summarize_walker_bls_trace(args.inputs_dir)
    if not df_bls_trace.empty:
        df_bls_trace.to_csv(args.out_dir / "summary_walker_bls_trace.csv", index=False)
        (args.out_dir / "summary_walker_bls_trace.md").write_text(
            to_markdown_walker_bls_trace(df_bls_trace)
        )
        print("=== Clean Walker BLS Trace ===")
        print(to_markdown_walker_bls_trace(df_bls_trace))

    df_bls_ext = summarize_bls_ext(args.inputs_dir)
    if not df_bls_ext.empty:
        df_bls_ext.to_csv(args.out_dir / "summary_bls_ext.csv", index=False)
        (args.out_dir / "summary_bls_ext.md").write_text(to_markdown_bls_ext(df_bls_ext))
        print("=== Quadruped & Maze BLS ===")
        print(to_markdown_bls_ext(df_bls_ext))

    df_bls_cmp = summarize_bls_vs_zsearch(args.inputs_dir)
    if not df_bls_cmp.empty:
        df_bls_cmp.to_csv(args.out_dir / "summary_bls_vs_zsearch.csv", index=False)
        (args.out_dir / "summary_bls_vs_zsearch.md").write_text(
            to_markdown_bls_vs_zsearch(df_bls_cmp)
        )
        print("=== BLS vs Stage 1.5 z-search ===")
        print(to_markdown_bls_vs_zsearch(df_bls_cmp))


if __name__ == "__main__":
    main()
