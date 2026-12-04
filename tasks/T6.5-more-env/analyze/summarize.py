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

CLEAN_TABLE_DOMAINS: Tuple[str, ...] = ("walker", "quadruped", "point_mass_maze")
CLEAN_TABLE_METHODS: Tuple[str, ...] = (
    "Frozen FB z_r",
    "Frozen FB z_goal",
    "BLS (z_r anchor)",
    "BLS (z_goal anchor)",
    "CEM",
    "CMA-ES (full-cov)",
    "LoLA",
    "ReLA",
    "ReLA-warm",
    "OpTI-BFM UCB",
    "OpTI-BFM TS",
    "Soft FB z_r (frozen)",
)

OOD_TABLE_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("walker friction_mild", "friction_mild"),
    ("walker friction_high_mild", "friction_high_mild"),
    ("walker actuator_mild", "actuator_mild"),
    ("quadruped friction low", ""),
    ("quadruped friction high", ""),
    ("quadruped actuator low", ""),
    ("point_mass_maze body_mass high", ""),
)
OOD_TABLE_METHODS: Tuple[str, ...] = (
    "Frozen FB z_r",
    "BLS",
    "CEM",
    "CMA-ES (full-cov)",
    "LoLA",
    "ReLA",
    "OpTI-BFM UCB",
    "OpTI-BFM TS",
    "Soft FB z_r (frozen)",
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


def format_result_cell(
    select_iqm: Optional[float],
    final_iqm: Optional[float],
    n_seeds: Optional[int],
    zero_shot: bool = False,
) -> str:
    """Format a main-table cell as 'select / 800k (n)' or single zero-shot value."""
    if select_iqm is None or pd.isna(select_iqm):
        return ""
    if zero_shot:
        return f"{float(select_iqm):.1f}"
    if final_iqm is None or pd.isna(final_iqm):
        return ""
    text = f"{float(select_iqm):.1f} / {float(final_iqm):.1f}"
    if n_seeds is not None and int(n_seeds) != 10:
        return f"{text} ({int(n_seeds)})"
    return text


def _aggregate_ft_dir(algo_dir: Path, tasks: Sequence[str]) -> Optional[Tuple[float, float, int]]:
    """Aggregate ft* seed runs in algo_dir into (select_iqm, final_step_iqm, n_seeds)."""
    if not algo_dir.exists():
        return None
    seed_dirs = sorted(algo_dir.glob("ft*"))
    valid_dirs = [d for d in seed_dirs if (d / "table6.csv").exists()]
    if not valid_dirs:
        return None
    runs = [pd.read_csv(d / "table6.csv").set_index("step")[list(tasks)] for d in valid_dirs]
    steps = runs[0].index
    assert all(r.index.equals(steps) for r in runs), (
        f"{algo_dir}: runs must share eval steps"
    )
    arr = np.stack([r.to_numpy(dtype=np.float64) for r in runs])
    per_step = table6_aggregate(arr)
    best = select_best_step(per_step, steps)
    return float(per_step[best]), float(per_step[-1]), len(valid_dirs)


def _aggregate_eval_episodes_iqm(
    eval_csv: Path,
    tasks: Sequence[str],
    method: str,
) -> Optional[float]:
    """Compute all-task IQM from a single eval_episodes.csv for a given method."""
    if not eval_csv.exists():
        return None
    df = pd.read_csv(eval_csv)
    t_iqms = [
        float(iqm(df[(df["task"] == t) & (df["method"] == method)]["return"].to_numpy(dtype=np.float64)))
        for t in tasks
    ]
    arr = np.asarray(t_iqms, dtype=np.float64).reshape(1, 1, len(tasks))
    return float(table6_aggregate(arr)[0])


def _aggregate_single_table6(table6_csv: Path, tasks: Sequence[str]) -> Optional[float]:
    """Compute all-task IQM from a single-row table6.csv."""
    if not table6_csv.exists():
        return None
    df = pd.read_csv(table6_csv).set_index("step")[list(tasks)]
    arr = df.iloc[[0]].to_numpy(dtype=np.float64).reshape(1, 1, len(tasks))
    return float(table6_aggregate(arr)[0])


def summarize_clean_table(inputs_dir: Path, fb_train_dir: Path) -> pd.DataFrame:
    """Build tidy summary rows for the clean environments main result table."""
    refs = summarize_frozen_fb_references(inputs_dir)
    primary_refs = {
        str(r["domain"]): float(r["all_task_iqm"])
        for _, r in refs[refs["is_primary"]].iterrows()
    } if not refs.empty else {}

    z_goal_iqm: Optional[float] = None
    csv_paths, _, arr = _load_stage1_runs(fb_train_dir, "point_mass_maze")
    if csv_paths:
        per_step = table6_aggregate(arr)
        best = int(np.argmax(per_step))
        seed_iqms = [iqm(arr[s, best]) for s in range(len(csv_paths))]
        z_goal_iqm = float(max(seed_iqms))

    rows: List[Dict[str, object]] = []

    def _add(
        method: str,
        domain: str,
        zero_shot: bool,
        select_iqm: Optional[float],
        final_iqm: Optional[float],
        n_seeds: Optional[int],
        source: str,
    ) -> None:
        rows.append({
            "method": method,
            "domain": domain,
            "zero_shot": zero_shot,
            "n_seeds": n_seeds if n_seeds is not None else np.nan,
            "select_iqm": select_iqm if select_iqm is not None else np.nan,
            "final_step_iqm": final_iqm if final_iqm is not None else np.nan,
            "cell": format_result_cell(select_iqm, final_iqm, n_seeds, zero_shot=zero_shot),
            "source": source,
        })

    bls_zr_paths = {
        "walker": inputs_dir / "walker" / "bls" / "main" / "eval_episodes.csv",
        "quadruped": inputs_dir / "quadruped" / "bls" / "z_r" / "eval_episodes.csv",
        "point_mass_maze": inputs_dir / "point_mass_maze" / "bls" / "z_r" / "eval_episodes.csv",
    }
    search_algos = (
        ("CEM", "cem_z"),
        ("CMA-ES (full-cov)", "cmaes_z"),
        ("LoLA", "lola_z"),
        ("ReLA", "rela_z"),
        ("ReLA-warm", "rela_warm_z"),
        ("OpTI-BFM UCB", "optibfm_z"),
        ("OpTI-BFM TS", "optibfm_ts_z"),
    )

    for domain in CLEAN_TABLE_DOMAINS:
        tasks = ALL_DOMAIN_TASKS[domain]

        zr_val = primary_refs.get(domain)
        _add("Frozen FB z_r", domain, True, zr_val, zr_val, None, f"frozen_fb_references ({domain})")

        if domain == "point_mass_maze":
            _add("Frozen FB z_goal", domain, True, z_goal_iqm, z_goal_iqm, None, "data/fb_train")
        else:
            _add("Frozen FB z_goal", domain, True, None, None, None, "")

        bls_val = _aggregate_eval_episodes_iqm(bls_zr_paths[domain], tasks, "bls")
        _add("BLS (z_r anchor)", domain, True, bls_val, bls_val, None, str(bls_zr_paths[domain]))

        if domain == "point_mass_maze":
            bls_goal_path = inputs_dir / "point_mass_maze" / "bls" / "z_goal" / "eval_episodes.csv"
            bls_goal_val = _aggregate_eval_episodes_iqm(bls_goal_path, tasks, "bls")
            _add("BLS (z_goal anchor)", domain, True, bls_goal_val, bls_goal_val, None, str(bls_goal_path))
        else:
            _add("BLS (z_goal anchor)", domain, True, None, None, None, "")

        for method_label, cond in search_algos:
            if method_label == "ReLA-warm" and domain != "quadruped":
                _add(method_label, domain, False, None, None, None, "")
                continue
            algo_dir = inputs_dir / domain / cond
            agg = _aggregate_ft_dir(algo_dir, tasks)
            if agg is None:
                _add(method_label, domain, False, None, None, None, "")
            else:
                sel, fin, n = agg
                _add(method_label, domain, False, sel, fin, n, f"{algo_dir}/ft*")

        sfb_path = inputs_dir / domain / "soft_fb_zr" / "table6.csv"
        sfb_val = _aggregate_single_table6(sfb_path, tasks)
        _add("Soft FB z_r (frozen)", domain, True, sfb_val, sfb_val, None, str(sfb_path) if sfb_val is not None else "")

    return pd.DataFrame(rows)


def summarize_ood_table(inputs_dir: Path, t62_ref_csv: Path) -> pd.DataFrame:
    """Build tidy summary rows for the OOD dynamics main result table."""
    ref_df = pd.read_csv(t62_ref_csv) if t62_ref_csv.exists() else pd.DataFrame()
    t62_map: Dict[Tuple[str, str], Tuple[float, float, int]] = {}
    if not ref_df.empty:
        for _, r in ref_df.iterrows():
            t62_map[(str(r["dynamics"]), str(r["condition"]))] = (
                float(r["select_iqm"]),
                float(r["final_step_iqm"]),
                int(r["n_seeds"]),
            )

    t62_methods = (
        ("Frozen FB z_r", "t61_frozen_fb_zr", True),
        ("CEM", "cem_z", False),
        ("CMA-ES (full-cov)", "cmaes_z", False),
        ("LoLA", "lola_z", False),
        ("ReLA", "rela_z", False),
    )

    rows: List[Dict[str, object]] = []

    def _add(
        method: str,
        col_label: str,
        zero_shot: bool,
        select_iqm: Optional[float],
        final_iqm: Optional[float],
        n_seeds: Optional[int],
        source: str,
    ) -> None:
        rows.append({
            "method": method,
            "column": col_label,
            "zero_shot": zero_shot,
            "n_seeds": n_seeds if n_seeds is not None else np.nan,
            "select_iqm": select_iqm if select_iqm is not None else np.nan,
            "final_step_iqm": final_iqm if final_iqm is not None else np.nan,
            "cell": format_result_cell(select_iqm, final_iqm, n_seeds, zero_shot=zero_shot),
            "source": source,
        })

    for col_label, shift in OOD_TABLE_COLUMNS:
        if not shift:
            for m in OOD_TABLE_METHODS:
                _add(m, col_label, m in ("Frozen FB z_r", "BLS", "Soft FB z_r (frozen)"), None, None, None, "")
            continue

        for m_label, cond, is_zs in t62_methods:
            vals = t62_map.get((shift, cond))
            if vals is None:
                _add(m_label, col_label, is_zs, None, None, None, "")
            else:
                _add(m_label, col_label, is_zs, vals[0], vals[1], vals[2], str(t62_ref_csv))

        bls_csv = inputs_dir / "walker" / f"bls_{shift}" / "eval_episodes.csv"
        bls_val = _aggregate_eval_episodes_iqm(bls_csv, WALKER_TASKS, "bls")
        _add("BLS", col_label, True, bls_val, bls_val, None, str(bls_csv) if bls_val is not None else "")

        ucb_dir = inputs_dir / "walker" / f"optibfm_z_{shift}"
        ucb_agg = _aggregate_ft_dir(ucb_dir, WALKER_TASKS)
        if ucb_agg is None:
            _add("OpTI-BFM UCB", col_label, False, None, None, None, "")
        else:
            _add("OpTI-BFM UCB", col_label, False, ucb_agg[0], ucb_agg[1], ucb_agg[2], f"{ucb_dir}/ft*")

        ts_dir = inputs_dir / "walker" / f"optibfm_ts_z_{shift}"
        ts_agg = _aggregate_ft_dir(ts_dir, WALKER_TASKS)
        if ts_agg is None:
            _add("OpTI-BFM TS", col_label, False, None, None, None, "")
        else:
            _add("OpTI-BFM TS", col_label, False, ts_agg[0], ts_agg[1], ts_agg[2], f"{ts_dir}/ft*")

        sfb_csv = inputs_dir / "walker" / f"soft_fb_zr_{shift}" / "table6.csv"
        sfb_val = _aggregate_single_table6(sfb_csv, WALKER_TASKS)
        _add("Soft FB z_r (frozen)", col_label, True, sfb_val, sfb_val, None, str(sfb_csv) if sfb_val is not None else "")

    return pd.DataFrame(rows)


def _pivot_table_markdown(
    df: pd.DataFrame,
    row_order: Sequence[str],
    col_order: Sequence[str],
    col_key: str,
) -> str:
    """Format a tidy (method, col_key, cell) DataFrame into a Markdown comparison table."""
    lookup = {(str(r["method"]), str(r[col_key])): ("" if pd.isna(r["cell"]) else str(r["cell"])) for _, r in df.iterrows()}
    lines = [
        "| Method | " + " | ".join(col_order) + " |",
        "|---|" + "|".join("---:" for _ in col_order) + "|",
    ]
    for method in row_order:
        vals = " | ".join(lookup.get((method, col), "") for col in col_order)
        lines.append(f"| {method} | {vals} |")
    return "\n".join(lines) + "\n"


def to_markdown_clean_table(df: pd.DataFrame) -> str:
    """Format clean environments summary DataFrame as a Markdown table."""
    return _pivot_table_markdown(df, CLEAN_TABLE_METHODS, CLEAN_TABLE_DOMAINS, "domain")


def to_markdown_ood_table(df: pd.DataFrame) -> str:
    """Format OOD dynamics summary DataFrame as a Markdown table."""
    return _pivot_table_markdown(df, OOD_TABLE_METHODS, [c for c, _ in OOD_TABLE_COLUMNS], "column")


def bootstrap_iqm_ci(
    arr_final: np.ndarray,
    n_resamples: int = 10000,
    seed: int = 0,
) -> Tuple[float, float]:
    """Compute 95% percentile bootstrap CI of all-task IQM over fine-tune seeds."""
    if arr_final.ndim == 2:
        arr_final = arr_final[:, np.newaxis, :]
    n_seeds = arr_final.shape[0]
    if n_seeds == 0:
        raise ValueError("Cannot bootstrap empty seed array")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_seeds, size=(n_resamples, n_seeds))
    boot = np.array(
        [table6_aggregate(arr_final[idx[i]])[0] for i in range(n_resamples)],
        dtype=np.float64,
    )
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def _aggregate_ft_runs_v2(
    algo_dir: Path,
    tasks: Sequence[str],
    device: str,
    source_label: str,
) -> Optional[Dict[str, object]]:
    """Aggregate ft* runs with same-run z_r, delta vs z_r, and 95% bootstrap CI."""
    if not algo_dir.exists():
        return None
    seed_dirs = sorted(algo_dir.glob("ft*"))
    valid_dirs = [d for d in seed_dirs if (d / "table6.csv").exists()]
    if not valid_dirs:
        return None
    runs = [pd.read_csv(d / "table6.csv").set_index("step")[list(tasks)] for d in valid_dirs]
    steps = runs[0].index
    assert all(r.index.equals(steps) for r in runs), (
        f"{algo_dir}: runs must share eval steps"
    )
    arr = np.stack([r.to_numpy(dtype=np.float64) for r in runs])
    per_step = table6_aggregate(arr)
    best = select_best_step(per_step, steps)
    final_iqm = float(per_step[-1])
    select_iqm = float(per_step[best])
    ci_low, ci_high = bootstrap_iqm_ci(arr[:, -1:, :])

    zr_vals: List[float] = []
    for d in valid_dirs:
        b_csv = d / "baseline_table6.csv"
        if b_csv.exists():
            b_arr = pd.read_csv(b_csv).set_index("step")[list(tasks)].to_numpy(dtype=np.float64)
            zr_vals.append(float(table6_aggregate(b_arr.reshape(1, 1, len(tasks)))[0]))

    zr_iqm = float(np.mean(zr_vals)) if len(zr_vals) == len(valid_dirs) else float("nan")
    zr_disagree = len({round(v, 4) for v in zr_vals}) > 1 if zr_vals else False
    delta = float(final_iqm - zr_iqm) if pd.notna(zr_iqm) else float("nan")
    return {
        "n_seeds": len(valid_dirs),
        "zr_iqm": zr_iqm,
        "zr_device": device,
        "zr_disagree": zr_disagree,
        "final_iqm": final_iqm,
        "delta_vs_zr": delta,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "select_iqm": select_iqm,
        "source": source_label,
    }


def _aggregate_t62_seeds_v2(
    df_t62: pd.DataFrame,
    shift: str,
    cond: str,
    algo_label: str,
    device: str,
) -> Optional[Dict[str, object]]:
    """Aggregate per-seed T6.2 reference rows with same-run z_r, delta, and 95% CI."""
    sub = df_t62[(df_t62["dynamics"] == shift) & (df_t62["condition"] == cond)]
    if sub.empty:
        return None
    seeds = sorted(sub["seed"].unique())
    runs = [
        sub[sub["seed"] == s].sort_values("step")[list(WALKER_TASKS)].to_numpy(dtype=np.float64)
        for s in seeds
    ]
    steps = sub[sub["seed"] == seeds[0]].sort_values("step")["step"].to_numpy()
    arr = np.stack(runs)
    per_step = table6_aggregate(arr)
    best = select_best_step(per_step, steps)
    final_iqm = float(per_step[-1])
    select_iqm = float(per_step[best])
    ci_low, ci_high = bootstrap_iqm_ci(arr[:, -1:, :])
    zr_vals = [float(sub[sub["seed"] == s]["z_r_iqm"].iloc[0]) for s in seeds]
    zr_iqm = float(np.mean(zr_vals))
    zr_disagree = len({round(v, 4) for v in zr_vals}) > 1
    return {
        "method": algo_label,
        "n_seeds": len(seeds),
        "zr_iqm": zr_iqm,
        "zr_device": device,
        "zr_disagree": zr_disagree,
        "final_iqm": final_iqm,
        "delta_vs_zr": float(final_iqm - zr_iqm),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "select_iqm": select_iqm,
        "source": f"T6.2 ({device})",
    }


def _make_zeroshot_v2_row(
    section: str,
    kind: str,
    method: str,
    final_iqm: float,
    zr_iqm: Optional[float],
    zr_device: str,
    source: str,
    is_baseline: bool = False,
) -> Dict[str, object]:
    """Build a zero-shot row for the v2 per-setting tables."""
    delta = (
        float("nan")
        if is_baseline or zr_iqm is None or pd.isna(zr_iqm)
        else float(final_iqm - zr_iqm)
    )
    return {
        "section": section,
        "kind": kind,
        "method": method,
        "n_seeds": np.nan,
        "zr_iqm": float(zr_iqm) if zr_iqm is not None else float("nan"),
        "zr_device": zr_device,
        "zr_disagree": False,
        "final_iqm": float(final_iqm),
        "delta_vs_zr": delta,
        "ci_low": float("nan"),
        "ci_high": float("nan"),
        "select_iqm": float("nan"),
        "source": source,
        "in_progress": False,
    }


def summarize_v2_tables(
    inputs_dir: Path,
    t62_ref_csv: Path,
    t62_seeds_csv: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build per-setting v2 main tables (n=10 or zero-shot) and in-progress table (n<10)."""
    rows: List[Dict[str, object]] = []

    def _append_ft(section: str, kind: str, method: str, agg: Optional[Dict[str, object]]) -> None:
        if agg is None:
            return
        n = int(agg["n_seeds"])
        rows.append({
            "section": section,
            "kind": kind,
            "method": method,
            **agg,
            "in_progress": n < 10,
        })

    # --- Clean sections ---
    clean_specs = (
        ("Clean walker", "walker", inputs_dir / "walker" / "bls" / "main" / "eval_episodes.csv", "GPU"),
        ("Clean quadruped", "quadruped", inputs_dir / "quadruped" / "bls" / "z_r" / "eval_episodes.csv", "CPU"),
        ("Clean point_mass_maze", "point_mass_maze", inputs_dir / "point_mass_maze" / "bls" / "z_r" / "eval_episodes.csv", "CPU"),
    )
    clean_search_specs = {
        "walker": (
            ("OpTI-BFM UCB", "optibfm_z", "CPU"),
            ("OpTI-BFM TS", "optibfm_ts_z", "CPU"),
        ),
        "quadruped": (
            ("CEM", "cem_z", "CPU"),
            ("CMA-ES (full-cov)", "cmaes_z", "CPU"),
            ("LoLA", "lola_z", "GPU"),
            ("ReLA", "rela_z", "GPU"),
            ("ReLA-warm", "rela_warm_z", "GPU"),
            ("OpTI-BFM UCB", "optibfm_z", "CPU"),
            ("OpTI-BFM TS", "optibfm_ts_z", "CPU"),
        ),
        "point_mass_maze": (
            ("CEM", "cem_z", "CPU"),
            ("CMA-ES (full-cov)", "cmaes_z", "CPU"),
            ("LoLA", "lola_z", "GPU"),
            ("ReLA", "rela_z", "GPU"),
            ("OpTI-BFM UCB", "optibfm_z", "CPU"),
            ("OpTI-BFM TS", "optibfm_ts_z", "CPU"),
        ),
    }

    for section, domain, bls_csv, bls_dev in clean_specs:
        tasks = ALL_DOMAIN_TASKS[domain]
        zr_val = _aggregate_eval_episodes_iqm(bls_csv, tasks, "z_r")
        if zr_val is not None:
            rows.append(_make_zeroshot_v2_row(
                section, "clean", "Frozen FB z_r", zr_val, zr_val, bls_dev, f"T6.5 ({bls_dev})", is_baseline=True
            ))
        if domain == "point_mass_maze":
            goal_csv = inputs_dir / "point_mass_maze" / "bls" / "z_goal" / "eval_episodes.csv"
            goal_val = _aggregate_eval_episodes_iqm(goal_csv, tasks, "z_goal")
            if goal_val is not None:
                rows.append(_make_zeroshot_v2_row(
                    section, "clean", "Frozen FB z_goal", goal_val, goal_val, "CPU", "T6.5 (CPU)", is_baseline=True
                ))
        bls_val = _aggregate_eval_episodes_iqm(bls_csv, tasks, "bls")
        if bls_val is not None:
            rows.append(_make_zeroshot_v2_row(
                section, "clean", "BLS (z_r anchor)", bls_val, zr_val, bls_dev, f"T6.5 ({bls_dev})"
            ))
        if domain == "point_mass_maze":
            goal_csv = inputs_dir / "point_mass_maze" / "bls" / "z_goal" / "eval_episodes.csv"
            bls_goal = _aggregate_eval_episodes_iqm(goal_csv, tasks, "bls")
            goal_val = _aggregate_eval_episodes_iqm(goal_csv, tasks, "z_goal")
            if bls_goal is not None:
                rows.append(_make_zeroshot_v2_row(
                    section, "clean", "BLS (z_goal anchor)", bls_goal, goal_val, "CPU", "T6.5 (CPU)"
                ))

        for m_label, cond, dev in clean_search_specs[domain]:
            _append_ft(section, "clean", m_label, _aggregate_ft_runs_v2(inputs_dir / domain / cond, tasks, dev, f"T6.5 ({dev})"))

        sfb_val = _aggregate_single_table6(inputs_dir / domain / "soft_fb_zr" / "table6.csv", tasks)
        if sfb_val is not None:
            rows.append(_make_zeroshot_v2_row(
                section, "clean", "Soft FB z_r (frozen)", sfb_val, None, "GPU", "T6.5 (GPU)", is_baseline=True
            ))

    # --- OOD Walker sections ---
    t62_ref_df = pd.read_csv(t62_ref_csv) if t62_ref_csv.exists() else pd.DataFrame()
    t62_seeds_df = pd.read_csv(t62_seeds_csv) if t62_seeds_csv.exists() else pd.DataFrame()

    for shift in ("friction_mild", "friction_high_mild", "actuator_mild"):
        section = f"OOD walker {shift}"
        if not t62_ref_df.empty:
            fb_sub = t62_ref_df[(t62_ref_df["dynamics"] == shift) & (t62_ref_df["condition"] == "t61_frozen_fb_zr")]
            if not fb_sub.empty:
                v = float(fb_sub["final_step_iqm"].iloc[0])
                rows.append(_make_zeroshot_v2_row(
                    section, "ood", "Frozen FB z_r", v, v, "GPU", "T6.1 (GPU)", is_baseline=True
                ))

        bls_csv = inputs_dir / "walker" / f"bls_{shift}" / "eval_episodes.csv"
        bls_zr = _aggregate_eval_episodes_iqm(bls_csv, WALKER_TASKS, "z_r")
        bls_val = _aggregate_eval_episodes_iqm(bls_csv, WALKER_TASKS, "bls")
        if bls_val is not None:
            rows.append(_make_zeroshot_v2_row(
                section, "ood", "BLS", bls_val, bls_zr, "GPU", "T6.5 (GPU)"
            ))

        if not t62_seeds_df.empty:
            for cond, m_label, dev in (
                ("cem_z", "CEM", "CPU"),
                ("cmaes_z", "CMA-ES (full-cov)", "CPU"),
                ("lola_z", "LoLA", "GPU"),
                ("rela_z", "ReLA", "GPU"),
            ):
                agg = _aggregate_t62_seeds_v2(t62_seeds_df, shift, cond, m_label, dev)
                _append_ft(section, "ood", m_label, agg)

        ucb_agg = _aggregate_ft_runs_v2(inputs_dir / "walker" / f"optibfm_z_{shift}", WALKER_TASKS, "GPU", "T6.5 (GPU)")
        _append_ft(section, "ood", "OpTI-BFM UCB", ucb_agg)

    df_all = pd.DataFrame(rows)
    if df_all.empty:
        return df_all, df_all
    return df_all[~df_all["in_progress"]].copy(), df_all[df_all["in_progress"]].copy()


def _format_v2_row_cells(r: pd.Series) -> Tuple[str, str, str, str, str, str]:
    """Format (n, z_r, 800k, delta, ci, select) strings for a v2 summary row."""
    n_str = "—" if pd.isna(r["n_seeds"]) else str(int(r["n_seeds"]))
    if pd.isna(r["zr_iqm"]):
        zr_str = f"— ({r['zr_device']})" if r["zr_device"] else "n/a"
    else:
        flag = "*" if bool(r["zr_disagree"]) else ""
        zr_str = f"{float(r['zr_iqm']):.1f}{flag} ({r['zr_device']})"
    iqm_800k = f"{float(r['final_iqm']):.1f}"
    delta_str = "—" if pd.isna(r["delta_vs_zr"]) else f"{float(r['delta_vs_zr']):+.1f}"
    ci_str = (
        "—"
        if pd.isna(r["ci_low"]) or pd.isna(r["ci_high"])
        else f"[{float(r['ci_low']):.1f}, {float(r['ci_high']):.1f}]"
    )
    sel_str = "—" if pd.isna(r["select_iqm"]) else f"{float(r['select_iqm']):.1f}"
    return n_str, zr_str, iqm_800k, delta_str, ci_str, sel_str


def to_markdown_v2_main(df_main: pd.DataFrame) -> str:
    """Format per-setting v2 main tables as Markdown sections."""
    sections: List[str] = []
    for section, sub in df_main.groupby("section", sort=False):
        include_source = str(sub["kind"].iloc[0]) == "ood"
        header = "| Method | n | z_r (same run, device) | 800k IQM | Δ vs z_r | 95% CI of 800k IQM | select IQM |"
        align = "|---|---:|---:|---:|---:|---:|---:|"
        if include_source:
            header += " Source |"
            align += "---|"
        lines = [f"### {section}", "", header, align]
        for _, r in sub.iterrows():
            n_s, zr_s, i_s, d_s, ci_s, sel_s = _format_v2_row_cells(r)
            row_s = f"| {r['method']} | {n_s} | {zr_s} | {i_s} | {d_s} | {ci_s} | {sel_s} |"
            if include_source:
                row_s += f" {r['source']} |"
            lines.append(row_s)
        sections.append("\n".join(lines))
    return "\n\n".join(sections) + ("\n" if sections else "")


def to_markdown_v2_in_progress(df_inp: pd.DataFrame) -> str:
    """Format in-progress (n < 10) rows as a single Markdown table."""
    if df_inp.empty:
        return ""
    lines = [
        "| Setting | Method | n | z_r (same run, device) | 800k IQM | Δ vs z_r | 95% CI of 800k IQM | select IQM | Source |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, r in df_inp.iterrows():
        n_s, zr_s, i_s, d_s, ci_s, sel_s = _format_v2_row_cells(r)
        lines.append(
            f"| {r['section']} | {r['method']} | {n_s} | {zr_s} | {i_s} | {d_s} | {ci_s} | {sel_s} | {r['source']} |"
        )
    return "\n".join(lines) + "\n"


V3_METHOD_ORDER: Tuple[str, ...] = (
    "Frozen FB z_r",
    "BLS",
    "OpTI-BFM UCB",
    "OpTI-BFM TS",
    "Soft FB z_r (frozen)",
    "ReLA",
    "LoLA",
)


def summarize_v3_tables(
    inputs_dir: Path,
    t62_ref_csv: Path,
    t62_seeds_csv: Path,
    t61_inputs_dir: Optional[Path] = Path("tasks/T6.1-ood-fuzzy/data/inputs"),
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build v3 per-setting main tables, in-progress table, and z_r candidate log."""
    df_v2_main, df_v2_inp = summarize_v2_tables(inputs_dir, t62_ref_csv, t62_seeds_csv)
    df_v2 = pd.concat([df_v2_main, df_v2_inp], ignore_index=True)
    if df_v2.empty:
        return df_v2, df_v2, df_v2

    # Optional T6.1 clean walker z_r candidate
    t61_clean_zr: Optional[float] = None
    if t61_inputs_dir is not None:
        t61_csv = t61_inputs_dir / "frozen_fb" / "clean" / "frozen_fb_clean" / "table6.csv"
        if t61_csv.exists():
            t61_clean_zr = _aggregate_single_table6(t61_csv, WALKER_TASKS)

    cand_rows: List[Dict[str, object]] = []
    main_rows: List[Dict[str, object]] = []
    inp_rows: List[Dict[str, object]] = []

    for section, sub in df_v2.groupby("section", sort=False):
        cands: List[Tuple[float, str, str, str]] = []
        for _, r in sub.iterrows():
            if pd.notna(r["zr_iqm"]) and str(r["method"]) not in ("Frozen FB z_goal", "BLS (z_goal anchor)"):
                m_name = "BLS" if str(r["method"]) == "BLS (z_r anchor)" else str(r["method"])
                cands.append((float(r["zr_iqm"]), m_name, str(r["source"]), str(r["zr_device"])))
        if section == "Clean walker" and t61_clean_zr is not None:
            cands.append((t61_clean_zr, "Frozen FB z_r (T6.1)", "T6.1 (idlab)", "idlab"))

        if not cands:
            continue
        best_zr, best_method, best_src, best_dev = max(cands, key=lambda x: x[0])
        for val, m_name, src, dev in cands:
            cand_rows.append({
                "section": section,
                "candidate_method": m_name,
                "zr_iqm": val,
                "source": src,
                "device": dev,
                "chosen": val == best_zr and m_name == best_method and src == best_src,
            })

        t62_methods = [
            str(r["method"])
            for _, r in sub.iterrows()
            if str(r["method"]) in V3_METHOD_ORDER and str(r["source"]).startswith("T6.2")
        ]
        note = f"Frozen FB z_r 取自 {best_src.split(' ')[0]} {best_method}（{best_dev}，{best_zr:.1f}）"
        if t62_methods:
            note += f"；{'、'.join(t62_methods)} 取自 T6.2"
        note += "。"

        # Always add Frozen FB z_r first
        main_rows.append({
            "section": section,
            "method": "Frozen FB z_r",
            "n_seeds": np.nan,
            "final_iqm": best_zr,
            "select_iqm": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "delta_vs_zr": np.nan,
            "source": best_src,
            "note": note,
        })

        row_by_method: Dict[str, pd.Series] = {}
        for _, r in sub.iterrows():
            m = "BLS" if str(r["method"]) == "BLS (z_r anchor)" else str(r["method"])
            if m in V3_METHOD_ORDER and m != "Frozen FB z_r":
                row_by_method[m] = r

        for m in V3_METHOD_ORDER:
            if m == "Frozen FB z_r" or m not in row_by_method:
                continue
            r = row_by_method[m]
            is_zs = m in ("BLS", "Soft FB z_r (frozen)")
            final_iqm = float(r["final_iqm"])
            delta = final_iqm - best_zr
            rec = {
                "section": section,
                "method": m,
                "n_seeds": r["n_seeds"],
                "final_iqm": final_iqm,
                "select_iqm": np.nan if is_zs else r["select_iqm"],
                "ci_low": np.nan if is_zs else r["ci_low"],
                "ci_high": np.nan if is_zs else r["ci_high"],
                "delta_vs_zr": delta,
                "source": r["source"],
                "note": note,
            }
            if bool(r["in_progress"]):
                inp_rows.append(rec)
            else:
                main_rows.append(rec)

    return pd.DataFrame(main_rows), pd.DataFrame(inp_rows), pd.DataFrame(cand_rows)


def _format_v3_cells(r: pd.Series) -> Tuple[str, str, str, str]:
    """Format (800k IQM, select IQM, 95% CI, delta) strings for a v3 row."""
    iqm_800k = f"{float(r['final_iqm']):.1f}"
    sel_str = "—" if pd.isna(r["select_iqm"]) else f"{float(r['select_iqm']):.1f}"
    ci_str = (
        "—"
        if pd.isna(r["ci_low"]) or pd.isna(r["ci_high"])
        else f"[{float(r['ci_low']):.1f}, {float(r['ci_high']):.1f}]"
    )
    if pd.isna(r["delta_vs_zr"]):
        delta_str = "—"
    else:
        d_val = float(r["delta_vs_zr"])
        if abs(d_val) < 0.05:
            d_val = 0.0
        delta_str = f"{d_val:+.1f}"
    return iqm_800k, sel_str, ci_str, delta_str


def to_markdown_v3_main(df_main: pd.DataFrame) -> str:
    """Format per-setting v3 main tables as Markdown sections with one-line notes."""
    sections: List[str] = []
    for section, sub in df_main.groupby("section", sort=False):
        lines = [
            f"### {section}",
            "",
            "| Method | 800k IQM | select IQM | 95% CI of 800k IQM | Δ vs z_r |",
            "|---|---:|---:|---:|---:|",
        ]
        for _, r in sub.iterrows():
            i_s, sel_s, ci_s, d_s = _format_v3_cells(r)
            lines.append(f"| {r['method']} | {i_s} | {sel_s} | {ci_s} | {d_s} |")
        note = str(sub["note"].iloc[0])
        if note:
            lines.extend(["", f"註：{note}"])
        sections.append("\n".join(lines))
    return "\n\n".join(sections) + ("\n" if sections else "")


def to_markdown_v3_in_progress(df_inp: pd.DataFrame) -> str:
    """Format v3 in-progress (n < 10) rows as a single Markdown table."""
    if df_inp.empty:
        return ""
    lines = [
        "| Setting | Method | n | 800k IQM | select IQM | 95% CI of 800k IQM | Δ vs z_r |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in df_inp.iterrows():
        n_s = "—" if pd.isna(r["n_seeds"]) else str(int(r["n_seeds"]))
        i_s, sel_s, ci_s, d_s = _format_v3_cells(r)
        lines.append(f"| {r['section']} | {r['method']} | {n_s} | {i_s} | {sel_s} | {ci_s} | {d_s} |")
    return "\n".join(lines) + "\n"


V4_ROW_ORDER: Tuple[str, ...] = (
    "Frozen FB",
    "Soft FB",
    "BLS",
    "OpTI-BFM (UCB)",
    "OpTI-BFM (TS)",
    "ReLA",
    "LoLA",
)
V4_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("walker / clean", "Clean walker"),
    ("walker / friction_mild", "OOD walker friction_mild"),
    ("walker / friction_high_mild", "OOD walker friction_high_mild"),
    ("walker / actuator_mild", "OOD walker actuator_mild"),
    ("quadruped / clean", "Clean quadruped"),
    ("point_mass_maze / clean", "Clean point_mass_maze"),
    ("point_mass_maze / clean (z_goal)", ""),
)


def summarize_v4_table(
    inputs_dir: Path,
    t62_ref_csv: Path,
    t62_seeds_csv: Path,
    t61_inputs_dir: Optional[Path] = Path("tasks/T6.1-ood-fuzzy/data/inputs"),
) -> pd.DataFrame:
    """Build single-IQM main comparison table (v4) across all active settings."""
    df_v3_main, df_v3_inp, _ = summarize_v3_tables(
        inputs_dir, t62_ref_csv, t62_seeds_csv, t61_inputs_dir=t61_inputs_dir
    )
    df_v3 = pd.concat([df_v3_main, df_v3_inp], ignore_index=True)

    method_map = {
        "Frozen FB z_r": "Frozen FB",
        "Soft FB z_r (frozen)": "Soft FB",
        "BLS": "BLS",
        "OpTI-BFM UCB": "OpTI-BFM (UCB)",
        "OpTI-BFM TS": "OpTI-BFM (TS)",
        "ReLA": "ReLA",
        "LoLA": "LoLA",
    }

    rows: List[Dict[str, object]] = []
    for col_label, v3_sec in V4_COLUMNS:
        if col_label == "point_mass_maze / clean (z_goal)":
            goal_csv = inputs_dir / "point_mass_maze" / "bls" / "z_goal" / "eval_episodes.csv"
            tasks = ALL_DOMAIN_TASKS["point_mass_maze"]
            fb_goal = _aggregate_eval_episodes_iqm(goal_csv, tasks, "z_goal")
            bls_goal = _aggregate_eval_episodes_iqm(goal_csv, tasks, "bls")
            for m in V4_ROW_ORDER:
                val = fb_goal if m == "Frozen FB" else (bls_goal if m == "BLS" else None)
                cell = "" if val is None else f"{val:.1f}"
                rows.append({
                    "method": m,
                    "column": col_label,
                    "iqm": val if val is not None else np.nan,
                    "n_seeds": np.nan,
                    "cell": cell,
                })
            continue

        sub = df_v3[df_v3["section"] == v3_sec]
        by_m = {method_map[str(r["method"])]: r for _, r in sub.iterrows() if str(r["method"]) in method_map}
        for m in V4_ROW_ORDER:
            if m not in by_m:
                rows.append({"method": m, "column": col_label, "iqm": np.nan, "n_seeds": np.nan, "cell": ""})
                continue
            r = by_m[m]
            n_seeds = r["n_seeds"]
            if pd.notna(n_seeds) and int(n_seeds) < 10:
                rows.append({
                    "method": m,
                    "column": col_label,
                    "iqm": np.nan,
                    "n_seeds": int(n_seeds),
                    "cell": "-",
                })
            else:
                val = float(r["final_iqm"]) if m in ("Frozen FB", "Soft FB", "BLS") else float(r["select_iqm"])
                rows.append({
                    "method": m,
                    "column": col_label,
                    "iqm": val,
                    "n_seeds": n_seeds,
                    "cell": f"{val:.1f}",
                })

    return pd.DataFrame(rows)


def to_markdown_v4_table(df_v4: pd.DataFrame) -> str:
    """Format v4 single-IQM main table as Markdown."""
    cols = [c for c, _ in V4_COLUMNS]
    return _pivot_table_markdown(df_v4, V4_ROW_ORDER, cols, "column")


MAIN_DELTA_COLUMNS: Tuple[Tuple[str, str, str], ...] = (
    ("walker / clean", "walker", "clean"),
    ("walker / friction_mild", "walker", "friction_mild"),
    ("walker / friction_high_mild", "walker", "friction_high_mild"),
    ("walker / actuator_mild", "walker", "actuator_mild"),
    ("walker / actuator_high_mild", "walker", "actuator_high_mild"),
    ("quadruped / clean", "quadruped", "clean"),
    ("point_mass_maze / clean", "point_mass_maze", "clean"),
)

MAIN_DELTA_NO_ADAPT_SECTION = "不適應（0 次 OOD 互動）"
MAIN_DELTA_ONLINE_SECTION = "線上適應（800k env steps）"

MAIN_DELTA_NO_ADAPT_METHODS: Tuple[str, ...] = (
    "Frozen FB z_r",
    "BLS",
    "Soft FB",
)

MAIN_DELTA_ONLINE_METHODS: Tuple[str, ...] = (
    "直接搜 z (CMA-ES full-cov)",
    "ANFIS (sep-CMA-ES)",
    "OpTI-BFM (UCB)",
    "OpTI-BFM (TS)",
    "ReLA",
    "LoLA",
)


def bootstrap_delta_iqm_ci(
    arr_selected: np.ndarray,
    base_arr: np.ndarray,
    n_resamples: int = 10000,
    seed: int = 0,
) -> Tuple[float, float]:
    """Compute 95% paired percentile bootstrap CI of (select_iqm - zr_iqm) over seeds."""
    if arr_selected.ndim == 2:
        arr_selected = arr_selected[:, np.newaxis, :]
    if base_arr.ndim == 2:
        base_arr = base_arr[:, np.newaxis, :]
    n_seeds = arr_selected.shape[0]
    if n_seeds == 0 or base_arr.shape[0] != n_seeds:
        raise ValueError("arr_selected and base_arr must be non-empty with equal seed counts")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_seeds, size=(n_resamples, n_seeds))
    boot = np.array(
        [
            table6_aggregate(arr_selected[idx[i]])[0] - table6_aggregate(base_arr[idx[i]])[0]
            for i in range(n_resamples)
        ],
        dtype=np.float64,
    )
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def _aggregate_ft_delta(
    algo_dir: Path,
    tasks: Sequence[str],
    n_resamples: int = 10000,
) -> Optional[Dict[str, object]]:
    """Aggregate ft* runs using select_best_step (>0) and paired delta vs same-run baseline_table6."""
    if not algo_dir.exists():
        return None
    seed_dirs = sorted(algo_dir.glob("ft*"))
    valid_dirs = [d for d in seed_dirs if (d / "table6.csv").exists()]
    if not valid_dirs:
        return None
    runs = [pd.read_csv(d / "table6.csv").set_index("step")[list(tasks)] for d in valid_dirs]
    steps = runs[0].index
    assert all(r.index.equals(steps) for r in runs), (
        f"{algo_dir}: runs must share eval steps"
    )
    arr = np.stack([r.to_numpy(dtype=np.float64) for r in runs])
    per_step = table6_aggregate(arr)
    best = select_best_step(per_step, steps)
    select_iqm = float(per_step[best])
    selected_step = int(steps[best])

    base_runs: List[np.ndarray] = []
    for d in valid_dirs:
        b_csv = d / "baseline_table6.csv"
        if b_csv.exists():
            b_arr = pd.read_csv(b_csv).set_index("step")[list(tasks)].to_numpy(dtype=np.float64)
            base_runs.append(b_arr)

    if len(base_runs) == len(valid_dirs):
        base_arr = np.stack(base_runs)  # [seeds, 1, tasks]
        zr_iqm = float(table6_aggregate(base_arr)[0])
        per_seed_zr = [
            float(table6_aggregate(base_arr[i : i + 1])[0]) for i in range(len(valid_dirs))
        ]
        zr_disagree = len({round(v, 4) for v in per_seed_zr}) > 1
        delta_vs_zr = float(select_iqm - zr_iqm)
        ci_low, ci_high = bootstrap_delta_iqm_ci(
            arr[:, best : best + 1, :], base_arr, n_resamples=n_resamples
        )
        note = ""
    else:
        zr_iqm = float("nan")
        zr_disagree = False
        delta_vs_zr = float("nan")
        ci_low = float("nan")
        ci_high = float("nan")
        note = "缺少同執行 baseline_table6.csv"

    return {
        "n_seeds": len(valid_dirs),
        "selected_step": selected_step,
        "abs_iqm": select_iqm,
        "zr_iqm": zr_iqm,
        "zr_disagree": zr_disagree,
        "delta_vs_zr": delta_vs_zr,
        "delta_ci_low": ci_low,
        "delta_ci_high": ci_high,
        "note": note,
    }


def _aggregate_baseline_dir_iqm(algo_dir: Path, tasks: Sequence[str]) -> Optional[float]:
    """Compute Table-6 IQM of baseline_table6.csv across ft* runs in algo_dir."""
    if not algo_dir.exists():
        return None
    base_runs = [
        pd.read_csv(d / "baseline_table6.csv").set_index("step")[list(tasks)].to_numpy(dtype=np.float64)
        for d in sorted(algo_dir.glob("ft*"))
        if (d / "baseline_table6.csv").exists()
    ]
    if not base_runs:
        return None
    base_arr = np.stack(base_runs)
    return float(table6_aggregate(base_arr)[0])


def _fmt_signed(val: float) -> str:
    """Format a signed delta value avoiding '-0.0'."""
    v = 0.0 if abs(val) < 0.05 else val
    return f"{v:+.1f}"


def _format_main_delta_cell(row: Dict[str, object]) -> str:
    """Format a single cell of main_table_delta for Markdown display."""
    method = str(row["method"])
    status = str(row["status"])
    device = str(row["device"])

    if status == "running":
        return "執行中"

    abs_iqm = row["abs_iqm"]
    zr_iqm = row["zr_iqm"]
    delta = row["delta_vs_zr"]

    if method == "Frozen FB z_r":
        if pd.isna(abs_iqm):
            return "執行中"
        return f"{float(abs_iqm):.1f}<br>({device})"

    if method == "BLS":
        if pd.isna(abs_iqm):
            return "執行中"
        if pd.isna(delta) or pd.isna(zr_iqm):
            return f"{float(abs_iqm):.1f} (缺同執行 z_r)<br>({device})"
        return f"{_fmt_signed(float(delta))}<br>({float(abs_iqm):.1f} vs {float(zr_iqm):.1f}; {device})"

    if method == "Soft FB":
        if pd.isna(abs_iqm):
            return "執行中"
        if pd.isna(delta) or pd.isna(zr_iqm):
            return f"{float(abs_iqm):.1f} (Δ 留空：無同裝置基準)<br>({device})"
        return f"{_fmt_signed(float(delta))}<br>({float(abs_iqm):.1f} vs {float(zr_iqm):.1f}; {device})"

    # Online adaptation methods
    n_seeds = int(row["n_seeds"])
    expected = int(row["expected_seeds"])
    n_tag = f"{n_seeds}/{expected}; " if n_seeds < expected else ""
    star = "*" if bool(row["zr_disagree"]) else ""

    if pd.isna(delta) or pd.isna(zr_iqm):
        return f"{float(abs_iqm):.1f} (缺同執行 z_r)<br>({n_tag}{device})"

    ci_lo = row["delta_ci_low"]
    ci_hi = row["delta_ci_high"]
    ci_str = (
        f" [{_fmt_signed(float(ci_lo))}, {_fmt_signed(float(ci_hi))}]"
        if pd.notna(ci_lo) and pd.notna(ci_hi)
        else ""
    )
    return (
        f"{_fmt_signed(float(delta))}{ci_str}<br>"
        f"({float(abs_iqm):.1f} vs {float(zr_iqm):.1f}{star}; {n_tag}{device})"
    )


def summarize_main_table_delta(
    inputs_dir: Path,
    t62_inputs_dir: Path = Path("tasks/T6.2-faster-update-algo/data/inputs"),
    n_resamples: int = 10000,
    soft_fb_devices: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Build main comparison table expressed as delta vs same-run z_r with device labels.

    Two sections:
      - No adaptation (0 OOD env steps): Frozen FB z_r, BLS, Soft FB
      - Online adaptation (800k env steps, select IQM excluding step 0):
        CMA-ES (z), ANFIS (sep-CMA-ES), OpTI-BFM (UCB), OpTI-BFM (TS), ReLA, LoLA
    """
    sfb_dev_map: Dict[str, str] = {
        col: "idlab1 GPU0" for col, _, _ in MAIN_DELTA_COLUMNS
    }
    if soft_fb_devices:
        sfb_dev_map.update(soft_fb_devices)

    rows: List[Dict[str, object]] = []

    def _push(
        section: str,
        method: str,
        col_label: str,
        domain: str,
        shift: str,
        status: str,
        n_seeds: Optional[int],
        expected_seeds: Optional[int],
        selected_step: Optional[int],
        delta_vs_zr: Optional[float],
        delta_ci_low: Optional[float],
        delta_ci_high: Optional[float],
        abs_iqm: Optional[float],
        zr_iqm: Optional[float],
        zr_disagree: bool,
        device: str,
        source: str,
        note: str = "",
    ) -> None:
        rec: Dict[str, object] = {
            "section": section,
            "method": method,
            "column": col_label,
            "domain": domain,
            "shift": shift,
            "status": status,
            "n_seeds": n_seeds if n_seeds is not None else np.nan,
            "expected_seeds": expected_seeds if expected_seeds is not None else np.nan,
            "selected_step": selected_step if selected_step is not None else np.nan,
            "delta_vs_zr": delta_vs_zr if delta_vs_zr is not None else np.nan,
            "delta_ci_low": delta_ci_low if delta_ci_low is not None else np.nan,
            "delta_ci_high": delta_ci_high if delta_ci_high is not None else np.nan,
            "abs_iqm": abs_iqm if abs_iqm is not None else np.nan,
            "zr_iqm": zr_iqm if zr_iqm is not None else np.nan,
            "zr_disagree": zr_disagree,
            "device": device,
            "source": source,
            "note": note,
        }
        rec["cell"] = _format_main_delta_cell(rec)
        rows.append(rec)

    for col_label, domain, shift in MAIN_DELTA_COLUMNS:
        tasks = ALL_DOMAIN_TASKS[domain]

        # Collect same-column Frozen FB z_r references keyed by device.
        # Preference order for each device: anfis_z batch-1 baseline_table6, then bls_z batch-2.
        zr_by_device: Dict[str, Tuple[float, str, str]] = {}
        if domain == "walker" and shift == "clean":
            bls_csv = inputs_dir / "walker" / "bls" / "main" / "eval_episodes.csv"
            v_gpu = _aggregate_eval_episodes_iqm(bls_csv, tasks, "z_r")
            if v_gpu is not None:
                zr_by_device["idlab1 GPU0"] = (
                    v_gpu,
                    "data/inputs/walker/bls/main/eval_episodes.csv",
                    "BLS batch 2 評估",
                )
            for cond in ("optibfm_z", "optibfm_ts_z", "lola_z"):
                v_cpu = _aggregate_baseline_dir_iqm(inputs_dir / "walker" / cond, tasks)
                if v_cpu is not None:
                    zr_by_device["DiCOS CPU"] = (
                        v_cpu,
                        f"data/inputs/walker/{cond}/ft*/baseline_table6.csv",
                        "",
                    )
                    break
        elif domain == "walker":
            v_gpu = _aggregate_baseline_dir_iqm(inputs_dir / "walker" / f"optibfm_z_{shift}", tasks)
            if v_gpu is not None:
                zr_by_device["idlab1 GPU0"] = (
                    v_gpu,
                    f"data/inputs/walker/optibfm_z_{shift}/ft*/baseline_table6.csv",
                    "",
                )
            else:
                bls_csv = inputs_dir / "walker" / f"bls_{shift}" / "eval_episodes.csv"
                v_bls_gpu = _aggregate_eval_episodes_iqm(bls_csv, tasks, "z_r")
                if v_bls_gpu is not None:
                    zr_by_device["idlab1 GPU0"] = (
                        v_bls_gpu,
                        f"data/inputs/walker/bls_{shift}/eval_episodes.csv",
                        "BLS batch 2 評估",
                    )
            v_t62_cpu = _aggregate_baseline_dir_iqm(t62_inputs_dir / "cmaes_z" / shift, tasks)
            if v_t62_cpu is not None:
                zr_by_device["T6.2 CPU"] = (
                    v_t62_cpu,
                    f"tasks/T6.2-faster-update-algo/data/inputs/cmaes_z/{shift}/ft*/baseline_table6.csv",
                    "",
                )
            v_t62_gpu = _aggregate_baseline_dir_iqm(t62_inputs_dir / "rela_z" / shift, tasks)
            if v_t62_gpu is not None:
                zr_by_device["T6.2 GPU"] = (
                    v_t62_gpu,
                    f"tasks/T6.2-faster-update-algo/data/inputs/rela_z/{shift}/ft*/baseline_table6.csv",
                    "",
                )
        else:
            # quadruped / clean or point_mass_maze / clean
            for cond in ("lola_z", "rela_z"):
                v_gpu = _aggregate_baseline_dir_iqm(inputs_dir / domain / cond, tasks)
                if v_gpu is not None:
                    zr_by_device["idlab1 GPU0"] = (
                        v_gpu,
                        f"data/inputs/{domain}/{cond}/ft*/baseline_table6.csv",
                        "",
                    )
                    break
            v_cpu = _aggregate_baseline_dir_iqm(inputs_dir / domain / "cmaes_z", tasks)
            if v_cpu is not None:
                zr_by_device["idlab1 CPU"] = (
                    v_cpu,
                    f"data/inputs/{domain}/cmaes_z/ft*/baseline_table6.csv",
                    "",
                )
            else:
                bls_csv = inputs_dir / domain / "bls" / "z_r" / "eval_episodes.csv"
                v_bls_cpu = _aggregate_eval_episodes_iqm(bls_csv, tasks, "z_r")
                if v_bls_cpu is not None:
                    zr_by_device["idlab1 CPU"] = (
                        v_bls_cpu,
                        f"data/inputs/{domain}/bls/z_r/eval_episodes.csv",
                        "",
                    )

        # 1. Frozen FB z_r (prefer idlab1 GPU0, else first available device)
        if "idlab1 GPU0" in zr_by_device:
            fb_dev = "idlab1 GPU0"
            fb_val, fb_src, fb_note = zr_by_device[fb_dev]
            _push(
                MAIN_DELTA_NO_ADAPT_SECTION, "Frozen FB z_r", col_label, domain, shift,
                "done", 1, 1, None, None, None, None, fb_val, fb_val, False, fb_dev, fb_src, fb_note,
            )
        elif zr_by_device:
            fb_dev = next(iter(zr_by_device))
            fb_val, fb_src, fb_note = zr_by_device[fb_dev]
            _push(
                MAIN_DELTA_NO_ADAPT_SECTION, "Frozen FB z_r", col_label, domain, shift,
                "done", 1, 1, None, None, None, None, fb_val, fb_val, False, fb_dev, fb_src, fb_note,
            )
        else:
            _push(
                MAIN_DELTA_NO_ADAPT_SECTION, "Frozen FB z_r", col_label, domain, shift,
                "running", 0, 1, None, None, None, None, None, None, False, "", "",
            )

        # 2. BLS (delta = BLS - same-run z_r)
        if domain == "walker" and shift == "clean":
            bls_csv = inputs_dir / "walker" / "bls" / "main" / "eval_episodes.csv"
            bls_src = "data/inputs/walker/bls/main/eval_episodes.csv"
            bls_dev = "idlab1 GPU0"
        elif domain == "walker":
            bls_csv = inputs_dir / "walker" / f"bls_{shift}" / "eval_episodes.csv"
            bls_src = f"data/inputs/walker/bls_{shift}/eval_episodes.csv"
            bls_dev = "idlab1 GPU0"
        else:
            bls_csv = inputs_dir / domain / "bls" / "z_r" / "eval_episodes.csv"
            bls_src = f"data/inputs/{domain}/bls/z_r/eval_episodes.csv"
            bls_dev = "idlab1 CPU"

        bls_val = _aggregate_eval_episodes_iqm(bls_csv, tasks, "bls")
        bls_zr = _aggregate_eval_episodes_iqm(bls_csv, tasks, "z_r")
        if bls_val is not None:
            bls_delta = float(bls_val - bls_zr) if bls_zr is not None else None
            _push(
                MAIN_DELTA_NO_ADAPT_SECTION, "BLS", col_label, domain, shift,
                "done", 1, 1, None, bls_delta, None, None, bls_val, bls_zr, False, bls_dev, bls_src,
            )
        else:
            _push(
                MAIN_DELTA_NO_ADAPT_SECTION, "BLS", col_label, domain, shift,
                "running", 0, 1, None, None, None, None, None, None, False, bls_dev, "",
            )

        # 3. Soft FB (delta only vs same-column, same-device Frozen FB z_r; never cross-device)
        if domain == "walker" and shift != "clean":
            sfb_csv = inputs_dir / "walker" / f"soft_fb_zr_{shift}" / "table6.csv"
            sfb_src = f"data/inputs/walker/soft_fb_zr_{shift}/table6.csv"
        else:
            sfb_csv = inputs_dir / domain / "soft_fb_zr" / "table6.csv"
            sfb_src = f"data/inputs/{domain}/soft_fb_zr/table6.csv"

        sfb_dev = sfb_dev_map[col_label]
        sfb_val = _aggregate_single_table6(sfb_csv, tasks)
        if sfb_val is not None:
            if sfb_dev in zr_by_device:
                same_zr, same_src, same_note = zr_by_device[sfb_dev]
                sfb_delta: Optional[float] = float(sfb_val - same_zr)
                sfb_note = f"基準同裝置 Frozen FB z_r ({same_src})"
                if same_note:
                    sfb_note += f"；{same_note}"
                _push(
                    MAIN_DELTA_NO_ADAPT_SECTION, "Soft FB", col_label, domain, shift,
                    "done", 1, 1, None, sfb_delta, None, None, sfb_val, same_zr, False, sfb_dev, sfb_src, sfb_note,
                )
            else:
                sfb_note = f"無同裝置（{sfb_dev}）Frozen FB z_r 基準，不跨裝置相減"
                _push(
                    MAIN_DELTA_NO_ADAPT_SECTION, "Soft FB", col_label, domain, shift,
                    "done", 1, 1, None, None, None, None, sfb_val, None, False, sfb_dev, sfb_src, sfb_note,
                )
        else:
            _push(
                MAIN_DELTA_NO_ADAPT_SECTION, "Soft FB", col_label, domain, shift,
                "running", 0, 1, None, None, None, None, None, None, False, sfb_dev, "",
            )

        # 4..9 Online adaptation methods (800k env steps)
        if domain == "walker" and shift == "clean":
            online_specs: Tuple[Tuple[str, Path, str, str], ...] = (
                ("直接搜 z (CMA-ES full-cov)", inputs_dir / "walker" / "cmaes_z", "DiCOS CPU", "data/inputs/walker/cmaes_z/ft*"),
                ("ANFIS (sep-CMA-ES)", inputs_dir / "walker" / "cmaes_anfis", "DiCOS CPU", "data/inputs/walker/cmaes_anfis/ft*"),
                ("OpTI-BFM (UCB)", inputs_dir / "walker" / "optibfm_z", "DiCOS CPU", "data/inputs/walker/optibfm_z/ft*"),
                ("OpTI-BFM (TS)", inputs_dir / "walker" / "optibfm_ts_z", "DiCOS CPU", "data/inputs/walker/optibfm_ts_z/ft*"),
                ("ReLA", inputs_dir / "walker" / "rela_z", "DiCOS A100/V100", "data/inputs/walker/rela_z/ft*"),
                ("LoLA", inputs_dir / "walker" / "lola_z", "DiCOS CPU", "data/inputs/walker/lola_z/ft*"),
            )
        elif domain == "walker":
            online_specs = (
                ("直接搜 z (CMA-ES full-cov)", t62_inputs_dir / "cmaes_z" / shift, "T6.2 CPU", f"tasks/T6.2-faster-update-algo/data/inputs/cmaes_z/{shift}/ft*"),
                ("ANFIS (sep-CMA-ES)", t62_inputs_dir / "cmaes_anfis" / shift, "T6.2 CPU", f"tasks/T6.2-faster-update-algo/data/inputs/cmaes_anfis/{shift}/ft*"),
                ("OpTI-BFM (UCB)", inputs_dir / "walker" / f"optibfm_z_{shift}", "idlab1 GPU0", f"data/inputs/walker/optibfm_z_{shift}/ft*"),
                ("OpTI-BFM (TS)", inputs_dir / "walker" / f"optibfm_ts_z_{shift}", "DiCOS CPU", f"data/inputs/walker/optibfm_ts_z_{shift}/ft*"),
                ("ReLA", t62_inputs_dir / "rela_z" / shift, "T6.2 GPU", f"tasks/T6.2-faster-update-algo/data/inputs/rela_z/{shift}/ft*"),
                ("LoLA", t62_inputs_dir / "lola_z" / shift, "T6.2 GPU", f"tasks/T6.2-faster-update-algo/data/inputs/lola_z/{shift}/ft*"),
            )
        elif domain == "quadruped":
            online_specs = (
                ("直接搜 z (CMA-ES full-cov)", inputs_dir / "quadruped" / "cmaes_z", "idlab1 CPU", "data/inputs/quadruped/cmaes_z/ft*"),
                ("ANFIS (sep-CMA-ES)", inputs_dir / "quadruped" / "cmaes_anfis", "DiCOS CPU", "data/inputs/quadruped/cmaes_anfis/ft*"),
                ("OpTI-BFM (UCB)", inputs_dir / "quadruped" / "optibfm_z", "DiCOS CPU", "data/inputs/quadruped/optibfm_z/ft*"),
                ("OpTI-BFM (TS)", inputs_dir / "quadruped" / "optibfm_ts_z", "DiCOS CPU", "data/inputs/quadruped/optibfm_ts_z/ft*"),
                ("ReLA", inputs_dir / "quadruped" / "rela_z", "idlab1 GPU0", "data/inputs/quadruped/rela_z/ft*"),
                ("LoLA", inputs_dir / "quadruped" / "lola_z", "idlab1 GPU0", "data/inputs/quadruped/lola_z/ft*"),
            )
        else:
            # point_mass_maze / clean
            online_specs = (
                ("直接搜 z (CMA-ES full-cov)", inputs_dir / "point_mass_maze" / "cmaes_z", "idlab1 CPU", "data/inputs/point_mass_maze/cmaes_z/ft*"),
                ("ANFIS (sep-CMA-ES)", inputs_dir / "point_mass_maze" / "cmaes_anfis", "DiCOS CPU", "data/inputs/point_mass_maze/cmaes_anfis/ft*"),
                ("OpTI-BFM (UCB)", inputs_dir / "point_mass_maze" / "optibfm_z", "DiCOS CPU", "data/inputs/point_mass_maze/optibfm_z/ft*"),
                ("OpTI-BFM (TS)", inputs_dir / "point_mass_maze" / "optibfm_ts_z", "DiCOS CPU", "data/inputs/point_mass_maze/optibfm_ts_z/ft*"),
                ("ReLA", inputs_dir / "point_mass_maze" / "rela_z", "DiCOS GPU", "data/inputs/point_mass_maze/rela_z/ft*"),
                ("LoLA", inputs_dir / "point_mass_maze" / "lola_z", "idlab1 GPU0", "data/inputs/point_mass_maze/lola_z/ft*"),
            )

        for m_label, algo_dir, dev, src in online_specs:
            agg = _aggregate_ft_delta(algo_dir, tasks, n_resamples=n_resamples)
            if agg is None:
                _push(
                    MAIN_DELTA_ONLINE_SECTION, m_label, col_label, domain, shift,
                    "running", 0, 10, None, None, None, None, None, None, False, dev, "",
                )
            else:
                n_s = int(agg["n_seeds"])
                status = "done" if n_s >= 10 else "partial"
                note = str(agg["note"])
                if domain == "quadruped" and m_label == "ReLA" and n_s < 10:
                    note = "目前僅收齊 idlab1 GPU0 2 seeds（ft1000, ft1030）；其餘 8 seeds 於 DiCOS GPU 執行中"
                elif domain == "quadruped" and m_label == "OpTI-BFM (UCB)" and bool(agg["zr_disagree"]):
                    note = "ft1000..1080 z_r=538.8，ft1090 z_r=597.1（同為 DiCOS CPU 不同節點）"
                _push(
                    MAIN_DELTA_ONLINE_SECTION,
                    m_label,
                    col_label,
                    domain,
                    shift,
                    status,
                    n_s,
                    10,
                    int(agg["selected_step"]),
                    None if pd.isna(agg["delta_vs_zr"]) else float(agg["delta_vs_zr"]),
                    None if pd.isna(agg["delta_ci_low"]) else float(agg["delta_ci_low"]),
                    None if pd.isna(agg["delta_ci_high"]) else float(agg["delta_ci_high"]),
                    float(agg["abs_iqm"]),
                    None if pd.isna(agg["zr_iqm"]) else float(agg["zr_iqm"]),
                    bool(agg["zr_disagree"]),
                    dev,
                    src,
                    note,
                )

    return pd.DataFrame(rows)


def to_markdown_main_table_delta(df: pd.DataFrame) -> str:
    """Format main_table_delta DataFrame as a two-section Markdown report."""
    cols = [c for c, _, _ in MAIN_DELTA_COLUMNS]
    sections: List[str] = [
        "# 主表：相對同一次執行 $z_r$ 之差值（中間版）",
        "",
        "## 一、" + MAIN_DELTA_NO_ADAPT_SECTION,
        "",
        _pivot_table_markdown(
            df[df["section"] == MAIN_DELTA_NO_ADAPT_SECTION],
            MAIN_DELTA_NO_ADAPT_METHODS,
            cols,
            "column",
        ).rstrip("\n"),
        "",
        "## 二、" + MAIN_DELTA_ONLINE_SECTION,
        "",
        _pivot_table_markdown(
            df[df["section"] == MAIN_DELTA_ONLINE_SECTION],
            MAIN_DELTA_ONLINE_METHODS,
            cols,
            "column",
        ).rstrip("\n"),
        "",
        "### 說明",
        "",
        "- **線上適應格格式**：`Δ [95% CI]`，括號內為 `select IQM vs 同執行 z_r; (若不滿 10 標 n/10); 裝置`。`select IQM` 依 `table6_aggregate` 與 `select_best_step`（排除 step 0）計算；95% CI 為跨微調 seeds 成對 bootstrap（10,000 次重抽，`seed=0`）。",
        "- **BLS**：`Δ = BLS − 同執行 z_r`（皆由同一次 `eval_episodes.csv` 計算）。",
        "- **Frozen FB $z_r$ 與 Soft FB**：`Frozen FB z_r` 列絕對分數與裝置；`Soft FB` 僅與「同一欄、同一裝置」的 `Frozen FB z_r` 相減，無同裝置基準者留空並註記，不跨裝置相減。",
        "- **T6.2 資料**：Walker OOD 的 `直接搜 z (CMA-ES full-cov)`、`ANFIS (sep-CMA-ES)`、`ReLA`、`LoLA` 皆直接由 `tasks/T6.2-faster-update-algo/data/inputs/` 重算並套用 T6.5 `select_best_step`（排除 step 0）。",
    ]
    noted = df[df["note"].fillna("").astype(str).str.len() > 0]
    if not noted.empty:
        for _, r in noted.iterrows():
            if r["method"] == "Soft FB" and str(r["note"]).startswith("基準同裝置") and "BLS batch 2" not in str(r["note"]):
                continue
            if r["method"] == "Frozen FB z_r" and str(r["note"]) == "BLS batch 2 評估":
                sections.append(f"- **{r['column']} / {r['method']}**：{r['note']}。")
                continue
            sections.append(f"- **{r['column']} / {r['method']}**：{r['note']}。")
    return "\n".join(sections) + "\n"


TEST_EVAL_ALL_METHODS: Tuple[str, ...] = (
    *MAIN_DELTA_NO_ADAPT_METHODS,
    *MAIN_DELTA_ONLINE_METHODS,
)


def bootstrap_mean_ci(
    values: np.ndarray,
    n_resamples: int = 10000,
    seed: int = 0,
) -> Tuple[float, float]:
    """95% percentile bootstrap CI for the mean of 1D ``values`` across runs."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return (float("nan"), float("nan"))
    if arr.size == 1:
        v = float(arr[0])
        return (v, v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi))


def _format_test_cell(
    method: str,
    mean_val: float,
    ci_low: float,
    ci_high: float,
    abs_mean: float,
    zr_val: float,
    n_runs: int,
    is_online: bool,
) -> str:
    if method == "Frozen FB z_r":
        return "—" if pd.isna(abs_mean) else f"{abs_mean:.1f}"
    if pd.isna(mean_val):
        return "—"
    if is_online and pd.notna(ci_low) and pd.notna(ci_high):
        n_tag = f"; {n_runs}/10" if n_runs < 10 else ""
        return (
            f"{_fmt_signed(mean_val)} [{_fmt_signed(ci_low)}, {_fmt_signed(ci_high)}]"
            f"<br>({abs_mean:.1f} vs {zr_val:.1f}{n_tag})"
        )
    return f"{_fmt_signed(mean_val)}<br>({abs_mean:.1f} vs {zr_val:.1f})"


def summarize_test_eval_tables(
    test_csv_paths: Sequence[Path],
    n_resamples: int = 10000,
    seed: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build 7 per-environment tables and 1 overview table from held-out test-seed CSVs.

    Each input CSV has per-episode rows written by ``analyze.test_eval`` with columns:
    ``column, domain, shift, method, run_id, task, episode_seed, return``.

    Aggregation rule:
      - Per ``(column, method, run_id, task)``, compute the 25% trimmed mean IQM
        across the test episode seeds (e.g. ``25..44``).
      - ``Frozen FB z_r`` provides the same-test-seed reference IQM per ``(column, task)``.
      - Online methods: per task, mean over runs of ``(run_task_iqm - zr_task_iqm)``
        with 95% percentile bootstrap CI over runs; ``avg`` column is the mean over
        runs of each run's cross-task mean delta, with 95% bootstrap CI over runs.
      - Non-online methods (``BLS``, ``Soft FB``): single-run delta ``(iqm - zr_iqm)``
        per task and cross-task mean delta.
      - Overview table: rows = methods, columns = the 7 environments, values = ``avg``.
    """
    frames = [pd.read_csv(p) for p in test_csv_paths]
    if not frames:
        return pd.DataFrame(), pd.DataFrame()
    raw = pd.concat(frames, ignore_index=True)
    if raw.empty:
        return pd.DataFrame(), pd.DataFrame()

    # Compute per-(column, method, run_id, task) test IQM and record test seed sets.
    grouped_iqm: Dict[Tuple[str, str, str, str], float] = {}
    grouped_seeds: Dict[Tuple[str, str, str, str], Tuple[int, ...]] = {}
    for (col, method, run_id, task), grp in raw.groupby(["column", "method", "run_id", "task"], sort=False):
        key = (str(col), str(method), str(run_id), str(task))
        grouped_iqm[key] = float(iqm(grp["return"].to_numpy(dtype=np.float64)))
        grouped_seeds[key] = tuple(sorted(int(s) for s in grp["episode_seed"].tolist()))

    online_set = set(MAIN_DELTA_ONLINE_METHODS)
    per_env_rows: List[Dict[str, object]] = []
    overview_rows: List[Dict[str, object]] = []

    for col_label, domain, shift in MAIN_DELTA_COLUMNS:
        tasks = ALL_DOMAIN_TASKS[domain]

        # Extract Frozen FB z_r reference for this environment.
        zr_by_task: Dict[str, float] = {}
        zr_seeds_by_task: Dict[str, Tuple[int, ...]] = {}
        for task in tasks:
            zr_keys = [
                k for k in grouped_iqm if k[0] == col_label and k[1] == "Frozen FB z_r" and k[3] == task
            ]
            if zr_keys:
                # Deterministic pick if single run; average if multiple run_ids exist.
                zr_by_task[task] = float(np.mean([grouped_iqm[k] for k in zr_keys]))
                zr_seeds_by_task[task] = grouped_seeds[zr_keys[0]]

        zr_avg = (
            float(np.mean([zr_by_task[t] for t in tasks]))
            if len(zr_by_task) == len(tasks)
            else float("nan")
        )

        # Preserve canonical method ordering, plus any extra methods present in CSV.
        present_methods = [
            m for m in dict.fromkeys(raw[raw["column"] == col_label]["method"].astype(str).tolist())
            if m not in TEST_EVAL_ALL_METHODS
        ]
        methods_order = [*TEST_EVAL_ALL_METHODS, *present_methods]

        for method in methods_order:
            is_online = method in online_set
            run_ids = sorted(
                {k[2] for k in grouped_iqm if k[0] == col_label and k[1] == method}
            )
            task_seed_mismatches: List[bool] = []

            # Per-task stats
            for task in tasks:
                task_runs = [
                    rid for rid in run_ids if (col_label, method, rid, task) in grouped_iqm
                ]
                zr_t = zr_by_task.get(task, float("nan"))
                if not task_runs:
                    task_seed_mismatches.append(False)
                    per_env_rows.append(
                        {
                            "column": col_label,
                            "domain": domain,
                            "shift": shift,
                            "method": method,
                            "metric": task,
                            "n_runs": 0,
                            "abs_mean": np.nan,
                            "zr_iqm": zr_t,
                            "delta_mean": np.nan,
                            "ci_low": np.nan,
                            "ci_high": np.nan,
                            "seed_mismatch": False,
                            "cell": "—",
                        }
                    )
                    continue

                task_seed_mismatch = False
                if task in zr_seeds_by_task:
                    for rid in task_runs:
                        if grouped_seeds[(col_label, method, rid, task)] != zr_seeds_by_task[task]:
                            task_seed_mismatch = True
                task_seed_mismatches.append(task_seed_mismatch)

                abs_vals = np.array(
                    [grouped_iqm[(col_label, method, rid, task)] for rid in task_runs],
                    dtype=np.float64,
                )
                abs_mean = float(abs_vals.mean())
                if method == "Frozen FB z_r":
                    delta_mean = float("nan")
                    ci_lo, ci_hi = float("nan"), float("nan")
                elif pd.notna(zr_t):
                    deltas = abs_vals - zr_t
                    delta_mean = float(deltas.mean())
                    if is_online:
                        ci_lo, ci_hi = bootstrap_mean_ci(deltas, n_resamples=n_resamples, seed=seed)
                    else:
                        ci_lo, ci_hi = float("nan"), float("nan")
                else:
                    delta_mean = float("nan")
                    ci_lo, ci_hi = float("nan"), float("nan")

                cell = _format_test_cell(
                    method=method,
                    mean_val=delta_mean,
                    ci_low=ci_lo,
                    ci_high=ci_hi,
                    abs_mean=abs_mean,
                    zr_val=zr_t,
                    n_runs=len(task_runs),
                    is_online=is_online,
                )
                per_env_rows.append(
                    {
                        "column": col_label,
                        "domain": domain,
                        "shift": shift,
                        "method": method,
                        "metric": task,
                        "n_runs": len(task_runs),
                        "abs_mean": abs_mean,
                        "zr_iqm": zr_t,
                        "delta_mean": delta_mean,
                        "ci_low": ci_lo,
                        "ci_high": ci_hi,
                        "seed_mismatch": task_seed_mismatch,
                        "cell": cell,
                    }
                )

            # Cross-task average ("平均") over runs that have all tasks in this environment.
            avg_seed_mismatch = any(task_seed_mismatches)
            complete_runs = [
                rid
                for rid in run_ids
                if all((col_label, method, rid, t) in grouped_iqm for t in tasks)
            ]
            if not complete_runs:
                avg_rec: Dict[str, object] = {
                    "column": col_label,
                    "domain": domain,
                    "shift": shift,
                    "method": method,
                    "metric": "平均",
                    "n_runs": 0,
                    "abs_mean": np.nan,
                    "zr_iqm": zr_avg,
                    "delta_mean": np.nan,
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "seed_mismatch": avg_seed_mismatch,
                    "cell": "—",
                }
            else:
                run_abs_avgs = np.array(
                    [
                        np.mean([grouped_iqm[(col_label, method, rid, t)] for t in tasks])
                        for rid in complete_runs
                    ],
                    dtype=np.float64,
                )
                abs_avg_mean = float(run_abs_avgs.mean())
                if method == "Frozen FB z_r":
                    avg_delta_mean = float("nan")
                    avg_ci_lo, avg_ci_hi = float("nan"), float("nan")
                elif len(zr_by_task) == len(tasks):
                    run_delta_avgs = np.array(
                        [
                            np.mean(
                                [grouped_iqm[(col_label, method, rid, t)] - zr_by_task[t] for t in tasks]
                            )
                            for rid in complete_runs
                        ],
                        dtype=np.float64,
                    )
                    avg_delta_mean = float(run_delta_avgs.mean())
                    if is_online:
                        avg_ci_lo, avg_ci_hi = bootstrap_mean_ci(
                            run_delta_avgs, n_resamples=n_resamples, seed=seed
                        )
                    else:
                        avg_ci_lo, avg_ci_hi = float("nan"), float("nan")
                else:
                    avg_delta_mean = float("nan")
                    avg_ci_lo, avg_ci_hi = float("nan"), float("nan")

                avg_cell = _format_test_cell(
                    method=method,
                    mean_val=avg_delta_mean,
                    ci_low=avg_ci_lo,
                    ci_high=avg_ci_hi,
                    abs_mean=abs_avg_mean,
                    zr_val=zr_avg,
                    n_runs=len(complete_runs),
                    is_online=is_online,
                )
                avg_rec = {
                    "column": col_label,
                    "domain": domain,
                    "shift": shift,
                    "method": method,
                    "metric": "平均",
                    "n_runs": len(complete_runs),
                    "abs_mean": abs_avg_mean,
                    "zr_iqm": zr_avg,
                    "delta_mean": avg_delta_mean,
                    "ci_low": avg_ci_lo,
                    "ci_high": avg_ci_hi,
                    "seed_mismatch": avg_seed_mismatch,
                    "cell": avg_cell,
                }
            per_env_rows.append(avg_rec)
            overview_rows.append(dict(avg_rec))

    return pd.DataFrame(per_env_rows), pd.DataFrame(overview_rows)


def to_markdown_test_eval_tables(
    per_env_df: pd.DataFrame,
    overview_df: pd.DataFrame,
) -> str:
    """Format the 7 per-environment tables + 1 overview table as Markdown."""
    sections: List[str] = [
        "# 主表：Test Seeds（25..44，M=1）重評結果",
        "",
    ]
    if not per_env_df.empty and "seed_mismatch" in per_env_df.columns:
        mismatched = per_env_df[per_env_df["seed_mismatch"].fillna(False).astype(bool)]
        if not mismatched.empty:
            task_mm = mismatched[mismatched["metric"] != "平均"]
            targets = task_mm if not task_mm.empty else mismatched
            details = ", ".join(
                f"{r['column']} / {r['method']} ({r['metric']})"
                for _, r in targets.iterrows()
            )
            sections.extend(
                [
                    f"> **警告**：偵測到 test seeds 與 `Frozen FB z_r` 不一致（`seed_mismatch=True`）：{details}。",
                    "",
                ]
            )
    sections.extend(
        [
            "## 總表（各環境任務差值平均）",
            "",
        ]
    )
    env_cols = [c for c, _, _ in MAIN_DELTA_COLUMNS]
    if not overview_df.empty:
        methods = list(dict.fromkeys(overview_df["method"].tolist()))
        sections.append(
            _pivot_table_markdown(overview_df, methods, env_cols, "column").rstrip("\n")
        )
        sections.append("")

    for col_label, domain, _ in MAIN_DELTA_COLUMNS:
        sub = per_env_df[per_env_df["column"] == col_label]
        if sub.empty:
            continue
        tasks = list(ALL_DOMAIN_TASKS[domain])
        metric_cols = [*tasks, "平均"]
        methods = list(dict.fromkeys(sub["method"].tolist()))
        sections.append(f"## {col_label}")
        sections.append("")
        sections.append(
            _pivot_table_markdown(sub, methods, metric_cols, "metric").rstrip("\n")
        )
        sections.append("")

    sections.extend(
        [
            "### 說明",
            "",
            "- **Frozen FB $z_r$**：同一組 test seeds（`25..44`，M=1）的絕對 test IQM。",
            "- **BLS / Soft FB**：相對同一組 test seeds `Frozen FB z_r` 的差值（`Δ`，括號內為 `abs vs z_r`）。",
            "- **線上適應方法**：每個 `(run, task)` 先由 validation seeds `5..24`（排除 step 0）選出最佳 $z$，再於 test seeds `25..44`（M=1）重評；每格為 10 個 run 的 test IQM 相對 `Frozen FB z_r` 差值平均，附跨 run bootstrap 95% CI（10,000 次重抽，`seed=0`）。",
        ]
    )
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
    parser.add_argument(
        "--t62_ref_csv",
        type=Path,
        default=Path("tasks/T6.5-more-env/data/t62_walker_ood_z_ref.csv"),
    )
    parser.add_argument(
        "--t62_seeds_csv",
        type=Path,
        default=Path("tasks/T6.5-more-env/data/t62_walker_ood_z_seeds.csv"),
    )
    parser.add_argument(
        "--t62_inputs_dir",
        type=Path,
        default=Path("tasks/T6.2-faster-update-algo/data/inputs"),
    )
    parser.add_argument(
        "--test_eval_csv",
        type=Path,
        nargs="+",
        default=None,
        help="Optional held-out test-seed CSV(s) from analyze.test_eval to generate test main tables",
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

    df_clean = summarize_clean_table(args.inputs_dir, args.fb_train_dir)
    if not df_clean.empty:
        df_clean.to_csv(args.out_dir / "summary_clean.csv", index=False)
        (args.out_dir / "summary_clean.md").write_text(to_markdown_clean_table(df_clean))
        print("=== Clean Environments ===")
        print(to_markdown_clean_table(df_clean))

    df_ood = summarize_ood_table(args.inputs_dir, args.t62_ref_csv)
    if not df_ood.empty:
        df_ood.to_csv(args.out_dir / "summary_ood.csv", index=False)
        (args.out_dir / "summary_ood.md").write_text(to_markdown_ood_table(df_ood))
        print("=== OOD Dynamics ===")
        print(to_markdown_ood_table(df_ood))

    df_v2_main, df_v2_inp = summarize_v2_tables(
        args.inputs_dir, args.t62_ref_csv, args.t62_seeds_csv
    )
    if not df_v2_main.empty:
        df_v2_main.to_csv(args.out_dir / "summary_v2_main.csv", index=False)
        (args.out_dir / "summary_v2_main.md").write_text(to_markdown_v2_main(df_v2_main))
        print("=== Main Tables (v2) ===")
        print(to_markdown_v2_main(df_v2_main))
    if df_v2_inp.empty is False:
        df_v2_inp.to_csv(args.out_dir / "summary_v2_in_progress.csv", index=False)
        (args.out_dir / "summary_v2_in_progress.md").write_text(
            to_markdown_v2_in_progress(df_v2_inp)
        )
        print("=== In Progress (v2, n < 10) ===")
        print(to_markdown_v2_in_progress(df_v2_inp))

    df_v3_main, df_v3_inp, df_v3_cands = summarize_v3_tables(
        args.inputs_dir, args.t62_ref_csv, args.t62_seeds_csv
    )
    if not df_v3_main.empty:
        df_v3_main.to_csv(args.out_dir / "summary_v3_main.csv", index=False)
        (args.out_dir / "summary_v3_main.md").write_text(to_markdown_v3_main(df_v3_main))
        print("=== Main Tables (v3) ===")
        print(to_markdown_v3_main(df_v3_main))
    if not df_v3_inp.empty:
        df_v3_inp.to_csv(args.out_dir / "summary_v3_in_progress.csv", index=False)
        (args.out_dir / "summary_v3_in_progress.md").write_text(
            to_markdown_v3_in_progress(df_v3_inp)
        )
        print("=== In Progress (v3, n < 10) ===")
        print(to_markdown_v3_in_progress(df_v3_inp))
    if not df_v3_cands.empty:
        df_v3_cands.to_csv(args.out_dir / "summary_v3_zr_candidates.csv", index=False)

    df_v4 = summarize_v4_table(args.inputs_dir, args.t62_ref_csv, args.t62_seeds_csv)
    if not df_v4.empty:
        df_v4.to_csv(args.out_dir / "summary_v4.csv", index=False)
        (args.out_dir / "summary_v4.md").write_text(to_markdown_v4_table(df_v4))
        print("=== Main Table (v4) ===")
        print(to_markdown_v4_table(df_v4))

    df_delta = summarize_main_table_delta(args.inputs_dir, t62_inputs_dir=args.t62_inputs_dir)
    if not df_delta.empty:
        df_delta.to_csv(args.out_dir / "main_table_delta.csv", index=False)
        (args.out_dir / "main_table_delta.md").write_text(to_markdown_main_table_delta(df_delta))
        print("=== Main Table (Delta vs Same-Run z_r) ===")
        print(to_markdown_main_table_delta(df_delta))

    if args.test_eval_csv:
        df_test_env, df_test_ov = summarize_test_eval_tables(args.test_eval_csv)
        if not df_test_env.empty:
            df_test_env.to_csv(args.out_dir / "test_main_per_env.csv", index=False)
            df_test_ov.to_csv(args.out_dir / "test_main_overview.csv", index=False)
            md_test = to_markdown_test_eval_tables(df_test_env, df_test_ov)
            (args.out_dir / "test_main_tables.md").write_text(md_test)
            print("=== Main Table (Test Seeds 25..44) ===")
            print(md_test)


if __name__ == "__main__":
    main()
