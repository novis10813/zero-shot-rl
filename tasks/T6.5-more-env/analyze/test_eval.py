"""Re-evaluate selected latent vectors z on held-out test seeds (M=1).

Loads a frozen FB or Soft FB backbone checkpoint and evaluates a manifest of
``(method, run_id, task, source_type, source_path)`` entries on held-out test
environment seeds (default ``25..44``, 20 envs, 1 episode each) using
``zero_shot_rl.finetune.anfis_updaters.evaluate_zs`` with batch size ``M=1``
(one latent per call) on a single device.

Supported ``source_type`` values:
  - ``"pt"``: ``<task>_best.pt`` or ``<task>_final.pt`` saved by ``anfis_z.py``
    (reads ``ckpt["meta"]["z"]``).
  - ``"bls_npz"``: ``bls_latents.npz`` saved by ``bls_z.py`` (reads
    ``f"{task}__{bls_key}"``, default ``bls_key="z_bls"``).
  - ``"zr"``: offline zero-shot ``z_r = weighted_z(rewards[task], B(obs))``
    computed from ``--dataset_path`` using the same ``collect_reference_set``
    protocol as ``anfis_z.py`` (works for both Frozen FB and Soft FB backbones).

Usage (repo root):
    PYTHONPATH=.:tasks/T6.5-more-env MUJOCO_GL=egl uv run python -m analyze.test_eval \\
        --domain walker \\
        --checkpoint artifacts/T4.1.3.1-residual-soft-q/zero-shot-rl-297/660000.pt \\
        --manifest manifest.json \\
        --dataset_path datasets/walker/rnd/dataset.npz \\
        --out_csv out/test_walker_clean.csv \\
        --device cuda
"""

from __future__ import annotations

from argparse import ArgumentParser
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from agents.base import load_agent
from agents.fb.agent import FB
from rewards import RewardFunctionConstructor
from zero_shot_rl.env.dynamics import SHIFTED_DOMAINS, load_dynamics
from zero_shot_rl.env.sensors import DOMAIN_TASKS
from zero_shot_rl.finetune.anfis_updaters import evaluate_zs
from zero_shot_rl.finetune.anfis_z import collect_reference_set, iqm
from zero_shot_rl.latent.anfis import weighted_z
from zero_shot_rl.provenance import no_clobber

SUPPORTED_DOMAINS = ("walker", "quadruped", "point_mass_maze")
VALID_SOURCE_TYPES = ("pt", "bls_npz", "zr")
OUTPUT_FIELDS = (
    "column",
    "domain",
    "shift",
    "method",
    "run_id",
    "task",
    "source_type",
    "source_path",
    "selected_step",
    "episode_seed",
    "return",
    "device",
    "checkpoint",
)


@dataclass(frozen=True)
class EvalSpec:
    """One ``(method, run_id, task)`` latent specification to evaluate on test seeds."""

    method: str
    run_id: str
    task: str
    source_type: str
    source_path: Optional[str] = None
    bls_key: str = "z_bls"
    selected_step: Optional[int] = None


def load_manifest(path: Path) -> List[EvalSpec]:
    """Load evaluation specs from a JSON list or CSV file."""
    suffix = path.suffix.lower()
    raw_items: List[Dict[str, Any]]
    if suffix == ".json":
        payload = json.loads(path.read_text())
        if not isinstance(payload, list):
            raise ValueError(f"JSON manifest must be a list of objects, got {type(payload).__name__}")
        raw_items = payload
    elif suffix == ".csv":
        with open(path, newline="") as f:
            raw_items = list(csv.DictReader(f))
    else:
        raise ValueError(f"Unsupported manifest extension {suffix!r}; expected .json or .csv")

    specs: List[EvalSpec] = []
    for idx, item in enumerate(raw_items):
        for req in ("method", "run_id", "task", "source_type"):
            if req not in item or item[req] in (None, ""):
                raise ValueError(f"Manifest entry #{idx} missing required field {req!r}")
        src_type = str(item["source_type"]).strip()
        if src_type not in VALID_SOURCE_TYPES:
            raise ValueError(
                f"Manifest entry #{idx} has invalid source_type {src_type!r}; "
                f"expected one of {VALID_SOURCE_TYPES}"
            )
        src_path_raw = item.get("source_path")
        src_path = str(src_path_raw).strip() if src_path_raw not in (None, "") else None
        if src_type in ("pt", "bls_npz") and not src_path:
            raise ValueError(f"Manifest entry #{idx} with source_type={src_type!r} requires source_path")
        bls_key = str(item.get("bls_key") or "z_bls").strip()
        sel_raw = item.get("selected_step")
        selected_step = int(sel_raw) if sel_raw not in (None, "") else None
        specs.append(
            EvalSpec(
                method=str(item["method"]).strip(),
                run_id=str(item["run_id"]).strip(),
                task=str(item["task"]).strip(),
                source_type=src_type,
                source_path=src_path,
                bls_key=bls_key,
                selected_step=selected_step,
            )
        )
    return specs


def load_z_from_pt(pt_path: Path, device: torch.device) -> torch.Tensor:
    """Load 1D latent vector ``z`` from an ``anfis_z.py`` ``<task>_{best,final}.pt`` file."""
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    meta = ckpt.get("meta", ckpt) if isinstance(ckpt, dict) else {}
    if "z" not in meta or meta["z"] is None:
        raise KeyError(f"Checkpoint {pt_path} does not contain meta['z']")
    z = torch.as_tensor(meta["z"], dtype=torch.float32, device=device)
    if z.ndim != 1:
        raise ValueError(f"Expected 1D z in {pt_path}, got shape {tuple(z.shape)}")
    return z


def load_z_from_bls_npz(
    npz_path: Path, task: str, device: torch.device, bls_key: str = "z_bls"
) -> torch.Tensor:
    """Load 1D latent vector ``z`` from a ``bls_latents.npz`` file."""
    key = f"{task}__{bls_key}"
    with np.load(npz_path, allow_pickle=False) as data:
        if key not in data:
            raise KeyError(f"Key {key!r} not found in {npz_path}; available keys: {list(data.keys())}")
        arr = np.asarray(data[key], dtype=np.float32)
    z = torch.as_tensor(arr, dtype=torch.float32, device=device)
    if z.ndim != 1:
        raise ValueError(f"Expected 1D z for {key!r} in {npz_path}, got shape {tuple(z.shape)}")
    return z


def compute_zr_map(
    agent: FB,
    domain: str,
    tasks: Sequence[str],
    dataset_path: Path,
    device: torch.device,
    dataset_transitions: int = 100000,
    z_inference_steps: int = 10000,
    ref_seed: int = 42,
    discount: float = 0.98,
) -> tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Compute offline ``z_r`` per task using the ``anfis_z.py`` reference-set protocol."""
    observations, _, rewards, reward_fns = collect_reference_set(
        dataset_path=dataset_path,
        domain=domain,
        sensor_names=None,
        tasks=list(tasks),
        dataset_transitions=int(dataset_transitions),
        z_inference_steps=int(z_inference_steps),
        seed=int(ref_seed),
        discount=float(discount),
        device=device,
    )
    with torch.no_grad():
        backward_repr = agent.FB.backward_representation(observations).detach()
    zr_map: Dict[str, torch.Tensor] = {}
    for task in tasks:
        zr_map[task] = weighted_z(rewards[task], backward_repr).detach().to(device=device, dtype=torch.float32)
    return zr_map, reward_fns


def run_test_eval(
    checkpoint: Path,
    domain: str,
    specs: Sequence[EvalSpec],
    test_seeds: Sequence[int],
    device: torch.device,
    dynamics_path: Optional[Path] = None,
    shift_label: Optional[str] = None,
    dataset_path: Optional[Path] = None,
    dataset_transitions: int = 100000,
    z_inference_steps: int = 10000,
    ref_seed: int = 42,
    discount: float = 0.98,
) -> List[Dict[str, Any]]:
    """Evaluate every spec in ``specs`` on ``test_seeds`` with strict ``M=1`` batching."""
    if domain not in SUPPORTED_DOMAINS:
        raise ValueError(f"Unsupported domain {domain!r}; expected one of {SUPPORTED_DOMAINS}")
    if dynamics_path is not None and domain not in SHIFTED_DOMAINS:
        raise ValueError(f"--dynamics is only supported for {SHIFTED_DOMAINS}, got {domain!r}")
    if not specs:
        return []

    valid_tasks = set(DOMAIN_TASKS[domain])
    for sp in specs:
        if sp.task not in valid_tasks:
            raise ValueError(f"Unknown task {sp.task!r} for domain {domain!r}; expected one of {sorted(valid_tasks)}")

    shift = shift_label if shift_label is not None else (dynamics_path.stem if dynamics_path is not None else "clean")
    column = f"{domain} / {shift}"
    dynamics = load_dynamics(str(dynamics_path)) if dynamics_path is not None else None

    agent = load_agent(checkpoint, device)
    if not isinstance(agent, FB):
        raise ValueError(f"Expected FB or SoftFB checkpoint, got {type(agent).__name__}")
    agent.eval()

    unique_tasks = list(dict.fromkeys(sp.task for sp in specs))
    needs_zr = any(sp.source_type == "zr" for sp in specs)
    zr_map: Dict[str, torch.Tensor] = {}
    if needs_zr:
        if dataset_path is None:
            raise ValueError("--dataset_path is required when any manifest entry uses source_type='zr'")
        zr_tasks = list(dict.fromkeys(sp.task for sp in specs if sp.source_type == "zr"))
        # Pass all unique tasks so reward_fns covers every task cleanly.
        zr_map, reward_fns = compute_zr_map(
            agent=agent,
            domain=domain,
            tasks=unique_tasks,
            dataset_path=dataset_path,
            device=device,
            dataset_transitions=dataset_transitions,
            z_inference_steps=z_inference_steps,
            ref_seed=ref_seed,
            discount=discount,
        )
        # Keep only requested zr_tasks in zr_map for clarity.
        zr_map = {t: zr_map[t] for t in zr_tasks}
    else:
        rc = RewardFunctionConstructor(
            domain_name=domain,
            task_names=unique_tasks,
            seed=int(ref_seed),
            device=device,
        )
        reward_fns = rc.reward_functions

    rows: List[Dict[str, Any]] = []
    seeds_list = [int(s) for s in test_seeds]
    for sp in specs:
        if sp.source_type == "pt":
            assert sp.source_path is not None
            z = load_z_from_pt(Path(sp.source_path), device=device)
        elif sp.source_type == "bls_npz":
            assert sp.source_path is not None
            z = load_z_from_bls_npz(Path(sp.source_path), sp.task, device=device, bls_key=sp.bls_key)
        elif sp.source_type == "zr":
            z = zr_map[sp.task]
        else:
            raise ValueError(f"Unsupported source_type: {sp.source_type!r}")

        # Strict M=1 evaluation: pass a single latent [1, d_z].
        rets = evaluate_zs(
            agent,
            z.unsqueeze(0),
            seeds_list,
            reward_fns[sp.task],
            domain=domain,
            dynamics=dynamics,
        )[0]
        score = iqm(rets)
        print(
            f"[{column}] {sp.method} | {sp.run_id} | {sp.task} ({sp.source_type}) "
            f"test IQM={score:6.1f}  mean={float(np.mean(rets)):6.1f}",
            flush=True,
        )
        for s_id, ret_val in zip(seeds_list, rets):
            rows.append(
                {
                    "column": column,
                    "domain": domain,
                    "shift": shift,
                    "method": sp.method,
                    "run_id": sp.run_id,
                    "task": sp.task,
                    "source_type": sp.source_type,
                    "source_path": sp.source_path or "",
                    "selected_step": "" if sp.selected_step is None else int(sp.selected_step),
                    "episode_seed": int(s_id),
                    "return": float(ret_val),
                    "device": str(device),
                    "checkpoint": str(checkpoint),
                }
            )
    return rows


def write_test_eval_csv(out_csv: Path, rows: Sequence[Dict[str, Any]]) -> None:
    """Write per-episode test evaluation rows via ``no_clobber``."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with no_clobber(out_csv) as tmp:
        with open(tmp, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(OUTPUT_FIELDS))
            writer.writeheader()
            writer.writerows(rows)


def build_parser() -> ArgumentParser:
    """Build CLI parser for held-out test-seed evaluation."""
    parser = ArgumentParser(description="Re-evaluate selected z latents on held-out test seeds (M=1)")
    parser.add_argument("--domain", type=str, required=True, choices=SUPPORTED_DOMAINS)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to FB or Soft FB backbone .pt")
    parser.add_argument("--manifest", type=Path, required=True, help="JSON or CSV manifest of (method, run_id, task, source_type, source_path)")
    parser.add_argument("--out_csv", type=Path, required=True, help="Output CSV path (refuses to overwrite)")
    parser.add_argument("--dynamics", type=Path, default=None, help="Optional shifted dynamics YAML")
    parser.add_argument("--shift", type=str, default=None, help="Optional shift label (default: 'clean' or dynamics YAML stem)")
    parser.add_argument("--dataset_path", type=Path, default=None, help="ExORL dataset.npz (required if any entry uses source_type='zr')")
    parser.add_argument("--dataset_transitions", type=int, default=100000)
    parser.add_argument("--z_inference_steps", type=int, default=10000)
    parser.add_argument("--ref_seed", type=int, default=42)
    parser.add_argument("--discount", type=float, default=0.98)
    parser.add_argument("--test_seed_start", type=int, default=25)
    parser.add_argument("--test_episodes", type=int, default=20)
    parser.add_argument("--test_seeds", type=int, nargs="+", default=None, help="Explicit test seeds (overrides start/episodes)")
    parser.add_argument("--device", type=str, default=None, help="torch device (default: cuda if available else cpu)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    if args.out_csv.exists():
        raise FileExistsError(f"Refusing to overwrite: {args.out_csv}")
    specs = load_manifest(args.manifest)
    test_seeds = (
        list(args.test_seeds)
        if args.test_seeds is not None
        else [int(args.test_seed_start) + i for i in range(int(args.test_episodes))]
    )
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    rows = run_test_eval(
        checkpoint=args.checkpoint,
        domain=args.domain,
        specs=specs,
        test_seeds=test_seeds,
        device=device,
        dynamics_path=args.dynamics,
        shift_label=args.shift,
        dataset_path=args.dataset_path,
        dataset_transitions=args.dataset_transitions,
        z_inference_steps=args.z_inference_steps,
        ref_seed=args.ref_seed,
        discount=args.discount,
    )
    write_test_eval_csv(args.out_csv, rows)
    print(f"Wrote {len(rows)} episode rows to {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
