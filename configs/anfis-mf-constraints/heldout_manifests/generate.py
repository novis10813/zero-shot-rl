"""Held-out eval manifests for every ``anfis-mf-constraints`` arm (``best`` and ``final`` latents).

``python generate.py`` writes the three domain manifests next to this file.
``python generate.py eval --manifest-overrides ... --out-dir ...`` runs
``latent_z_stability --mode eval`` on them, on held-out seeds that must not touch the selection
seeds 5..24 (default ``--eval-seeds-start 45 --num-eval-seeds 20``; the published report used 25).
``eval`` registers this file's labels in ``METHOD_ORDER`` so outputs list the arms in ``ARMS`` order.
Without ``--methods``, it also scores the built-in baselines such as ``Frozen FB (z_r)``.
"""

from __future__ import annotations

import csv
import json
import sys
from argparse import ArgumentParser
from pathlib import Path

import torch

from zero_shot_rl.analysis import latent_z_stability

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[2]
STAGE2 = "artifacts/anfis-mf-constraints/stage2-walker-pilot"
STAGE3 = "artifacts/anfis-mf-constraints/stage3-multidomain"
CHECKPOINTS = ("best", "final")
TEN_SEEDS = tuple(f"ft{n}" for n in range(1000, 1100, 10))
THREE_SEEDS = TEN_SEEDS[:3]
SELECTION_SEEDS = tuple(range(5, 25))  # the training-loop episodes that picked *_best.pt

# domain -> (stage directory, arm directory, method label, seeds)
ARMS = {
    "walker": (
        (STAGE2, "unconstrained_gaussian", "unconstrained_3232", TEN_SEEDS),
        (STAGE2, "constrained_bounded", "bounded_3232", TEN_SEEDS),
        (STAGE3, "walker_4d_t2", "walker_4d_t2", TEN_SEEDS),
        (STAGE3, "walker_4d_t3", "walker_4d_t3", TEN_SEEDS),
        (STAGE3, "walker_4d_t3_zero", "walker_4d_t3_zero", TEN_SEEDS),
        (STAGE3, "walker_5d_t3", "walker_5d_t3", TEN_SEEDS),
        (STAGE2, "frozen_mf", "frozen_mf_3232", THREE_SEEDS),
        (STAGE2, "constrained_cumulative", "cumulative_3232", THREE_SEEDS),
        (STAGE2, "constrained_bounded_sigbound", "bounded_sigbound_3232", THREE_SEEDS),
        (STAGE2, "constrained_cumulative_sigbound", "cumulative_sigbound_3232", THREE_SEEDS),
        (STAGE2, "constrained_cumulative_noscale", "cumulative_noscale_3232", THREE_SEEDS),
    ),
    "quadruped": tuple(
        (STAGE3, arm, arm, TEN_SEEDS) for arm in ("quadruped_3d_t2", "quadruped_3d_t3", "quadruped_4d_t3")
    ),
    "point_mass_maze": tuple((STAGE3, arm, arm, TEN_SEEDS) for arm in ("maze_2d_t2", "maze_2d_t3", "maze_4d_t3")),
}


def method_label(label: str, checkpoint: str) -> str:
    return f"{label} ({checkpoint})"


def heldout_seeds(start: int, num: int) -> tuple[int, ...]:
    seeds = tuple(range(start, start + num))
    if not seeds or set(seeds) & set(SELECTION_SEEDS):
        raise ValueError(f"held-out seeds {seeds} must be non-empty and disjoint from selection seeds 5..24")
    return seeds


def add_seed_args(parser: ArgumentParser) -> None:
    parser.add_argument("--eval-seeds-start", type=int, default=45)
    parser.add_argument("--num-eval-seeds", type=int, default=20)


def selected_step(run_dir: Path, task: str, checkpoint: str) -> int:
    """Env step of the saved latent, read from the run's ``table6.csv`` (one IQM per eval step)."""
    with (run_dir / "table6.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if checkpoint == "final":
        return int(rows[-1]["step"])
    path = run_dir / "models" / f"{task}_best.pt"
    best_iqm = torch.load(path, map_location="cpu", weights_only=True)["meta"]["best_iqm"]
    # anfis_z keeps the first step > 0 that reaches the highest IQM; table6 rounds to 6 decimals.
    later = [row for row in rows if int(row["step"]) > 0]
    top = max(later, key=lambda row: float(row[task]))
    if abs(float(top[task]) - best_iqm) > 1e-6:
        raise ValueError(f"{path}: best_iqm={best_iqm} does not match table6 maximum {top[task]}")
    return int(top["step"])


def build_manifest(domain: str) -> list[dict[str, object]]:
    entries = []
    for stage, arm, label, seeds in ARMS[domain]:
        for checkpoint in CHECKPOINTS:
            for task in latent_z_stability.DOMAIN_CONFIGS[domain]["tasks"]:
                for seed in seeds:
                    source = Path(stage, arm, seed, "models", f"{task}_{checkpoint}.pt")
                    if not (REPO_ROOT / source).is_file():
                        raise FileNotFoundError(REPO_ROOT / source)
                    entries.append(
                        {
                            "method": method_label(label, checkpoint),
                            "run_id": seed,
                            "task": task,
                            "source_type": "pt",
                            "source_path": source.as_posix(),
                            "selected_step": selected_step(REPO_ROOT / stage / arm / seed, task, checkpoint),
                        }
                    )
    return entries


def write_manifests() -> None:
    for domain in ARMS:
        entries = build_manifest(domain)
        text = json.dumps(entries, indent=2) + "\n"
        path = OUT_DIR / f"{domain}.json"
        if path.exists() and path.read_text(encoding="utf-8") != text:
            raise FileExistsError(f"{path} differs from the regenerated manifest; refusing to overwrite")
        path.write_text(text, encoding="utf-8")
        print(f"{path.relative_to(REPO_ROOT)}: {len(entries)} entries")


def run_eval(argv: list[str]) -> None:
    parser = ArgumentParser(add_help=False, allow_abbrev=False)
    add_seed_args(parser)
    args, rest = parser.parse_known_args(argv)
    heldout_seeds(args.eval_seeds_start, args.num_eval_seeds)
    labels = tuple(
        method_label(label, checkpoint)
        for arms in ARMS.values()
        for _, _, label, _ in arms
        for checkpoint in CHECKPOINTS
    )
    latent_z_stability.METHOD_ORDER = (*latent_z_stability.METHOD_ORDER, *labels)
    seeds = ["--eval-seeds-start", str(args.eval_seeds_start), "--num-eval-seeds", str(args.num_eval_seeds)]
    latent_z_stability.main(["--mode", "eval", *seeds, *rest])


if __name__ == "__main__":
    if sys.argv[1:2] == ["eval"]:
        run_eval(sys.argv[2:])
    elif sys.argv[1:]:
        raise SystemExit("usage: generate.py [eval <latent_z_stability eval args>]")
    else:
        write_manifests()
