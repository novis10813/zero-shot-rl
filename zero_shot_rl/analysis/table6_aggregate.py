"""
Aggregates per-seed eval CSVs the way appendix A.5 and Table 6 of Jeen et al. (2024) describe.

1. Each input is one seed: a training run directory (its metrics.jsonl, written by
   zero_shot_rl.train) or a CSV with a step column and one column per task. Each row is one
   checkpoint; each task value is already the IQM of that checkpoint's rollouts.
2. At each checkpoint, a task's score is the mean of that value over seeds.
3. The all-task IQM of a checkpoint is the IQM (25% trimmed mean) of the task scores.
4. The reported checkpoint is the one with the highest all-task IQM among steps > 0 (step 0 is
   the untrained model, used only when there is no other). Its per-task scores are reported, with
   a 95% bootstrap interval over seeds (selected checkpoint held fixed).

Run from the repo root:
    uv run python -m zero_shot_rl.analysis.table6_aggregate <run dir or csv of seed 0> <seed 1> ...
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from zero_shot_rl.inference.metrics import iqm
from zero_shot_rl.runs import RunDir

TASKS = ["stand", "walk", "run", "flip"]


def aggregate(scores: np.ndarray) -> np.ndarray:
    """scores: [seeds, steps, tasks] -> all-task IQM per step, shape [steps]."""
    task_scores = scores.mean(axis=0)  # [steps, tasks]
    return np.array([iqm(row) for row in task_scores])


def select_checkpoint(steps, curve: np.ndarray) -> int:
    """Index of the highest all-task IQM among steps > 0; step 0 only when it is the only one."""
    trained = np.flatnonzero(np.asarray(steps) > 0)
    candidates = trained if trained.size else np.arange(len(curve))
    return int(candidates[np.argmax(curve[candidates])])


def load_scores(path) -> pd.DataFrame:
    """Per-checkpoint task scores of one seed, indexed by step, from a run directory or a CSV."""
    path = Path(path)
    if path.is_dir():
        rows = [r for r in RunDir.open(path).metrics() if f"eval/{TASKS[0]}/episode_reward_iqm" in r]
        frame = pd.DataFrame([{"step": r["step"], **{t: r[f"eval/{t}/episode_reward_iqm"] for t in TASKS}} for r in rows])
    else:
        frame = pd.read_csv(path)
    return frame.set_index("step")


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("runs", nargs="+", help="one run directory or CSV per seed")
    parser.add_argument("--reps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    runs = [load_scores(path) for path in args.runs]
    steps = runs[0].index
    assert all(run.index.equals(steps) for run in runs), "runs must share eval steps"
    scores = np.stack([run[TASKS].to_numpy() for run in runs])  # [seeds, steps, tasks]

    all_task_iqm = aggregate(scores)
    best = select_checkpoint(steps, all_task_iqm)
    task_scores = scores.mean(axis=0)

    rng = np.random.default_rng(args.seed)
    n = len(runs)
    boot = np.stack(
        [scores[rng.integers(0, n, n), best].mean(axis=0) for _ in range(args.reps)]
    )  # [reps, tasks]
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)

    print(f"seeds: {n}, checkpoints: {len(steps)}")
    print(f"selected step {int(steps[best])}, all-task IQM {all_task_iqm[best]:.1f}")
    for i, task in enumerate(TASKS):
        print(f"  {task:6s} {task_scores[best, i]:6.1f}  ({low[i]:.0f}-{high[i]:.0f})")
    print(f"  mean of the {len(TASKS)} task scores {task_scores[best].mean():.1f}")
    print(
        f"final step {int(steps[-1])}: all-task IQM {all_task_iqm[-1]:.1f}, "
        f"mean {task_scores[-1].mean():.1f}"
    )


if __name__ == "__main__":
    main()
