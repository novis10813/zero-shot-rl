"""Offline BLS task inference and zero-shot evaluation for frozen FB checkpoints.

Loads a frozen FB checkpoint and an ExORL dataset, collects the same reference
transitions as ``zero_shot_rl.finetune.anfis_z`` (default: 100,000 dataset
transitions, 10,000 inference samples, seed 42, discount 0.98), computes the
anchor latent (``z_r`` via ``weighted_z``, or ``z_goal`` for ``point_mass_maze``)
and the BLS-refined latent ``z_BLS`` per task, and evaluates both with
``evaluate_zs`` on the same evaluation seeds (default: 20 envs, seeds 5..24).

Outputs written via ``no_clobber`` to ``<out_dir>``:
    - ``eval_episodes.csv``: rows ``(task, method, episode_seed, return)``
    - ``task_summary.csv``: per-task ``(task, anchor, lam, cos, num_g, num_n, degenerate_rewards, target_unreachable, not_converged)``
    - ``bls_latents.npz``: ``z_anchor``, ``z_bls``, ``lam``, ``cos``, and flags per task

Usage (repo root):
    PYTHONPATH=. MUJOCO_GL=egl uv run python -m zero_shot_rl.eval.bls_z \\
        --domain quadruped \\
        --checkpoint artifacts/T6.5-more-env/quadruped_s3_220000.pt \\
        --dataset_path datasets/quadruped/rnd/dataset.npz \\
        --out_dir out/bls_quadruped \\
        --device cpu
"""

from argparse import ArgumentParser
import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from agents.base import load_agent
from agents.fb.agent import FB
from custom_dmc_tasks.point_mass_maze import GOALS as POINT_MASS_MAZE_GOALS
from zero_shot_rl.env.sensors import DOMAIN_TASKS
from zero_shot_rl.finetune.anfis_updaters import evaluate_zs
from zero_shot_rl.finetune.anfis_z import collect_reference_set, iqm
from zero_shot_rl.latent.anfis import weighted_z
from zero_shot_rl.latent.bls import G_MODES, bls_infer_z
from zero_shot_rl.provenance import no_clobber

SUPPORTED_BLS_DOMAINS = ("walker", "quadruped", "point_mass_maze")
ANCHOR_CHOICES = ("z_r", "z_goal")


def build_parser() -> ArgumentParser:
    """Build CLI argument parser for BLS evaluation."""
    parser = ArgumentParser(description="Evaluate BLS offline task inference on frozen FB")
    parser.add_argument("--domain", type=str, required=True, choices=SUPPORTED_BLS_DOMAINS)
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to frozen FB .pt checkpoint")
    parser.add_argument("--dataset_path", type=str, required=True, help="Path to ExORL dataset.npz")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for CSV and npz")
    parser.add_argument(
        "--tasks",
        type=str,
        nargs="+",
        default=None,
        help="Task names to evaluate (default: all tasks for --domain)",
    )
    parser.add_argument(
        "--anchor",
        type=str,
        default="z_r",
        choices=ANCHOR_CHOICES,
        help="Anchor latent method (z_goal is only supported for point_mass_maze)",
    )
    parser.add_argument("--top_frac", type=float, default=0.05, help="Top reward fraction for G (g_mode=top_frac)")
    parser.add_argument("--g_mode", type=str, default="top_frac", choices=G_MODES, help="Rule for high-reward set G")
    parser.add_argument(
        "--lam",
        type=float,
        default=None,
        help="Fixed trust-region weight lambda (if omitted, calibrated to --target_cos)",
    )
    parser.add_argument(
        "--target_cos",
        type=float,
        default=0.95,
        help="Target cos(z_BLS, z_anchor) for log-lambda bisection when --lam is omitted",
    )
    parser.add_argument("--lr", type=float, default=0.03, help="Adam learning rate for BLS")
    parser.add_argument("--steps", type=int, default=500, help="Number of Adam steps for BLS")
    parser.add_argument("--lam_min", type=float, default=1e-4, help="Lower bound for lambda bisection")
    parser.add_argument("--lam_max", type=float, default=1e6, help="Upper bound for lambda bisection")
    parser.add_argument("--bisect_iters", type=int, default=20, help="Max bisection iterations for lambda")
    parser.add_argument("--cos_tol", type=float, default=1e-3, help="Cosine tolerance for lambda bisection")
    parser.add_argument("--dataset_transitions", type=int, default=100000)
    parser.add_argument("--z_inference_steps", type=int, default=10000)
    parser.add_argument("--ref_seed", type=int, default=42)
    parser.add_argument("--discount", type=float, default=0.98)
    parser.add_argument("--eval_episodes", type=int, default=20)
    parser.add_argument("--eval_seed_start", type=int, default=5)
    parser.add_argument("--device", type=str, default=None, help="torch device (default: cuda if available else cpu)")
    return parser


def compute_goal_z(agent: FB, task: str, device: torch.device, eps: float = 1e-8) -> torch.Tensor:
    """Compute ``sqrt(d) * normalize(B(g))`` for a ``point_mass_maze`` goal state."""
    if task not in POINT_MASS_MAZE_GOALS:
        raise ValueError(f"Unknown point_mass_maze task {task!r}; expected one of {tuple(POINT_MASS_MAZE_GOALS)}")
    goal_obs = torch.as_tensor(POINT_MASS_MAZE_GOALS[task], dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        b = agent.FB.backward_representation(goal_obs)
        z = (math.sqrt(b.shape[1]) * F.normalize(b, dim=1, eps=eps)).squeeze(0)
    return z.detach()


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entry point for offline BLS task inference and evaluation."""
    args = build_parser().parse_args(argv)
    if args.anchor == "z_goal" and args.domain != "point_mass_maze":
        raise ValueError(f"--anchor z_goal is only supported for 'point_mass_maze', got {args.domain!r}")

    tasks = list(args.tasks) if args.tasks is not None else list(DOMAIN_TASKS[args.domain])
    eval_seeds = [int(args.eval_seed_start) + i for i in range(int(args.eval_episodes))]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "eval_episodes.csv"
    summary_path = out_dir / "task_summary.csv"
    npz_path = out_dir / "bls_latents.npz"
    for p in (csv_path, summary_path, npz_path):
        if p.exists():
            raise FileExistsError(f"Refusing to overwrite: {p}")

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    agent = load_agent(Path(args.checkpoint), device)
    if not isinstance(agent, FB):
        raise ValueError(f"Expected FB checkpoint, got {type(agent).__name__}")
    agent.eval()

    observations, _, rewards, reward_fns = collect_reference_set(
        dataset_path=Path(args.dataset_path),
        domain=args.domain,
        sensor_names=None,
        tasks=tasks,
        dataset_transitions=int(args.dataset_transitions),
        z_inference_steps=int(args.z_inference_steps),
        seed=int(args.ref_seed),
        discount=float(args.discount),
        device=device,
    )
    with torch.no_grad():
        backward_repr = agent.FB.backward_representation(observations).detach()

    eval_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    npz_payload: Dict[str, Any] = {
        "tasks": np.asarray(tasks),
        "anchor_method": np.asarray(args.anchor),
        "eval_seeds": np.asarray(eval_seeds, dtype=np.int64),
    }

    for task in tasks:
        if args.anchor == "z_r":
            z_anchor = weighted_z(rewards[task], backward_repr).detach()
        else:
            z_anchor = compute_goal_z(agent, task, device=device)

        bls_res = bls_infer_z(
            features=backward_repr,
            rewards=rewards[task],
            z_anchor=z_anchor,
            top_frac=float(args.top_frac),
            g_mode=args.g_mode,
            lam=args.lam,
            target_cos=args.target_cos,
            lr=float(args.lr),
            steps=int(args.steps),
            lam_min=float(args.lam_min),
            lam_max=float(args.lam_max),
            bisect_iters=int(args.bisect_iters),
            cos_tol=float(args.cos_tol),
        )

        zs = torch.stack([z_anchor, bls_res.z], dim=0)
        rets = evaluate_zs(agent, zs, eval_seeds, reward_fns[task], domain=args.domain)
        anchor_rets, bls_rets = rets[0], rets[1]

        for s_id, r_anchor, r_bls in zip(eval_seeds, anchor_rets, bls_rets):
            eval_rows.append({"task": task, "method": args.anchor, "episode_seed": s_id, "return": float(r_anchor)})
            eval_rows.append({"task": task, "method": "bls", "episode_seed": s_id, "return": float(r_bls)})

        summary_rows.append(
            {
                "task": task,
                "anchor": args.anchor,
                "lam": float(bls_res.lam),
                "cos": float(bls_res.cos),
                "num_g": int(bls_res.num_g),
                "num_n": int(bls_res.num_n),
                "degenerate_rewards": bool(bls_res.degenerate_rewards),
                "target_unreachable": bool(bls_res.target_unreachable),
                "not_converged": bool(bls_res.not_converged),
            }
        )

        npz_payload[f"{task}__z_anchor"] = z_anchor.detach().cpu().numpy()
        npz_payload[f"{task}__z_bls"] = bls_res.z.detach().cpu().numpy()
        npz_payload[f"{task}__lam"] = np.asarray(bls_res.lam, dtype=np.float64)
        npz_payload[f"{task}__cos"] = np.asarray(bls_res.cos, dtype=np.float64)
        npz_payload[f"{task}__degenerate_rewards"] = np.asarray(bls_res.degenerate_rewards, dtype=bool)
        npz_payload[f"{task}__target_unreachable"] = np.asarray(bls_res.target_unreachable, dtype=bool)
        npz_payload[f"{task}__not_converged"] = np.asarray(bls_res.not_converged, dtype=bool)
        npz_payload[f"{task}__num_g"] = np.asarray(bls_res.num_g, dtype=np.int64)
        npz_payload[f"{task}__num_n"] = np.asarray(bls_res.num_n, dtype=np.int64)

        print(
            f"[{task}] {args.anchor} IQM={iqm(anchor_rets):6.1f} (mean={anchor_rets.mean():.1f}) | "
            f"BLS IQM={iqm(bls_rets):6.1f} (mean={bls_rets.mean():.1f}) | "
            f"lam={bls_res.lam:.4g} cos={bls_res.cos:.4f} "
            f"G={bls_res.num_g} N={bls_res.num_n}"
            + (" [degenerate_rewards]" if bls_res.degenerate_rewards else "")
            + (" [target_unreachable]" if bls_res.target_unreachable else "")
            + (" [not_converged]" if bls_res.not_converged else ""),
            flush=True,
        )

    with no_clobber(csv_path) as tmp_csv:
        with open(tmp_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["task", "method", "episode_seed", "return"])
            writer.writeheader()
            writer.writerows(eval_rows)

    with no_clobber(summary_path) as tmp_summary:
        with open(tmp_summary, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "task",
                    "anchor",
                    "lam",
                    "cos",
                    "num_g",
                    "num_n",
                    "degenerate_rewards",
                    "target_unreachable",
                    "not_converged",
                ],
            )
            writer.writeheader()
            writer.writerows(summary_rows)

    with no_clobber(npz_path) as tmp_npz:
        np.savez(tmp_npz, **npz_payload)

    print(f"Wrote {csv_path}, {summary_path}, and {npz_path}", flush=True)


if __name__ == "__main__":
    main()
