"""Task 1.1 rollout states: one 10-episode file per (task, ft_seed) under that checkpoint's z_ft (inference only).

    MUJOCO_GL=egl uv run python -m zero_shot_rl.analysis.anfis_p1.run_rollouts --domain walker --device cuda:0

Existing files are skipped, so a rerun converges to the same set.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from zero_shot_rl.analysis.anfis_p1 import config as C
from zero_shot_rl.analysis.anfis_p1.common import git_state, load_fb, load_rule_model
from zero_shot_rl.analysis.anfis_p1.if_then import load_rollout, rollout_path
from zero_shot_rl.analysis.anfis_semantic_viz.rollout import latent_manifest, rollout_latent
from zero_shot_rl.envs.rewards import RewardFunctionConstructor
from zero_shot_rl.inference.episodes import save_episode
from zero_shot_rl.provenance import sha256


def collect(
    agent, domain: C.Domain, task: str, ft_seed: int, reward_fn, path: Path,
    env_seeds: Sequence[int] = C.ENV_SEEDS, steps: int = C.ROLLOUT_STEPS, device: torch.device = torch.device("cpu"),
    ckpt: Path | None = None,
) -> None:
    ckpt = C.anfis_ckpt(domain.name, task, ft_seed) if ckpt is None else ckpt
    model, meta = load_rule_model(domain, task, ft_seed, ckpt)
    z = meta["z"].float()
    # point_mass_maze draws its start position from numpy's global generator, not from the env seed.
    np.random.seed(int(env_seeds[0]))
    arrays = rollout_latent(agent, z.to(device), model, domain.gym_domain, domain.sensor_names, reward_fn, env_seeds, steps=steps)
    save_episode(path, arrays, {
        **latent_manifest(z, "meta.z"), **git_state(),
        "domain": domain.name, "task": task, "ft_seed": ft_seed,
        "anfis_ckpt": str(ckpt), "anfis_sha256": sha256(Path(ckpt)), "fb_sha256": domain.fb_sha256,
        "env_seeds": [int(s) for s in env_seeds], "steps": steps,
    })


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--domain", choices=sorted(C.DOMAINS), required=True)
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--seeds", type=int, nargs="*", default=list(C.FT_SEEDS))
    ap.add_argument("--out", type=Path, default=C.ROLLOUT_DIR)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--anfis-root", type=Path, help="condition dir of checkpoints (default: T6.5); use a fresh --out")
    args = ap.parse_args()
    domain, device = C.DOMAINS[args.domain], torch.device(args.device)
    tasks = args.tasks or list(domain.tasks)
    agent = load_fb(domain, device)
    rewards = RewardFunctionConstructor(domain.gym_domain, tasks, seed=42, device=torch.device("cpu")).reward_functions
    for task in tasks:
        for seed in args.seeds:
            path = rollout_path(args.out, domain.name, task, seed)
            ckpt = C.anfis_ckpt(domain.name, task, seed, anfis_root=args.anfis_root)
            if path.exists():
                load_rollout(path, ckpt)
                print(f"skip {path}", flush=True)
                continue
            t0 = time.time()
            collect(agent, domain, task, seed, rewards[task], path, device=device, ckpt=ckpt)
            print(f"wrote {path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
