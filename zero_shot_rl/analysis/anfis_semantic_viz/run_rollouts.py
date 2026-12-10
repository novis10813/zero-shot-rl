"""Generate the rollout set of docs/anfis-semantic-viz/viz-plan.md section 3 (inference only).

Files written (one per task and latent, 10 episodes each):
  <task>_zr.npz            latent meta["z_r"]; r_hat / w_bar are logged with the seed-1000 ANFIS only as a
                           placeholder, recompute them from the saved sensors for any other ANFIS.
  <task>_zft_s<seed>.npz   latent meta["z"] of that seed; r_hat / w_bar come from the same checkpoint.
Existing files are skipped, so a rerun converges to the same set.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from zero_shot_rl.analysis.anfis_semantic_viz.loaders import load_fb_agent
from zero_shot_rl.analysis.anfis_semantic_viz.paths import (
    DOMAIN,
    FT_SEEDS,
    ROLLOUT_DIR,
    ROLLOUT_ENV_SEEDS,
    ROLLOUT_FT_SEEDS,
    SENSORS,
    TASKS,
    anfis_ckpt,
)
from zero_shot_rl.analysis.anfis_semantic_viz.rollout import latent_manifest, rollout_latent
from zero_shot_rl.envs.rewards import RewardFunctionConstructor
from zero_shot_rl.latent.anfis import load_anfis
from zero_shot_rl.inference.episodes import save_episode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROLLOUT_DIR)
    ap.add_argument("--steps", type=int, default=None, help="cap steps per episode (smoke runs)")
    ap.add_argument("--tasks", nargs="*", default=list(TASKS))
    ap.add_argument("--env-seeds", type=int, nargs="*", default=list(ROLLOUT_ENV_SEEDS))
    args = ap.parse_args()

    device = torch.device("cpu")
    agent = load_fb_agent(device)
    rc = RewardFunctionConstructor(domain_name=DOMAIN, task_names=list(TASKS), seed=42, device=device)
    for task in args.tasks:
        reward_fn = rc.reward_functions[task]
        loaded = {s: load_anfis(anfis_ckpt(task, s)) for s in FT_SEEDS}
        z_r_all = torch.stack([loaded[s][1]["z_r"].float() for s in FT_SEEDS])
        if not torch.allclose(z_r_all, z_r_all[0].expand_as(z_r_all), atol=1e-6):
            raise RuntimeError(f"{task}: meta['z_r'] differs across seeds; the original latent is not unique")
        jobs = [("zr", f"{task}_zr.npz", z_r_all[0], "meta.z_r", FT_SEEDS[0])]
        jobs += [
            ("zft", f"{task}_zft_s{s}.npz", loaded[s][1]["z"].float(), "meta.z", s) for s in ROLLOUT_FT_SEEDS
        ]
        for kind, name, z, key, anfis_seed in jobs:
            path = args.out / name
            if path.exists():
                print(f"skip {path}", flush=True)
                continue
            t0 = time.time()
            arrays = rollout_latent(
                agent, z, loaded[anfis_seed][0], DOMAIN, SENSORS, reward_fn, args.env_seeds, steps=args.steps
            )
            manifest = {
                **latent_manifest(z, key),
                "task": task,
                "latent_kind": kind,
                "anfis_seed_logged": anfis_seed,
                "anfis_ckpt": str(anfis_ckpt(task, anfis_seed)),
                "fb_ckpt": "runs/fb/walker-T4.1.3.1-zsrl-297/checkpoints/660000.pt",
                "env_seeds": list(args.env_seeds),
            }
            save_episode(path, arrays, manifest)
            steps = arrays["action"].shape[0] * arrays["action"].shape[1]
            print(f"wrote {path}  {steps} steps in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
