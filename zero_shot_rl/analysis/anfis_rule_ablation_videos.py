"""Videos of the finetuned ANFIS z and of that z with its first or second most important rule removed.

z is computed the way the finetune run computed it: ``weighted_z(anfis(sensors), B(obs))`` on the run's
reference set (``reference`` block of config_resolved.yaml: seed 42, 100000 transitions, 10000 states
of the walker RND dataset). Removing rule k sets its THEN output to zero on those same states, so
z_{-k} = normalize(sum_j u_j - u_k) with u_j = mean_i wbar_j f_j B_i. Importance ranks rules by
angle(z, z_{-k}) on the reference set.

The rebuilt reference set does not reproduce the finetune run's sample state by state: z on it is about
6 degrees from meta["z"], and the reward-weighted z_r is about the same distance from meta["z_r"], so the
gap is a different 10000-state sample, not the ANFIS. All three videos therefore use z computed on the
rebuilt set ("full" included), so the removed rule is the only difference between them; meta["z"] is
evaluated as a reference only.

Each z runs one batch of 10 episodes (env seeds 25..34, one policy call per step for the batch, the same
batching as the rollout set). The env seed per task is the one on which "full" has the highest return, and
each video is that seed's episode from its z's batch, so the video is the scored episode itself.

    MUJOCO_GL=egl PYTHONPATH=. uv run python -m zero_shot_rl.analysis.anfis_rule_ablation_videos
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from zero_shot_rl.analysis.anfis_semantic_viz.loaders import load_fb_agent
from zero_shot_rl.analysis.anfis_semantic_viz.paths import (
    ANALYZED_SEED,
    ARTIFACT_ROOT,
    DOMAIN,
    ROLLOUT_ENV_SEEDS,
    SENSORS,
    TASKS,
    anfis_ckpt,
)
from zero_shot_rl.analysis.anfis_semantic_viz.table import _physical_terms  # pylint: disable=protected-access
from zero_shot_rl.latent.anfis import rule_contributions
from zero_shot_rl.latent.geometry import angle_deg, latent_from_sum
from zero_shot_rl.inference.rollout import make_envs, rollout
from zero_shot_rl.inference.video import write_video
from zero_shot_rl.data.reference import collect_reference_set
from zero_shot_rl.latent.anfis import load_anfis, weighted_z

RND_DATASET = Path("/mnt/train-data-1-hdd/sam/zero-shot-rl/datasets/walker/rnd/dataset.npz")
REFERENCE = {"dataset_transitions": 100000, "z_inference_steps": 10000, "seed": 42, "discount": 0.98}
N_JITTER = 4
JITTER = 1e-6
OUT = ARTIFACT_ROOT / "anfis-semantic-viz" / "ablation_videos"


def reference_set(agent, cache: Path):
    if cache.exists():
        d = np.load(cache)
        return torch.as_tensor(d["sensors"]), torch.as_tensor(d["backward"])
    obs, sensors, _, _ = collect_reference_set(
        dataset_path=RND_DATASET,
        domain=DOMAIN,
        sensor_names=list(SENSORS),
        tasks=list(TASKS),
        device=torch.device("cpu"),
        **REFERENCE,
    )
    with torch.no_grad():
        backward = agent.FB.backward_representation(obs)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, sensors=sensors.numpy(), backward=backward.numpy())
    return sensors, backward


def rank_tuple(model, k: int) -> str:
    _, _, ranks, _, _ = _physical_terms(model)
    idx = model.rule_indices[k].tolist()
    return "-".join(str(int(ranks[i][t])) for i, t in enumerate(idx))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=list(TASKS))
    args = ap.parse_args()

    from zero_shot_rl.envs.rewards import RewardFunctionConstructor

    agent = load_fb_agent()
    rc = RewardFunctionConstructor(domain_name=DOMAIN, task_names=list(TASKS), seed=42, device=torch.device("cpu"))
    sensors, backward = reference_set(agent, OUT / "reference_set.npz")
    seeds = list(ROLLOUT_ENV_SEEDS)
    summary = []
    for task in args.tasks:
        model, meta = load_anfis(anfis_ckpt(task, ANALYZED_SEED))
        model.eval()
        z_meta = meta["z"].float()
        u = rule_contributions(model, sensors, backward)
        # All three z go through latent_from_sum so they share one float path; the policy is sensitive
        # enough that weighted_z's own rounding (about 1e-4 deg away) changes single episodes.
        z_ref = latent_from_sum(u.sum(0))
        with torch.no_grad():
            if angle_deg(z_ref, weighted_z(model(sensors), backward)) > 1e-2:
                raise RuntimeError(f"{task}: sum of rule contributions does not match weighted_z")
        importance = np.array([angle_deg(z_ref, latent_from_sum(u.sum(0) - u[k])) for k in range(u.shape[0])])
        top = [int(k) for k in np.argsort(-importance)[:2]]
        variants = {
            "full": (z_ref, None),
            "minus_rule1": (latent_from_sum(u.sum(0) - u[top[0]]), top[0]),
            "minus_rule2": (latent_from_sum(u.sum(0) - u[top[1]]), top[1]),
        }

        episodes = {}
        for name, (z, _) in {**variants, "meta_z": (z_meta, None)}.items():
            envs = make_envs("walker", seeds)
            try:
                episodes[name] = rollout(
                    agent, envs, z, reward_fn=rc.reward_functions[task],
                    record=() if name == "meta_z" else ("frames",), frame_stride=2,
                )
            finally:
                for env in envs:
                    env.close()
        si = int(np.argmax(episodes["full"].returns))

        # Noise floor: the same z with relative jitter JITTER on the unnormalized sum (about 1e-4 deg).
        gen = torch.Generator().manual_seed(0)
        jitter_means = {}
        for name, (_, k) in variants.items():
            u_sum = u.sum(0) - (0 if k is None else u[k])
            means = [float(episodes[name].returns.mean())]
            for _ in range(N_JITTER):
                zj = latent_from_sum(u_sum * (1 + JITTER * torch.randn(u_sum.shape, generator=gen)))
                envs = make_envs("walker", seeds)
                try:
                    means.append(float(rollout(agent, envs, zj, reward_fn=rc.reward_functions[task]).returns.mean()))
                finally:
                    for env in envs:
                        env.close()
            jitter_means[name] = means
        env_seed = seeds[si]

        for name, (z, k) in variants.items():
            ep = episodes[name]
            path = OUT / f"{task}_{name}.mp4"
            write_video(ep.frames[si], path, overwrite=True)
            summary.append(
                {
                    "task": task,
                    "variant": name,
                    "removed_rule": "" if k is None else rank_tuple(model, k),
                    "removed_rule_stored_index": "" if k is None else k,
                    "importance_deg": "" if k is None else round(float(importance[k]), 2),
                    "angle_to_full_deg": round(angle_deg(z, z_ref), 2),
                    "env_seed": env_seed,
                    "video_return": round(float(ep.returns[si]), 1),
                    "mean_return_seeds_25_34": round(float(ep.returns.mean()), 1),
                    "mean_return_5_jittered_z": round(float(np.mean(jitter_means[name])), 1),
                    "min_max_of_5_jittered_means": f"{min(jitter_means[name]):.0f}..{max(jitter_means[name]):.0f}",
                    "full_vs_meta_z_deg": round(angle_deg(z_ref, z_meta), 2),
                    "meta_z_mean_return_seeds_25_34": round(float(episodes["meta_z"].returns.mean()), 1),
                    "video": path.name,
                }
            )
            print(summary[-1], flush=True)

    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    (OUT / "reference.json").write_text(
        json.dumps({"dataset": str(RND_DATASET), **REFERENCE, "anfis_seed": ANALYZED_SEED}, indent=1)
    )
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
