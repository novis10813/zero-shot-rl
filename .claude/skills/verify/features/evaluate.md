# Evaluate a checkpoint

Scores a saved FB / soft FB checkpoint on ExORL tasks: infers z per task from the dataset, rolls out the
deterministic policy, reports IQMs.

## Sub-features

- `--eval_rollouts` episodes per task; episode `i` in an environment seeded `--eval_seed + i`.
- `--dynamics <yaml>` evaluates under shifted dynamics.
- `--out <file.json>` writes the metrics.

## How to get to it (user POV)

`uv run python -m zero_shot_rl.eval checkpoint <ckpt.pt> <domain> --dataset_path ... --eval_tasks ...`, or
`scripts/evaluate.sh checkpoint ...`.

## Driving it with the CLI

```bash
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=<i> uv run python -m zero_shot_rl.eval checkpoint \
  artifacts/runs/fb/walker-T4.1.3.1-zsrl-297/checkpoints/660000.pt walker \
  --dataset_path datasets/walker/rnd/dataset.npz --eval_tasks stand walk --eval_rollouts 2 \
  --dataset_transitions 100000 --out "$EV/evaluate.json" 2>&1 | tee "$EV/evaluate.log"
```

About 15 s. Known values at `3b0a6e4`, reproduced exactly on two runs:
`eval/stand/episode_reward_iqm=645.296`, `eval/walk/episode_reward_iqm=539.699`,
`eval/task_reward_iqm=592.497`. `$EV/evaluate.json` holds the same numbers under `metrics`.

## Gotchas

- A change to these numbers with the same command means evaluation, z inference, data loading or the
  checkpoint changed. If that is intended, it needs a `docs/log.md` entry (see `AGENTS.md`, Numbers).
- Numbers before the 2026-12-10 evaluation-seeding change are not comparable (`docs/log.md`).
