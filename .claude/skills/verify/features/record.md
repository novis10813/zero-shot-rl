# Record episodes and videos

Records one deterministic 1000-step episode per checkpoint and task: actions and per-step rewards to an
episode file, and an mp4 per episode.

## Sub-features

- `--checkpoints LABEL path [path ...]`, repeatable per algorithm; each path is a seed.
- `--env_seed`, `--frame_stride` (every n-th step becomes a frame, 30 fps).
- Episode file readable with `zero_shot_rl.inference.episodes.load_episode`.

## How to get to it (user POV)

`uv run python -m zero_shot_rl.eval record_episode --checkpoints FB <ckpt> --dataset_path ... --out <npz> --video_dir <dir>`.

## Driving it with the CLI

```bash
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=<i> uv run python -m zero_shot_rl.eval record_episode \
  --checkpoints FB artifacts/runs/fb/walker-T4.1.3.1-zsrl-297/checkpoints/660000.pt \
  --dataset_path datasets/walker/rnd/dataset.npz --dataset_transitions 100000 \
  --out "$EV/record/episodes.npz" --video_dir "$EV/record/videos" 2>&1 | tee "$EV/record.log"
```

About 14 s. Proof at `3b0a6e4`:

- the log prints `FB/seed0/<task>: return` 494 / 565 / 212 / 323 for stand / walk / run / flip;
- `episodes.npz` has `FB/seed0/<task>` actions `(1000, 6)` and `FB/seed0/<task>/reward` `(1000,)` whose
  sums equal those returns;
- `videos/FB_seed0_<task>.mp4` exist; `ffprobe` shows 320x240 and 500 frames (stride 2).

## Gotchas

- Needs `MUJOCO_GL=egl`; without it rendering fails on a headless machine.
- Single episode from one seed, so these returns are not the IQMs of `evaluate.md`.
