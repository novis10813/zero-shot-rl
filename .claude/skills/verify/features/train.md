# Train FB / soft FB

Offline pre-training of an FB (or soft FB) agent on an ExORL dataset; writes one run directory.

## Sub-features

- `fb` and `soft_fb` algorithms; domains walker, quadruped, point_mass_maze.
- Run directory `<runs_dir>/<algo>/<run_name>/`: `run.json` (argv, git commit and dirty flag, config),
  `metrics.jsonl` (one line per evaluation), `checkpoints/<step>.pt`.
- Evaluation every `eval_frequency` steps (20000, from `zero_shot_rl/agents/fb/config.yaml`), seeded
  `eval_seed + i`.

## How to get to it (user POV)

`uv run python -m zero_shot_rl.train exorl fb walker rnd --eval_tasks stand walk run flip`, or
`scripts/train.sh`, which wraps the same module.

## Driving it with the CLI

```bash
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=<i> uv run python -m zero_shot_rl.train exorl fb walker rnd \
  --eval_tasks stand --learning_steps 200 --dataset_transitions 100000 \
  --dataset_path datasets/walker/rnd/dataset.npz --runs_dir "$EV/runs" --run_name smoke \
  2>&1 | tee "$EV/train.log"
```

About 11 s. Step 0 runs one update, evaluates, and saves. Proof:

- the log has `Step 0 eval: eval/stand/episode_reward_iqm=...` and `Model of step 0 saved at $EV/runs/fb/smoke/checkpoints/0.pt`;
- `$EV/runs/fb/smoke/` holds `run.json`, `metrics.jsonl` (one line with `"step": 0`), `checkpoints/0.pt`;
- `run.json` `git.commit` equals `git rev-parse HEAD`, and `git.dirty` matches `git status`;
- `load_agent("$EV/runs/fb/smoke/checkpoints/0.pt", torch.device("cpu"))` returns an `FB`.

## Gotchas

- Only steps that are multiples of 20000 are evaluated and saved. With `--learning_steps 200` the
  checkpoint is from step 0; to see a second checkpoint use `--learning_steps 20000` (minutes, not seconds).
- Without `--runs_dir` the run goes to `artifacts/runs/`, next to the research runs. Always pass it.
- W&B is off unless `--wandb_logging True`; leave it off for verification.
- The step-0 IQM is from an almost untrained agent (139.6 on stand at `3b0a6e4`); it proves the path
  runs, not the learning.
