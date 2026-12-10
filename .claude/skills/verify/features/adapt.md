# Adapt a task latent

Test-time adaptation of the task latent of a frozen FB checkpoint (LoLA, ReLA, CEM, CMA-ES, OpTI-BFM,
OpTI-BFM-TS), directly in z or through ANFIS rule parameters.

## Sub-features

- `algo` and `param` come from the config (`configs/adapt/<algo>_<param>_<domain>.yaml`); `--algo` /
  `--param` override.
- Budget `--max_env_steps`, evaluation every `--eval_every_env_steps`, `--tasks` subset.
- Outputs in `--out_dir`: `table6.csv` (per-step IQM, read by `analysis.table6_aggregate`),
  `baseline_table6.csv`, `train.csv`, `eval_episodes.csv`, `config_resolved.yaml`,
  `models/<task>_{best,final}.pt`.

## How to get to it (user POV)

`uv run python -m zero_shot_rl.finetune anfis_z --config <yaml> --checkpoint <ckpt> --dataset_path ... --out_dir ...`,
or `scripts/finetune.sh`.

## Driving it with the CLI

```bash
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=<i> uv run python -m zero_shot_rl.finetune anfis_z \
  --config configs/adapt/optibfm_z_walker.yaml \
  --checkpoint artifacts/runs/fb/walker-T4.1.3.1-zsrl-297/checkpoints/660000.pt \
  --dataset_path datasets/walker/rnd/dataset.npz --tasks stand \
  --max_env_steps 2000 --eval_every_env_steps 2000 --out_dir "$EV/adapt" 2>&1 | tee "$EV/adapt.log"
```

About 25 s. Proof: the log ends with `Wrote $EV/adapt/table6.csv`; `table6.csv` has rows for steps 0 and
2000 (at `3b0a6e4`: 561.92 and 415.44 on stand); `models/stand_best.pt` and `stand_final.pt` load with
`zero_shot_rl.adapt.latents.load_latent_checkpoint`.

## Gotchas

- Only walker data is local, so only `*_walker*` configs (`optibfm_z_walker`, `optibfm_ts_z_walker`,
  `anfis_walker_unnorm`) run here. Other domains fail on the missing dataset; report that, do not swap in
  walker under another domain's config.
- The printed `baseline z_r` IQM (483.4) differs from the step-0 row (561.9) even though `cos=1.0000`. The
  stored T6.5 run `optibfm_z_walker_clean_ft1080` shows the same gap (594.5 vs 561.9), so it predates the
  restructure; do not read it as a regression.
- The run refuses to overwrite an existing `table6.csv`; use a fresh `$EV`.
- Every algorithm's exact outputs are pinned by `tests/test_adapt_golden.py`; this recipe checks the CLI
  end to end on real data, which the goldens do not.
