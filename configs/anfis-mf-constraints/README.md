# ANFIS MF constraints: Stage 2 Clean Walker pilot

The three arms use the T6.5 Clean Walker sep-CMA-ES protocol (`cmaes_anfis_walker_clean`) and 4 reward sensors (36 rules).

- `cmaes_walker_constrained_cumulative.yaml`: arm 1 (primary), constrained Gaussian, cumulative centers, all 200 parameters.
- `cmaes_walker_constrained_bounded.yaml`: arm 2, as arm 1 with bounded centers.
- `cmaes_walker_frozen_mf.yaml`: arm 3 (control), Gaussian MFs frozen after warm start, 180 consequent parameters.

- FB checkpoint: `artifacts/runs/fb/walker-T4.1.3.1-zsrl-297/checkpoints/660000.pt`
- Dataset: `datasets/walker/rnd/dataset.npz`
- Run: `uv run python -m zero_shot_rl.finetune anfis_z --config <yaml> --checkpoint <fb> --dataset_path <npz> --out_dir <new dir>`
- To pair with T6.5 `ft<N>` (N = 1000..1090), add `--seed <N> --train_seed_offset <N*100>`.
