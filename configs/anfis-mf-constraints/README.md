# ANFIS MF constraints: Stage 2 Clean Walker pilot

The seven arms use the T6.5 Clean Walker sep-CMA-ES protocol (`cmaes_anfis_walker_clean`) and 4 reward sensors (36 rules).

| Arm | Config | Centers | Sigma | `param_scope` | `mf_init_scale` |
|---|---|---|---|---|---|
| 0 (baseline) | `cmaes_walker_unconstrained.yaml` | Gaussian, unconstrained | Gaussian, unconstrained | all (200) | null |
| 1 (primary) | `cmaes_walker_constrained_cumulative.yaml` | cumulative | spacing-coupled | all (200) | 0.2 |
| 2 | `cmaes_walker_constrained_bounded.yaml` | bounded | spacing-coupled | all (200) | 0.2 |
| 3 (control) | `cmaes_walker_frozen_mf.yaml` | Gaussian, frozen after warm start | Gaussian, frozen after warm start | consequent (180) | null |
| 4 | `cmaes_walker_constrained_cumulative_sigbound.yaml` | cumulative | bounded | all (200) | 0.2 |
| 5 | `cmaes_walker_constrained_bounded_sigbound.yaml` | bounded | bounded | all (200) | 0.2 |
| 6 | `cmaes_walker_constrained_cumulative_noscale.yaml` | cumulative | spacing-coupled | all (200) | null |

- FB checkpoint: `artifacts/runs/fb/walker-T4.1.3.1-zsrl-297/checkpoints/660000.pt`
- Dataset: `datasets/walker/rnd/dataset.npz`
- Run: `uv run python -m zero_shot_rl.finetune anfis_z --config <yaml> --checkpoint <fb> --dataset_path <npz> --out_dir <new dir>`
- To pair with T6.5 `ft<N>` (N = 1000..1090), add `--seed <N> --train_seed_offset <N*100>`.
