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

## Stage 3: multi-domain

The ten configs in `stage3/` use the arm 2 protocol (`constrained_bounded`) with 2 or 3 terms per sensor (first-order consequent except `cmaes_walker_4d_t3_zero.yaml`, which uses zero-order consequent). Seven use the exact reward-function sensors. The sensor-expansion ablation (`maze_4d`, `quadruped_4d`, `walker_5d`) adds sensors to those sets, with 3 terms on every sensor. Params are MF + consequent.

| Config | Domain | Sensors | Rules | Params | FB checkpoint | Dataset |
|---|---|---|---|---|---|---|
| `stage3/cmaes_walker_4d_t2.yaml` | walker | `torso_height`, `torso_upright`, `horizontal_velocity`, `angmomentum` | 16 | 96 = 16 + 80 | `artifacts/runs/fb/walker-T4.1.3.1-zsrl-297/checkpoints/660000.pt` | `datasets/walker/rnd/dataset.npz` |
| `stage3/cmaes_walker_4d_t3.yaml` | walker | `torso_height`, `torso_upright`, `horizontal_velocity`, `angmomentum` | 81 | 429 = 24 + 405 | `artifacts/runs/fb/walker-T4.1.3.1-zsrl-297/checkpoints/660000.pt` | `datasets/walker/rnd/dataset.npz` |
| `stage3/cmaes_walker_4d_t3_zero.yaml` | walker | `torso_height`, `torso_upright`, `horizontal_velocity`, `angmomentum` | 81 | 105 = 24 + 81 (zero-order consequent) | `artifacts/runs/fb/walker-T4.1.3.1-zsrl-297/checkpoints/660000.pt` | `datasets/walker/rnd/dataset.npz` |
| `stage3/cmaes_walker_5d_t3.yaml` | walker | `torso_height`, `torso_upright`, `horizontal_velocity`, `angmomentum`, `com_vz` | 243 | 1488 = 30 + 1458 | `artifacts/runs/fb/walker-T4.1.3.1-zsrl-297/checkpoints/660000.pt` | `datasets/walker/rnd/dataset.npz` |
| `stage3/cmaes_quadruped_3d_t2.yaml` | quadruped | `torso_upright`, `com_height`, `torso_speed` | 8 | 44 = 12 + 32 | `artifacts/runs/fb/quadruped-T6.5-zsrl-155/checkpoints/220000.pt` | `datasets/quadruped/rnd/dataset.npz` |
| `stage3/cmaes_quadruped_3d_t3.yaml` | quadruped | `torso_upright`, `com_height`, `torso_speed` | 27 | 126 = 18 + 108 | `artifacts/runs/fb/quadruped-T6.5-zsrl-155/checkpoints/220000.pt` | `datasets/quadruped/rnd/dataset.npz` |
| `stage3/cmaes_quadruped_4d_t3.yaml` | quadruped | `torso_upright`, `com_height`, `torso_speed`, `torso_vel_x` | 81 | 429 = 24 + 405 | `artifacts/runs/fb/quadruped-T6.5-zsrl-155/checkpoints/220000.pt` | `datasets/quadruped/rnd/dataset.npz` |
| `stage3/cmaes_maze_2d_t2.yaml` | point_mass_maze | `pos_x`, `pos_y` | 4 | 20 = 8 + 12 | `artifacts/runs/fb/point_mass_maze-T6.5-zsrl-159/checkpoints/840000.pt` | `datasets/point_mass_maze/rnd/dataset.npz` |
| `stage3/cmaes_maze_2d_t3.yaml` | point_mass_maze | `pos_x`, `pos_y` | 9 | 39 = 12 + 27 | `artifacts/runs/fb/point_mass_maze-T6.5-zsrl-159/checkpoints/840000.pt` | `datasets/point_mass_maze/rnd/dataset.npz` |
| `stage3/cmaes_maze_4d_t3.yaml` | point_mass_maze | `pos_x`, `pos_y`, `vel_x`, `vel_y` | 81 | 429 = 24 + 405 | `artifacts/runs/fb/point_mass_maze-T6.5-zsrl-159/checkpoints/840000.pt` | `datasets/point_mass_maze/rnd/dataset.npz` |

Quadruped runs use `datasets/quadruped/rnd/dataset.npz`. The run command above applies.
