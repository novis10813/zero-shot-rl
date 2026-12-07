## Soft FB Stage-1 Selection

| Domain | Seeds | Selected step | 5-seed IQM | Final step IQM (1M) | Best seed | Best seed IQM | Frozen FB (z_r) ref IQM | DiCOS checkpoint path |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| walker | 5 | 580,000 | 261.5 | 83.2 | 4 | 435.5 | 410.5 | `/ceph/sharedfs/work/IDLAB/zhizhongz895253/zsrl-t65/runs/soft_fb_walker_s4/agents/soft_fb/saved_models/local-run-Y-11-30-10-04-00/580000.pt` |
| quadruped | 5 | 60,000 | 203.2 | 95.5 | 0 | 337.5 | 697.6 | `/ceph/sharedfs/work/IDLAB/zhizhongz895253/zsrl-t65/runs/soft_fb_quadruped_s0/agents/soft_fb/saved_models/local-run-Y-11-30-10-10-56/60000.pt` |
| point_mass_maze | 5 | 840,000 | 86.8 | 10.1 | 4 | 23.2 | 0.0 | `/ceph/sharedfs/work/IDLAB/zhizhongz895253/zsrl-t65/runs/soft_fb_point_mass_maze_s4/agents/soft_fb/saved_models/local-run-Y-11-30-15-32-50/840000.pt` |

## Frozen FB (z_r) References (Expected Result 8 Comparison)

| Domain | Reference | Checkpoint | All-task IQM | Device | Eval protocol | Source |
|---|---|---|---:|---|---|---|
| walker | Frozen FB (z_r) (T6.5 BLS) (primary GPU match) | `660000.pt (T4.1.3.1 zero-shot-rl-297)` | 410.5 | idlab1 GPU0 (cuda) | zero_shot_rl.eval.bls_z (20 envs seeds 5..24, batch 2) | `data/inputs/walker/bls/main/eval_episodes.csv` |
| walker | Frozen FB (z_r) (T6.1) | `660000.pt (T4.1.3.1 zero-shot-rl-297)` | 363.5 | idlab (unrecorded in config_resolved.yaml) | zero_shot_rl.finetune.anfis_z --eval_zr_only (20 envs seeds 5..24, batch 1) | `tasks/T6.1-ood-fuzzy/data/inputs/frozen_fb/clean/frozen_fb_clean/table6.csv` |
| quadruped | Frozen FB (z_r) (Stage 1.5 LoLA baseline) (primary GPU match) | `quadruped_s3_220000.pt` | 697.6 | idlab1 GPU0 (cuda) | zero_shot_rl.finetune.anfis_z baseline_table6 (20 envs seeds 5..24, batch 1) | `data/inputs/quadruped/lola_z/ft*/baseline_table6.csv` |
| quadruped | Frozen FB (z_r) (Stage 1.5 CMA-ES/CEM/BLS baseline) | `quadruped_s3_220000.pt` | 538.8 | idlab1 CPU (--device cpu) | zero_shot_rl.finetune.anfis_z baseline_table6 (20 envs seeds 5..24, batch 1) | `data/inputs/quadruped/cmaes_z/ft*/baseline_table6.csv` |
| point_mass_maze | Frozen FB (z_r) (Stage 1.5 LoLA baseline) (primary GPU match) | `point_mass_maze_s2_840000.pt` | 0.0 | idlab1 GPU0 (cuda) | zero_shot_rl.finetune.anfis_z baseline_table6 (20 envs seeds 5..24, batch 1) | `data/inputs/point_mass_maze/lola_z/ft*/baseline_table6.csv` |
| point_mass_maze | Frozen FB (z_r) (Stage 1.5 CMA-ES/CEM/BLS baseline) | `point_mass_maze_s2_840000.pt` | 0.0 | idlab1 CPU (--device cpu) | zero_shot_rl.finetune.anfis_z baseline_table6 (20 envs seeds 5..24, batch 1) | `data/inputs/point_mass_maze/cmaes_z/ft*/baseline_table6.csv` |

## Soft FB Stage-1 Per-Seed Breakdown

### walker (selected step 580,000)

| Seed | Selected step IQM | Final step IQM (1M) | Self-best step | Self-best IQM | stand | walk | run | flip |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 78.6 | 51.7 | 160,000 | 115.9 | 440.7 | 66.9 | 70.1 | 87.0 |
| 1 | 279.8 | 98.0 | 220,000 | 353.7 | 399.9 | 262.7 | 83.4 | 296.9 |
| 2 | 400.6 | 124.2 | 580,000 | 400.6 | 496.2 | 562.0 | 202.2 | 305.0 |
| 3 | 81.5 | 82.7 | 100,000 | 124.8 | 329.6 | 73.5 | 58.1 | 89.5 |
| 4 | 435.5 | 73.5 | 580,000 | 435.5 | 582.9 | 487.8 | 190.4 | 383.3 |

### quadruped (selected step 60,000)

| Seed | Selected step IQM | Final step IQM (1M) | Self-best step | Self-best IQM | stand | jump | roll | roll_fast |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 337.5 | 85.0 | 60,000 | 337.5 | 562.3 | 360.4 | 297.1 | 314.6 |
| 1 | 75.3 | 34.7 | 720,000 | 235.4 | 120.9 | 29.6 | 174.1 | 29.8 |
| 2 | 125.8 | 29.4 | 240,000 | 383.4 | 147.5 | 116.9 | 134.7 | 78.9 |
| 3 | 217.2 | 206.7 | 260,000 | 551.5 | 481.9 | 230.7 | 203.7 | 174.6 |
| 4 | 242.3 | 15.4 | 60,000 | 242.3 | 317.1 | 237.9 | 246.7 | 218.3 |

### point_mass_maze (selected step 840,000)

| Seed | Selected step IQM | Final step IQM (1M) | Self-best step | Self-best IQM | reach_top_left | reach_top_right | reach_bottom_left | reach_bottom_right |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.0 | 0.0 | 420,000 | 38.5 | 0.0 | 0.0 | 162.1 | 0.0 |
| 1 | 0.0 | 0.0 | 200,000 | 16.4 | 10.8 | 0.0 | 0.0 | 0.0 |
| 2 | 0.0 | 0.0 | 640,000 | 10.2 | 3.1 | 0.0 | 0.0 | 0.0 |
| 3 | 0.0 | 26.1 | 920,000 | 31.4 | 646.1 | 0.0 | 0.0 | 0.0 |
| 4 | 23.2 | 0.0 | 680,000 | 50.0 | 46.3 | 785.4 | 0.0 | 0.0 |
