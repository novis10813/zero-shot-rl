### quadruped

| Method | Step | stand | jump | roll | roll_fast | All-task IQM | Source |
|---|---:|---:|---:|---:|---:|---:|---|
| Frozen FB (z_r)（同次 BLS 執行） | — | 667.1 | 485.7 | 591.9 | 381.7 | 538.8 | tasks/T6.5-more-env/data/inputs/quadruped/bls/z_r/eval_episodes.csv |
| BLS (z_r 錨點) | — | 619.1 | 528.7 | 546.8 | 531.2 | 539.0 | tasks/T6.5-more-env/data/inputs/quadruped/bls/z_r/eval_episodes.csv |
| CMA-ES (full-cov) (select) | 760,000 | 898.7 | 718.9 | 878.3 | 544.5 | 798.6 | data/inputs/quadruped/cmaes_z/ft* (10 seeds) |
| CMA-ES (full-cov) (800k) | 800,000 | 903.3 | 712.8 | 868.3 | 547.1 | 790.6 | data/inputs/quadruped/cmaes_z/ft* (10 seeds) |
| CEM (select) | 280,000 | 925.3 | 703.4 | 889.7 | 530.5 | 796.5 | data/inputs/quadruped/cem_z/ft* (10 seeds) |
| CEM (800k) | 800,000 | 928.1 | 697.2 | 879.4 | 530.4 | 788.3 | data/inputs/quadruped/cem_z/ft* (10 seeds) |

### point_mass_maze

| Method | Step | reach_top_left | reach_top_right | reach_bottom_left | reach_bottom_right | All-task IQM | Source |
|---|---:|---:|---:|---:|---:|---:|---|
| Frozen FB (z_r)（同次 BLS 執行） | — | 929.7 | 0.0 | 0.0 | 0.0 | 0.0 | tasks/T6.5-more-env/data/inputs/point_mass_maze/bls/z_r/eval_episodes.csv |
| BLS (z_r 錨點) | — | 50.5 | 0.0 | 0.0 | 0.0 | 0.0 | tasks/T6.5-more-env/data/inputs/point_mass_maze/bls/z_r/eval_episodes.csv |
| Frozen FB (z_goal)（同次 BLS 執行） | — | 102.4 | 771.5 | 148.5 | 0.0 | 125.4 | tasks/T6.5-more-env/data/inputs/point_mass_maze/bls/z_goal/eval_episodes.csv |
| BLS (z_goal 錨點) | — | 5.7 | 717.1 | 0.0 | 0.0 | 2.9 | tasks/T6.5-more-env/data/inputs/point_mass_maze/bls/z_goal/eval_episodes.csv |
| CMA-ES (full-cov) (select) | 760,000 | 945.6 | 810.7 | 600.2 | 524.1 | 705.5 | data/inputs/point_mass_maze/cmaes_z/ft* (10 seeds) |
| CMA-ES (full-cov) (800k) | 800,000 | 935.0 | 801.6 | 480.1 | 543.2 | 672.4 | data/inputs/point_mass_maze/cmaes_z/ft* (10 seeds) |
| CEM (select) | 720,000 | 939.6 | 790.5 | 36.0 | 314.1 | 552.3 | data/inputs/point_mass_maze/cem_z/ft* (10 seeds) |
| CEM (800k) | 800,000 | 933.8 | 766.8 | 35.6 | 315.3 | 541.0 | data/inputs/point_mass_maze/cem_z/ft* (10 seeds) |
