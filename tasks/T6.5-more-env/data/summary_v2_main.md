### Clean walker

| Method | n | z_r (same run, device) | 800k IQM | Δ vs z_r | 95% CI of 800k IQM | select IQM |
|---|---:|---:|---:|---:|---:|---:|
| Frozen FB z_r | — | 410.5 (GPU) | 410.5 | — | — | — |
| BLS (z_r anchor) | — | 410.5 (GPU) | 275.3 | -135.2 | — | — |
| OpTI-BFM UCB | 10 | 306.8 (CPU) | 334.4 | +27.6 | [304.7, 357.2] | 339.3 |
| OpTI-BFM TS | 10 | 306.8 (CPU) | 353.8 | +46.9 | [329.7, 373.7] | 364.5 |
| Soft FB z_r (frozen) | — | — (GPU) | 407.5 | — | — | — |

### Clean quadruped

| Method | n | z_r (same run, device) | 800k IQM | Δ vs z_r | 95% CI of 800k IQM | select IQM |
|---|---:|---:|---:|---:|---:|---:|
| Frozen FB z_r | — | 538.8 (CPU) | 538.8 | — | — | — |
| BLS (z_r anchor) | — | 538.8 (CPU) | 539.0 | +0.2 | — | — |
| CEM | 10 | 538.8 (CPU) | 788.3 | +249.5 | [777.4, 798.9] | 796.5 |
| CMA-ES (full-cov) | 10 | 538.8 (CPU) | 790.6 | +251.8 | [777.0, 802.8] | 798.6 |
| LoLA | 10 | 697.6 (GPU) | 720.2 | +22.6 | [661.4, 766.4] | 768.8 |
| OpTI-BFM UCB | 10 | 544.6* (CPU) | 741.3 | +196.6 | [719.7, 761.7] | 748.9 |
| OpTI-BFM TS | 10 | 538.8 (CPU) | 703.1 | +164.3 | [680.4, 724.6] | 721.7 |
| Soft FB z_r (frozen) | — | — (GPU) | 344.9 | — | — | — |

### Clean point_mass_maze

| Method | n | z_r (same run, device) | 800k IQM | Δ vs z_r | 95% CI of 800k IQM | select IQM |
|---|---:|---:|---:|---:|---:|---:|
| Frozen FB z_r | — | 0.0 (CPU) | 0.0 | — | — | — |
| Frozen FB z_goal | — | 125.4 (CPU) | 125.4 | — | — | — |
| BLS (z_r anchor) | — | 0.0 (CPU) | 0.0 | +0.0 | — | — |
| BLS (z_goal anchor) | — | 125.4 (CPU) | 2.9 | -122.6 | — | — |
| CEM | 10 | 0.0 (CPU) | 541.0 | +541.0 | [461.6, 617.1] | 552.3 |
| CMA-ES (full-cov) | 10 | 0.0 (CPU) | 672.4 | +672.4 | [633.3, 717.8] | 705.5 |
| LoLA | 10 | 0.0 (GPU) | 463.1 | +463.1 | [374.2, 579.1] | 463.1 |
| ReLA | 10 | 0.0 (GPU) | 0.0 | +0.0 | [0.0, 0.0] | 15.0 |
| OpTI-BFM UCB | 10 | 0.0 (CPU) | 0.0 | +0.0 | [0.0, 0.0] | 1.0 |
| OpTI-BFM TS | 10 | 0.0 (CPU) | 0.0 | +0.0 | [0.0, 0.0] | 0.1 |
| Soft FB z_r (frozen) | — | — (GPU) | 37.7 | — | — | — |

### OOD walker friction_mild

| Method | n | z_r (same run, device) | 800k IQM | Δ vs z_r | 95% CI of 800k IQM | select IQM | Source |
|---|---:|---:|---:|---:|---:|---:|---|
| Frozen FB z_r | — | 188.5 (GPU) | 188.5 | — | — | — | T6.1 (GPU) |
| BLS | — | 218.1 (GPU) | 197.1 | -21.1 | — | — | T6.5 (GPU) |
| CEM | 10 | 180.7 (CPU) | 511.2 | +330.5 | [487.0, 533.6] | 519.4 | T6.2 (CPU) |
| CMA-ES (full-cov) | 10 | 180.7 (CPU) | 615.1 | +434.4 | [593.4, 635.5] | 616.6 | T6.2 (CPU) |
| LoLA | 10 | 188.5 (GPU) | 553.1 | +364.6 | [537.6, 570.5] | 553.1 | T6.2 (GPU) |
| ReLA | 10 | 188.5 (GPU) | 664.0 | +475.5 | [623.2, 683.9] | 677.4 | T6.2 (GPU) |

### OOD walker friction_high_mild

| Method | n | z_r (same run, device) | 800k IQM | Δ vs z_r | 95% CI of 800k IQM | select IQM | Source |
|---|---:|---:|---:|---:|---:|---:|---|
| Frozen FB z_r | — | 277.0 (GPU) | 277.0 | — | — | — | T6.1 (GPU) |
| BLS | — | 307.7 (GPU) | 251.2 | -56.4 | — | — | T6.5 (GPU) |
| CEM | 10 | 324.1 (CPU) | 530.1 | +206.0 | [506.9, 553.9] | 530.3 | T6.2 (CPU) |
| CMA-ES (full-cov) | 10 | 324.1 (CPU) | 643.9 | +319.8 | [624.1, 663.6] | 656.5 | T6.2 (CPU) |
| LoLA | 10 | 277.0 (GPU) | 604.2 | +327.2 | [582.3, 623.2] | 604.7 | T6.2 (GPU) |
| ReLA | 10 | 277.0 (GPU) | 686.9 | +409.9 | [649.6, 701.8] | 686.9 | T6.2 (GPU) |

### OOD walker actuator_mild

| Method | n | z_r (same run, device) | 800k IQM | Δ vs z_r | 95% CI of 800k IQM | select IQM | Source |
|---|---:|---:|---:|---:|---:|---:|---|
| Frozen FB z_r | — | 180.9 (GPU) | 180.9 | — | — | — | T6.1 (GPU) |
| BLS | — | 190.0 (GPU) | 143.8 | -46.3 | — | — | T6.5 (GPU) |
| CEM | 10 | 180.9 (CPU) | 423.3 | +242.4 | [389.0, 454.3] | 428.7 | T6.2 (CPU) |
| CMA-ES (full-cov) | 10 | 180.9 (CPU) | 543.7 | +362.8 | [527.2, 558.8] | 549.3 | T6.2 (CPU) |
| LoLA | 10 | 180.9 (GPU) | 493.5 | +312.6 | [468.3, 514.0] | 514.2 | T6.2 (GPU) |
| ReLA | 10 | 180.9 (GPU) | 646.8 | +466.0 | [605.4, 664.4] | 651.5 | T6.2 (GPU) |
| OpTI-BFM UCB | 10 | 190.5 (GPU) | 181.8 | -8.6 | [154.3, 206.6] | 181.8 | T6.5 (GPU) |
