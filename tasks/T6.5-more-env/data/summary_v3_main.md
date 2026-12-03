### Clean walker

| Method | 800k IQM | select IQM | 95% CI of 800k IQM | Δ vs z_r |
|---|---:|---:|---:|---:|
| Frozen FB z_r | 410.5 | — | — | — |
| BLS | 275.3 | — | — | -135.2 |
| OpTI-BFM UCB | 334.4 | 339.3 | [304.7, 357.2] | -76.0 |
| OpTI-BFM TS | 353.8 | 364.5 | [329.7, 373.7] | -56.7 |
| Soft FB z_r (frozen) | 407.5 | — | — | -3.0 |

註：Frozen FB z_r 取自 T6.5 Frozen FB z_r（GPU，410.5）。

### Clean quadruped

| Method | 800k IQM | select IQM | 95% CI of 800k IQM | Δ vs z_r |
|---|---:|---:|---:|---:|
| Frozen FB z_r | 697.6 | — | — | — |
| BLS | 539.0 | — | — | -158.6 |
| OpTI-BFM UCB | 741.3 | 748.9 | [719.7, 761.7] | +43.7 |
| OpTI-BFM TS | 703.1 | 721.7 | [680.4, 724.6] | +5.5 |
| Soft FB z_r (frozen) | 344.9 | — | — | -352.7 |
| LoLA | 720.2 | 768.8 | [661.4, 766.4] | +22.6 |

註：Frozen FB z_r 取自 T6.5 LoLA（GPU，697.6）。

### Clean point_mass_maze

| Method | 800k IQM | select IQM | 95% CI of 800k IQM | Δ vs z_r |
|---|---:|---:|---:|---:|
| Frozen FB z_r | 0.0 | — | — | — |
| BLS | 0.0 | — | — | +0.0 |
| OpTI-BFM UCB | 0.0 | 1.0 | [0.0, 0.0] | +0.0 |
| OpTI-BFM TS | 0.0 | 0.1 | [0.0, 0.0] | +0.0 |
| Soft FB z_r (frozen) | 37.7 | — | — | +37.7 |
| ReLA | 0.0 | 15.0 | [0.0, 0.0] | +0.0 |
| LoLA | 463.1 | 463.1 | [374.2, 579.1] | +463.1 |

註：Frozen FB z_r 取自 T6.5 CEM（CPU，0.0）。

### OOD walker friction_mild

| Method | 800k IQM | select IQM | 95% CI of 800k IQM | Δ vs z_r |
|---|---:|---:|---:|---:|
| Frozen FB z_r | 245.6 | — | — | — |
| BLS | 197.1 | — | — | -48.6 |
| ReLA | 664.0 | 677.4 | [623.2, 683.9] | +418.3 |
| LoLA | 553.1 | 553.1 | [537.6, 570.5] | +307.4 |

註：Frozen FB z_r 取自 T6.5 OpTI-BFM UCB（GPU，245.6）；LoLA、ReLA 取自 T6.2。

### OOD walker friction_high_mild

| Method | 800k IQM | select IQM | 95% CI of 800k IQM | Δ vs z_r |
|---|---:|---:|---:|---:|
| Frozen FB z_r | 324.1 | — | — | — |
| BLS | 251.2 | — | — | -72.9 |
| ReLA | 686.9 | 686.9 | [649.6, 701.8] | +362.8 |
| LoLA | 604.2 | 604.7 | [582.3, 623.2] | +280.1 |

註：Frozen FB z_r 取自 T6.2 CEM（CPU，324.1）；LoLA、ReLA 取自 T6.2。

### OOD walker actuator_mild

| Method | 800k IQM | select IQM | 95% CI of 800k IQM | Δ vs z_r |
|---|---:|---:|---:|---:|
| Frozen FB z_r | 190.5 | — | — | — |
| BLS | 143.8 | — | — | -46.7 |
| OpTI-BFM UCB | 181.8 | 181.8 | [154.3, 206.6] | -8.6 |
| ReLA | 646.8 | 651.5 | [605.4, 664.4] | +456.4 |
| LoLA | 493.5 | 514.2 | [468.3, 514.0] | +303.0 |

註：Frozen FB z_r 取自 T6.5 OpTI-BFM UCB（GPU，190.5）；LoLA、ReLA 取自 T6.2。
