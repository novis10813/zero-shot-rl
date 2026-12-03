| Setting | Method | n | z_r (same run, device) | 800k IQM | Δ vs z_r | 95% CI of 800k IQM | select IQM | Source |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Clean quadruped | ReLA | 2 | 697.6 (GPU) | 300.4 | -397.2 | [300.4, 329.3] | 346.5 | T6.5 (GPU) |
| Clean quadruped | ReLA-warm | 2 | 697.6 (GPU) | 381.0 | -316.6 | [330.4, 431.6] | 533.8 | T6.5 (GPU) |
| Clean quadruped | OpTI-BFM UCB | 9 | 545.3* (CPU) | 736.2 | +190.9 | [714.5, 756.8] | 744.3 | T6.5 (CPU) |
| Clean point_mass_maze | ReLA | 9 | 0.0 (GPU) | 0.0 | +0.0 | [0.0, 0.0] | 16.6 | T6.5 (GPU) |
| Clean point_mass_maze | OpTI-BFM UCB | 6 | 0.0 (CPU) | 0.0 | +0.0 | [0.0, 0.0] | 0.0 | T6.5 (CPU) |
| OOD walker friction_mild | OpTI-BFM UCB | 1 | 245.6 (GPU) | 304.1 | +58.4 | [304.1, 304.1] | 319.3 | T6.5 (GPU) |
| OOD walker friction_high_mild | OpTI-BFM UCB | 8 | 293.2 (GPU) | 248.2 | -45.0 | [202.9, 290.5] | 273.6 | T6.5 (GPU) |
