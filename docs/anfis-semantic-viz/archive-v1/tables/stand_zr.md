# stand / zr: IF...THEN tables (top rules; the full 36-rule table is in the csv file of the same name)

## stand / zr / ANFIS seed 1000

State set: rollouts under `zr`; latent sources: meta.z_r#ee3836ab. Rule strength = softmax(sum log mu / T), T = 2, so every IF is soft and relative to the other rules.
Angle between z computed on these states and the executed latent: 72.3 deg. Table reproduces the model to 8.8e-07. Top 13 rules hold 81% of the importance and 59% of the mean rule strength.

Term quality (min adjacent-center gap / mean sigma; flagged below 0.5): torso_height 1.00, torso_upright 1.57, horizontal_velocity 0.30 (flag), angmomentum 1.59

Average slope of the model output on each sensor (expected non-decreasing from the reward code): torso_height +3.21 (agrees), torso_upright -0.222 (DISAGREES), horizontal_velocity +0.267, angmomentum -0.00713

| rank tuple | IF torso_height | IF torso_upright | IF horizontal_velocity | IF angmomentum | THEN output = ... | importance (deg) | support | flags |
|---|---|---|---|---|---|---|---|---|
| 2-0-0-0 | 1.47 ± 0.411 | -0.778 ± 1.56 | 0.274 ± 1.54 | -23 ± 76.2 | +6.01·torso_height +1.48·torso_upright -0.639·horizontal_velocity -0.0501·angmomentum -2.35 | 13.16 | 0.040 | overlap:horizontal_velocity;always_true:angmomentum |
| 1-1-1-0 | 0.843 ± 0.842 | 1.09 ± 0.816 | 1.32 ± 4.14 | -23 ± 76.2 | +3.67·torso_height -1.16·torso_upright +0.298·horizontal_velocity +0.0524·angmomentum -4.23 | 11.24 | 0.084 | overlap:horizontal_velocity;always_true:angmomentum |
| 0-1-1-0 | -0.0531 ± 0.474 | 1.09 ± 0.816 | 1.32 ± 4.14 | -23 ± 76.2 | +2.11·torso_height -1.12·torso_upright +1.04·horizontal_velocity +0.0303·angmomentum -3.41 | 7.75 | 0.038 | overlap:horizontal_velocity;always_true:angmomentum |
| 1-0-0-0 | 0.843 ± 0.842 | -0.778 ± 1.56 | 0.274 ± 1.54 | -23 ± 76.2 | +2.3·torso_height +1.41·torso_upright +0.479·horizontal_velocity -0.0265·angmomentum -0.69 | 7.20 | 0.080 | overlap:horizontal_velocity;always_true:angmomentum |
| 0-0-1-0 | -0.0531 ± 0.474 | -0.778 ± 1.56 | 1.32 ± 4.14 | -23 ± 76.2 | +5.43·torso_height -0.746·torso_upright -0.404·horizontal_velocity +0.0155·angmomentum -4.13 | 4.29 | 0.047 | overlap:horizontal_velocity;always_true:angmomentum |
| 0-0-0-0 | -0.0531 ± 0.474 | -0.778 ± 1.56 | 0.274 ± 1.54 | -23 ± 76.2 | +1.62·torso_height +2.73·torso_upright +0.718·horizontal_velocity -0.0326·angmomentum -2 | 4.04 | 0.046 | overlap:horizontal_velocity;always_true:angmomentum |
| 1-0-1-0 | 0.843 ± 0.842 | -0.778 ± 1.56 | 1.32 ± 4.14 | -23 ± 76.2 | +9.71·torso_height -1.53·torso_upright -0.338·horizontal_velocity +0.016·angmomentum -7.03 | 3.64 | 0.083 | overlap:horizontal_velocity;always_true:angmomentum |
| 2-1-1-1 | 1.47 ± 0.411 | 1.09 ± 0.816 | 1.32 ± 4.14 | 62.1 ± 30.7 | +2.95·torso_height +0.935·torso_upright +0.196·horizontal_velocity +0.0368·angmomentum -1.21 | 3.04 | 0.019 | overlap:horizontal_velocity |
| 0-1-1-1 | -0.0531 ± 0.474 | 1.09 ± 0.816 | 1.32 ± 4.14 | 62.1 ± 30.7 | +1.09·torso_height +2.81·torso_upright -0.649·horizontal_velocity -0.0609·angmomentum +1.1 | 2.97 | 0.014 | overlap:horizontal_velocity |
| 1-0-1-1 | 0.843 ± 0.842 | -0.778 ± 1.56 | 1.32 ± 4.14 | 62.1 ± 30.7 | +11.4·torso_height -1.59·torso_upright -0.348·horizontal_velocity -0.0228·angmomentum -9.17 | 2.93 | 0.031 | overlap:horizontal_velocity |
| 2-0-1-0 | 1.47 ± 0.411 | -0.778 ± 1.56 | 1.32 ± 4.14 | -23 ± 76.2 | +1.75·torso_height -3.21·torso_upright +0.322·horizontal_velocity -0.0412·angmomentum -0.0415 | 2.61 | 0.042 | overlap:horizontal_velocity;always_true:angmomentum |
| 2-1-1-0 | 1.47 ± 0.411 | 1.09 ± 0.816 | 1.32 ± 4.14 | -23 ± 76.2 | +5.69·torso_height +1.02·torso_upright +1.47·horizontal_velocity -0.0599·angmomentum -5.61 | 2.12 | 0.051 | overlap:horizontal_velocity;always_true:angmomentum |
| 0-1-0-1 | -0.0531 ± 0.474 | 1.09 ± 0.816 | 0.274 ± 1.54 | 62.1 ± 30.7 | -1.99·torso_height -0.261·torso_upright +0.82·horizontal_velocity -0.0448·angmomentum +4.33 | 1.87 | 0.013 | overlap:horizontal_velocity |
