# stand / zft: IF...THEN tables (top rules; the full 36-rule table is in the csv file of the same name)

## stand / zft / ANFIS seed 1000

State set: rollouts under `zft`; latent sources: meta.z#d7cee959, meta.z#fe019bed, meta.z#80b4ced2. Rule strength = softmax(sum log mu / T), T = 2, so every IF is soft and relative to the other rules.
Angle between z computed on these states and the executed latent: 70.8 deg. Table reproduces the model to 7.6e-07. Top 17 rules hold 81% of the importance and 68% of the mean rule strength.

Term quality (min adjacent-center gap / mean sigma; flagged below 0.5): torso_height 1.00, torso_upright 1.57, horizontal_velocity 0.30 (flag), angmomentum 1.59

Average slope of the model output on each sensor (expected non-decreasing from the reward code): torso_height +3.03 (agrees), torso_upright -0.342 (DISAGREES), horizontal_velocity +0.208, angmomentum -0.0181

| rank tuple | IF torso_height | IF torso_upright | IF horizontal_velocity | IF angmomentum | THEN output = ... | importance (deg) | support | flags |
|---|---|---|---|---|---|---|---|---|
| 2-0-0-0 | 1.47 ± 0.411 | -0.778 ± 1.56 | 0.274 ± 1.54 | -23 ± 76.2 | +6.01·torso_height +1.48·torso_upright -0.639·horizontal_velocity -0.0501·angmomentum -2.35 | 2.82 | 0.048 | overlap:horizontal_velocity;always_true:angmomentum |
| 1-1-1-0 | 0.843 ± 0.842 | 1.09 ± 0.816 | 1.32 ± 4.14 | -23 ± 76.2 | +3.67·torso_height -1.16·torso_upright +0.298·horizontal_velocity +0.0524·angmomentum -4.23 | 2.61 | 0.075 | overlap:horizontal_velocity;always_true:angmomentum |
| 1-0-0-0 | 0.843 ± 0.842 | -0.778 ± 1.56 | 0.274 ± 1.54 | -23 ± 76.2 | +2.3·torso_height +1.41·torso_upright +0.479·horizontal_velocity -0.0265·angmomentum -0.69 | 2.14 | 0.063 | overlap:horizontal_velocity;always_true:angmomentum |
| 1-0-1-0 | 0.843 ± 0.842 | -0.778 ± 1.56 | 1.32 ± 4.14 | -23 ± 76.2 | +9.71·torso_height -1.53·torso_upright -0.338·horizontal_velocity +0.016·angmomentum -7.03 | 1.69 | 0.067 | overlap:horizontal_velocity;always_true:angmomentum |
| 0-1-1-0 | -0.0531 ± 0.474 | 1.09 ± 0.816 | 1.32 ± 4.14 | -23 ± 76.2 | +2.11·torso_height -1.12·torso_upright +1.04·horizontal_velocity +0.0303·angmomentum -3.41 | 1.54 | 0.022 | overlap:horizontal_velocity;always_true:angmomentum |
| 2-1-1-0 | 1.47 ± 0.411 | 1.09 ± 0.816 | 1.32 ± 4.14 | -23 ± 76.2 | +5.69·torso_height +1.02·torso_upright +1.47·horizontal_velocity -0.0599·angmomentum -5.61 | 1.29 | 0.059 | overlap:horizontal_velocity;always_true:angmomentum |
| 2-0-2-0 | 1.47 ± 0.411 | -0.778 ± 1.56 | 2.07 ± 0.837 | -23 ± 76.2 | -0.164·torso_height +0.577·torso_upright +1.55·horizontal_velocity -0.0837·angmomentum +0.77 | 1.08 | 0.026 | overlap:horizontal_velocity;always_true:angmomentum |
| 1-1-2-0 | 0.843 ± 0.842 | 1.09 ± 0.816 | 2.07 ± 0.837 | -23 ± 76.2 | +5.27·torso_height -0.635·torso_upright +0.0781·horizontal_velocity -0.0266·angmomentum -2.82 | 0.90 | 0.037 | overlap:horizontal_velocity;always_true:angmomentum |
| 1-0-1-1 | 0.843 ± 0.842 | -0.778 ± 1.56 | 1.32 ± 4.14 | 62.1 ± 30.7 | +11.4·torso_height -1.59·torso_upright -0.348·horizontal_velocity -0.0228·angmomentum -9.17 | 0.83 | 0.026 | overlap:horizontal_velocity |
| 0-1-1-1 | -0.0531 ± 0.474 | 1.09 ± 0.816 | 1.32 ± 4.14 | 62.1 ± 30.7 | +1.09·torso_height +2.81·torso_upright -0.649·horizontal_velocity -0.0609·angmomentum +1.1 | 0.81 | 0.008 | overlap:horizontal_velocity |
| 1-1-0-0 | 0.843 ± 0.842 | 1.09 ± 0.816 | 0.274 ± 1.54 | -23 ± 76.2 | +2.85·torso_height +0.241·torso_upright +1.24·horizontal_velocity -0.0433·angmomentum -2 | 0.78 | 0.070 | overlap:horizontal_velocity;always_true:angmomentum |
| 2-1-0-0 | 1.47 ± 0.411 | 1.09 ± 0.816 | 0.274 ± 1.54 | -23 ± 76.2 | -4.68·torso_height -0.347·torso_upright +0.00976·horizontal_velocity -0.0459·angmomentum +4.72 | 0.67 | 0.055 | overlap:horizontal_velocity;always_true:angmomentum |
| 1-1-2-1 | 0.843 ± 0.842 | 1.09 ± 0.816 | 2.07 ± 0.837 | 62.1 ± 30.7 | +6.4·torso_height -1.18·torso_upright +0.699·horizontal_velocity +0.0318·angmomentum -3.75 | 0.65 | 0.015 | overlap:horizontal_velocity |
| 2-0-1-0 | 1.47 ± 0.411 | -0.778 ± 1.56 | 1.32 ± 4.14 | -23 ± 76.2 | +1.75·torso_height -3.21·torso_upright +0.322·horizontal_velocity -0.0412·angmomentum -0.0415 | 0.64 | 0.051 | overlap:horizontal_velocity;always_true:angmomentum |
| 0-1-0-0 | -0.0531 ± 0.474 | 1.09 ± 0.816 | 0.274 ± 1.54 | -23 ± 76.2 | +2.62·torso_height -2.79·torso_upright +0.0636·horizontal_velocity +0.0202·angmomentum -0.752 | 0.61 | 0.021 | overlap:horizontal_velocity;always_true:angmomentum |
| 0-0-1-0 | -0.0531 ± 0.474 | -0.778 ± 1.56 | 1.32 ± 4.14 | -23 ± 76.2 | +5.43·torso_height -0.746·torso_upright -0.404·horizontal_velocity +0.0155·angmomentum -4.13 | 0.59 | 0.021 | overlap:horizontal_velocity;always_true:angmomentum |
| 0-0-0-0 | -0.0531 ± 0.474 | -0.778 ± 1.56 | 0.274 ± 1.54 | -23 ± 76.2 | +1.62·torso_height +2.73·torso_upright +0.718·horizontal_velocity -0.0326·angmomentum -2 | 0.56 | 0.020 | overlap:horizontal_velocity;always_true:angmomentum |
