# run / zft: IF...THEN tables (top rules; the full 36-rule table is in the csv file of the same name)

## run / zft / ANFIS seed 1000

State set: rollouts under `zft`; latent sources: meta.z#43a69cf1, meta.z#4d3c9a01, meta.z#9b4a4583. Rule strength = softmax(sum log mu / T), T = 2, so every IF is soft and relative to the other rules.
Angle between z computed on these states and the executed latent: 71.8 deg. Table reproduces the model to 4.2e-07. Top 14 rules hold 80% of the importance and 81% of the mean rule strength.

Term quality (min adjacent-center gap / mean sigma; flagged below 0.5): torso_height 1.19, torso_upright 1.77, horizontal_velocity 1.08, angmomentum 2.04

Average slope of the model output on each sensor (expected non-decreasing from the reward code): torso_height +2.77 (agrees), torso_upright -0.0543 (DISAGREES), horizontal_velocity +0.217 (agrees), angmomentum -0.000594

| rank tuple | IF torso_height | IF torso_upright | IF horizontal_velocity | IF angmomentum | THEN output = ... | importance (deg) | support | flags |
|---|---|---|---|---|---|---|---|---|
| 1-1-1-1 | 1.21 ± 0.834 | 0.882 ± 2.01 | 0.951 ± 0.869 | 31.2 ± 33.6 | +4.27·torso_height +2.76·torso_upright +0.183·horizontal_velocity -0.147·angmomentum -3.66 | 6.49 | 0.086 | always_true:torso_upright |
| 0-1-1-0 | 0.478 ± 0.402 | 0.882 ± 2.01 | 0.951 ± 0.869 | -83.1 ± 78.4 | -1.22·torso_height +0.339·torso_upright +0.25·horizontal_velocity -0.0223·angmomentum -1.39 | 3.96 | 0.051 | always_true:torso_upright;always_true:angmomentum |
| 1-1-2-1 | 1.21 ± 0.834 | 0.882 ± 2.01 | 2.82 ± 2.59 | 31.2 ± 33.6 | +6.47·torso_height +0.872·torso_upright +0.364·horizontal_velocity +0.00174·angmomentum -7.23 | 3.48 | 0.109 | always_true:torso_upright |
| 0-1-2-0 | 0.478 ± 0.402 | 0.882 ± 2.01 | 2.82 ± 2.59 | -83.1 ± 78.4 | +3.01·torso_height +1.32·torso_upright +0.523·horizontal_velocity +0.0484·angmomentum -3.11 | 3.09 | 0.064 | always_true:torso_upright;always_true:angmomentum |
| 1-1-0-1 | 1.21 ± 0.834 | 0.882 ± 2.01 | -2.04 ± 2.15 | 31.2 ± 33.6 | +6.62·torso_height -0.206·torso_upright -0.658·horizontal_velocity -0.012·angmomentum -5.18 | 2.96 | 0.059 | always_true:torso_upright |
| 1-1-0-0 | 1.21 ± 0.834 | 0.882 ± 2.01 | -2.04 ± 2.15 | -83.1 ± 78.4 | +2.45·torso_height -2.92·torso_upright +0.243·horizontal_velocity +0.0447·angmomentum -2.35 | 2.80 | 0.053 | always_true:torso_upright;always_true:angmomentum |
| 1-1-2-0 | 1.21 ± 0.834 | 0.882 ± 2.01 | 2.82 ± 2.59 | -83.1 ± 78.4 | +3.6·torso_height -1.57·torso_upright +0.762·horizontal_velocity +0.00169·angmomentum -2.8 | 2.28 | 0.097 | always_true:torso_upright;always_true:angmomentum |
| 1-1-1-0 | 1.21 ± 0.834 | 0.882 ± 2.01 | 0.951 ± 0.869 | -83.1 ± 78.4 | +2.91·torso_height -1.64·torso_upright -0.971·horizontal_velocity +0.0395·angmomentum -0.535 | 2.14 | 0.077 | always_true:torso_upright;always_true:angmomentum |
| 1-0-2-0 | 1.21 ± 0.834 | -1.74 ± 0.949 | 2.82 ± 2.59 | -83.1 ± 78.4 | +1.34·torso_height -1.28·torso_upright +0.229·horizontal_velocity -0.0663·angmomentum +1.35 | 2.12 | 0.021 | always_true:angmomentum |
| 0-1-0-1 | 0.478 ± 0.402 | 0.882 ± 2.01 | -2.04 ± 2.15 | 31.2 ± 33.6 | +5.25·torso_height +0.72·torso_upright +0.713·horizontal_velocity +0.0596·angmomentum -4.73 | 1.98 | 0.041 | always_true:torso_upright |
| 0-1-0-0 | 0.478 ± 0.402 | 0.882 ± 2.01 | -2.04 ± 2.15 | -83.1 ± 78.4 | -5.22·torso_height -1.95·torso_upright +0.339·horizontal_velocity +0.0391·angmomentum +4.23 | 1.76 | 0.037 | always_true:torso_upright;always_true:angmomentum |
| 0-1-2-1 | 0.478 ± 0.402 | 0.882 ± 2.01 | 2.82 ± 2.59 | 31.2 ± 33.6 | +0.917·torso_height +0.761·torso_upright -0.689·horizontal_velocity -0.0121·angmomentum +0.403 | 1.74 | 0.072 | always_true:torso_upright |
| 0-0-2-0 | 0.478 ± 0.402 | -1.74 ± 0.949 | 2.82 ± 2.59 | -83.1 ± 78.4 | +3.24·torso_height +0.909·torso_upright +0.699·horizontal_velocity -0.0127·angmomentum -0.481 | 1.74 | 0.016 | always_true:angmomentum |
| 1-0-2-1 | 1.21 ± 0.834 | -1.74 ± 0.949 | 2.82 ± 2.59 | 31.2 ± 33.6 | +3.57·torso_height +0.75·torso_upright +1.56·horizontal_velocity +0.0143·angmomentum -2.85 | 1.74 | 0.023 |  |
