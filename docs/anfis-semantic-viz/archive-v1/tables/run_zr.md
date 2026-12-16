# run / zr: IF...THEN tables (top rules; the full 36-rule table is in the csv file of the same name)

## run / zr / ANFIS seed 1000

State set: rollouts under `zr`; latent sources: meta.z_r#c6852c5b. Rule strength = softmax(sum log mu / T), T = 2, so every IF is soft and relative to the other rules.
Angle between z computed on these states and the executed latent: 70.6 deg. Table reproduces the model to 3.9e-07. Top 14 rules hold 80% of the importance and 66% of the mean rule strength.

Term quality (min adjacent-center gap / mean sigma; flagged below 0.5): torso_height 1.19, torso_upright 1.77, horizontal_velocity 1.08, angmomentum 2.04

Average slope of the model output on each sensor (expected non-decreasing from the reward code): torso_height +2.34 (agrees), torso_upright -0.0929 (DISAGREES), horizontal_velocity +0.185 (agrees), angmomentum -0.00233

| rank tuple | IF torso_height | IF torso_upright | IF horizontal_velocity | IF angmomentum | THEN output = ... | importance (deg) | support | flags |
|---|---|---|---|---|---|---|---|---|
| 0-1-1-0 | 0.478 ± 0.402 | 0.882 ± 2.01 | 0.951 ± 0.869 | -83.1 ± 78.4 | -1.22·torso_height +0.339·torso_upright +0.25·horizontal_velocity -0.0223·angmomentum -1.39 | 10.13 | 0.053 | always_true:torso_upright;always_true:angmomentum |
| 1-1-2-1 | 1.21 ± 0.834 | 0.882 ± 2.01 | 2.82 ± 2.59 | 31.2 ± 33.6 | +6.47·torso_height +0.872·torso_upright +0.364·horizontal_velocity +0.00174·angmomentum -7.23 | 9.24 | 0.093 | always_true:torso_upright |
| 1-1-1-1 | 1.21 ± 0.834 | 0.882 ± 2.01 | 0.951 ± 0.869 | 31.2 ± 33.6 | +4.27·torso_height +2.76·torso_upright +0.183·horizontal_velocity -0.147·angmomentum -3.66 | 7.84 | 0.070 | always_true:torso_upright |
| 1-1-2-0 | 1.21 ± 0.834 | 0.882 ± 2.01 | 2.82 ± 2.59 | -83.1 ± 78.4 | +3.6·torso_height -1.57·torso_upright +0.762·horizontal_velocity +0.00169·angmomentum -2.8 | 7.09 | 0.083 | always_true:torso_upright;always_true:angmomentum |
| 1-0-2-0 | 1.21 ± 0.834 | -1.74 ± 0.949 | 2.82 ± 2.59 | -83.1 ± 78.4 | +1.34·torso_height -1.28·torso_upright +0.229·horizontal_velocity -0.0663·angmomentum +1.35 | 6.82 | 0.024 | always_true:angmomentum |
| 1-1-0-1 | 1.21 ± 0.834 | 0.882 ± 2.01 | -2.04 ± 2.15 | 31.2 ± 33.6 | +6.62·torso_height -0.206·torso_upright -0.658·horizontal_velocity -0.012·angmomentum -5.18 | 6.40 | 0.051 | always_true:torso_upright |
| 0-1-0-0 | 0.478 ± 0.402 | 0.882 ± 2.01 | -2.04 ± 2.15 | -83.1 ± 78.4 | -5.22·torso_height -1.95·torso_upright +0.339·horizontal_velocity +0.0391·angmomentum +4.23 | 5.03 | 0.039 | always_true:torso_upright;always_true:angmomentum |
| 1-0-1-1 | 1.21 ± 0.834 | -1.74 ± 0.949 | 0.951 ± 0.869 | 31.2 ± 33.6 | +2.55·torso_height -0.513·torso_upright +0.279·horizontal_velocity -0.00946·angmomentum -3.74 | 4.91 | 0.023 |  |
| 0-0-2-0 | 0.478 ± 0.402 | -1.74 ± 0.949 | 2.82 ± 2.59 | -83.1 ± 78.4 | +3.24·torso_height +0.909·torso_upright +0.699·horizontal_velocity -0.0127·angmomentum -0.481 | 4.63 | 0.024 | always_true:angmomentum |
| 1-1-0-0 | 1.21 ± 0.834 | 0.882 ± 2.01 | -2.04 ± 2.15 | -83.1 ± 78.4 | +2.45·torso_height -2.92·torso_upright +0.243·horizontal_velocity +0.0447·angmomentum -2.35 | 4.41 | 0.045 | always_true:torso_upright;always_true:angmomentum |
| 0-1-2-0 | 0.478 ± 0.402 | 0.882 ± 2.01 | 2.82 ± 2.59 | -83.1 ± 78.4 | +3.01·torso_height +1.32·torso_upright +0.523·horizontal_velocity +0.0484·angmomentum -3.11 | 4.36 | 0.066 | always_true:torso_upright;always_true:angmomentum |
| 1-0-2-1 | 1.21 ± 0.834 | -1.74 ± 0.949 | 2.82 ± 2.59 | 31.2 ± 33.6 | +3.57·torso_height +0.75·torso_upright +1.56·horizontal_velocity +0.0143·angmomentum -2.85 | 4.05 | 0.027 |  |
| 0-1-0-1 | 0.478 ± 0.402 | 0.882 ± 2.01 | -2.04 ± 2.15 | 31.2 ± 33.6 | +5.25·torso_height +0.72·torso_upright +0.713·horizontal_velocity +0.0596·angmomentum -4.73 | 3.79 | 0.044 | always_true:torso_upright |
| 0-0-0-0 | 0.478 ± 0.402 | -1.74 ± 0.949 | -2.04 ± 2.15 | -83.1 ± 78.4 | +0.536·torso_height -0.728·torso_upright -0.637·horizontal_velocity -0.0131·angmomentum -2.02 | 3.75 | 0.018 | always_true:angmomentum |
