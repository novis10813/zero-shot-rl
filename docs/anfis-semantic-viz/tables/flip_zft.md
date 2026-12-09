# flip / zft: IF...THEN tables (top rules; the full 36-rule table is in the csv file of the same name)

## flip / zft / ANFIS seed 1000

State set: rollouts under `zft`; latent sources: meta.z#1c25f55e, meta.z#b5070cc0, meta.z#cf8ab9cb. Rule strength = softmax(sum log mu / T), T = 2, so every IF is soft and relative to the other rules.
Angle between z computed on these states and the executed latent: 72.4 deg. Table reproduces the model to 4.9e-07. Top 9 rules hold 81% of the importance and 80% of the mean rule strength.

Term quality (min adjacent-center gap / mean sigma; flagged below 0.5): torso_height 1.80, torso_upright 0.67, horizontal_velocity 1.85, angmomentum 17.61

Average slope of the model output on each sensor (expected non-decreasing from the reward code): torso_height +3.04 (agrees), torso_upright -0.503 (DISAGREES), horizontal_velocity -0.138, angmomentum +0.00168 (agrees)

| rank tuple | IF torso_height | IF torso_upright | IF horizontal_velocity | IF angmomentum | THEN output = ... | importance (deg) | support | flags |
|---|---|---|---|---|---|---|---|---|
| 2-0-2-1 | 1.73 ± 0.88 | -1.36 ± 2.16 | 3.76 ± 1.56 | 78.4 ± 9.93 | +0.331·torso_height -1.05·torso_upright +1.16·horizontal_velocity +0.0344·angmomentum +0.146 | 8.90 | 0.106 | always_true:torso_upright |
| 1-0-2-1 | 0.642 ± 0.331 | -1.36 ± 2.16 | 3.76 ± 1.56 | 78.4 ± 9.93 | +0.39·torso_height -1.32·torso_upright -0.674·horizontal_velocity +0.08·angmomentum -1.47 | 6.93 | 0.073 | always_true:torso_upright |
| 2-0-1-1 | 1.73 ± 0.88 | -1.36 ± 2.16 | 0.194 ± 0.961 | 78.4 ± 9.93 | +8.72·torso_height -2.88·torso_upright +0.133·horizontal_velocity +0.0363·angmomentum -5.27 | 5.84 | 0.116 | always_true:torso_upright |
| 1-1-1-1 | 0.642 ± 0.331 | -0.121 ± 1.54 | 0.194 ± 0.961 | 78.4 ± 9.93 | +5.54·torso_height +1.13·torso_upright +0.251·horizontal_velocity -0.0629·angmomentum -4.47 | 4.71 | 0.095 |  |
| 0-1-1-1 | -0.134 ± 0.466 | -0.121 ± 1.54 | 0.194 ± 0.961 | 78.4 ± 9.93 | +1.38·torso_height +4.53·torso_upright +0.0769·horizontal_velocity +0.0991·angmomentum -1.82 | 4.30 | 0.038 |  |
| 2-1-1-1 | 1.73 ± 0.88 | -0.121 ± 1.54 | 0.194 ± 0.961 | 78.4 ± 9.93 | +2.49·torso_height -1.85·torso_upright +0.656·horizontal_velocity +0.032·angmomentum -2.83 | 3.84 | 0.135 |  |
| 2-1-2-1 | 1.73 ± 0.88 | -0.121 ± 1.54 | 3.76 ± 1.56 | 78.4 ± 9.93 | +2.87·torso_height +1.4·torso_upright -1.14·horizontal_velocity -0.0118·angmomentum -1.34 | 3.04 | 0.124 |  |
| 1-0-1-1 | 0.642 ± 0.331 | -1.36 ± 2.16 | 0.194 ± 0.961 | 78.4 ± 9.93 | +2.73·torso_height -1.22·torso_upright -0.499·horizontal_velocity -0.0369·angmomentum -1.55 | 2.57 | 0.082 | always_true:torso_upright |
| 0-1-2-1 | -0.134 ± 0.466 | -0.121 ± 1.54 | 3.76 ± 1.56 | 78.4 ± 9.93 | -0.778·torso_height -0.315·torso_upright -0.344·horizontal_velocity -0.0939·angmomentum +0.389 | 1.66 | 0.029 |  |
