# flip / zr: IF...THEN tables (top rules; the full 36-rule table is in the csv file of the same name)

## flip / zr / ANFIS seed 1000

State set: rollouts under `zr`; latent sources: meta.z_r#c9dfb072. Rule strength = softmax(sum log mu / T), T = 2, so every IF is soft and relative to the other rules.
Angle between z computed on these states and the executed latent: 72.5 deg. Table reproduces the model to 5.6e-07. Top 11 rules hold 81% of the importance and 79% of the mean rule strength.

Term quality (min adjacent-center gap / mean sigma; flagged below 0.5): torso_height 1.80, torso_upright 0.67, horizontal_velocity 1.85, angmomentum 17.61

Average slope of the model output on each sensor (expected non-decreasing from the reward code): torso_height +2.62 (agrees), torso_upright -0.423 (DISAGREES), horizontal_velocity +0.0752, angmomentum -0.00414 (DISAGREES)

| rank tuple | IF torso_height | IF torso_upright | IF horizontal_velocity | IF angmomentum | THEN output = ... | importance (deg) | support | flags |
|---|---|---|---|---|---|---|---|---|
| 2-0-1-1 | 1.73 ± 0.88 | -1.36 ± 2.16 | 0.194 ± 0.961 | 78.4 ± 9.93 | +8.72·torso_height -2.88·torso_upright +0.133·horizontal_velocity +0.0363·angmomentum -5.27 | 25.75 | 0.112 | always_true:torso_upright |
| 0-1-1-1 | -0.134 ± 0.466 | -0.121 ± 1.54 | 0.194 ± 0.961 | 78.4 ± 9.93 | +1.38·torso_height +4.53·torso_upright +0.0769·horizontal_velocity +0.0991·angmomentum -1.82 | 15.14 | 0.063 |  |
| 1-1-1-1 | 0.642 ± 0.331 | -0.121 ± 1.54 | 0.194 ± 0.961 | 78.4 ± 9.93 | +5.54·torso_height +1.13·torso_upright +0.251·horizontal_velocity -0.0629·angmomentum -4.47 | 13.33 | 0.112 |  |
| 2-0-2-1 | 1.73 ± 0.88 | -1.36 ± 2.16 | 3.76 ± 1.56 | 78.4 ± 9.93 | +0.331·torso_height -1.05·torso_upright +1.16·horizontal_velocity +0.0344·angmomentum +0.146 | 7.69 | 0.055 | always_true:torso_upright |
| 2-1-1-1 | 1.73 ± 0.88 | -0.121 ± 1.54 | 0.194 ± 0.961 | 78.4 ± 9.93 | +2.49·torso_height -1.85·torso_upright +0.656·horizontal_velocity +0.032·angmomentum -2.83 | 7.24 | 0.124 |  |
| 1-0-2-1 | 0.642 ± 0.331 | -1.36 ± 2.16 | 3.76 ± 1.56 | 78.4 ± 9.93 | +0.39·torso_height -1.32·torso_upright -0.674·horizontal_velocity +0.08·angmomentum -1.47 | 5.95 | 0.050 | always_true:torso_upright |
| 2-1-2-1 | 1.73 ± 0.88 | -0.121 ± 1.54 | 3.76 ± 1.56 | 78.4 ± 9.93 | +2.87·torso_height +1.4·torso_upright -1.14·horizontal_velocity -0.0118·angmomentum -1.34 | 4.94 | 0.061 |  |
| 0-0-1-1 | -0.134 ± 0.466 | -1.36 ± 2.16 | 0.194 ± 0.961 | 78.4 ± 9.93 | -2.49·torso_height +0.193·torso_upright +0.484·horizontal_velocity -0.008·angmomentum +2.03 | 3.85 | 0.061 | always_true:torso_upright |
| 1-0-1-1 | 0.642 ± 0.331 | -1.36 ± 2.16 | 0.194 ± 0.961 | 78.4 ± 9.93 | +2.73·torso_height -1.22·torso_upright -0.499·horizontal_velocity -0.0369·angmomentum -1.55 | 3.45 | 0.104 | always_true:torso_upright |
| 0-1-2-1 | -0.134 ± 0.466 | -0.121 ± 1.54 | 3.76 ± 1.56 | 78.4 ± 9.93 | -0.778·torso_height -0.315·torso_upright -0.344·horizontal_velocity -0.0939·angmomentum +0.389 | 3.30 | 0.029 |  |
| 1-1-0-1 | 0.642 ± 0.331 | -0.121 ± 1.54 | -1.12 ± 0.457 | 78.4 ± 9.93 | +0.121·torso_height -1.72·torso_upright +1.67·horizontal_velocity -0.0212·angmomentum -1.8 | 3.16 | 0.017 |  |
