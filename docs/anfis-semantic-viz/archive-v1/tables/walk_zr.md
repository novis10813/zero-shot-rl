# walk / zr: IF...THEN tables (top rules; the full 36-rule table is in the csv file of the same name)

## walk / zr / ANFIS seed 1000

State set: rollouts under `zr`; latent sources: meta.z_r#e47bb3fc. Rule strength = softmax(sum log mu / T), T = 2, so every IF is soft and relative to the other rules.
Angle between z computed on these states and the executed latent: 66.6 deg. Table reproduces the model to 2.1e-06. Top 3 rules hold 87% of the importance and 69% of the mean rule strength.

Term quality (min adjacent-center gap / mean sigma; flagged below 0.5): torso_height 0.49 (flag), torso_upright 0.49 (flag), horizontal_velocity 0.09 (flag), angmomentum 5.30

Average slope of the model output on each sensor (expected non-decreasing from the reward code): torso_height +5.1 (agrees), torso_upright +0.571 (agrees), horizontal_velocity -0.0898 (DISAGREES), angmomentum -0.0109

| rank tuple | IF torso_height | IF torso_upright | IF horizontal_velocity | IF angmomentum | THEN output = ... | importance (deg) | support | flags |
|---|---|---|---|---|---|---|---|---|
| 1-1-2-0 | 1.18 ± 0.734 | 0.659 ± 1.22 | 1.36 ± 1.09 | -25.5 ± 33.8 | +8.21·torso_height +0.245·torso_upright +0.722·horizontal_velocity +0.0155·angmomentum -4.66 | 64.91 | 0.339 | overlap:torso_height;overlap:torso_upright;overlap:horizontal_velocity |
| 1-1-1-0 | 1.18 ± 0.734 | 0.659 ± 1.22 | 1.28 ± 0.58 | -25.5 ± 33.8 | +2.29·torso_height +0.593·torso_upright -1.7·horizontal_velocity +8.38e-05·angmomentum -1.21 | 15.23 | 0.182 | overlap:torso_height;overlap:torso_upright;overlap:horizontal_velocity |
| 1-0-2-0 | 1.18 ± 0.734 | 0.259 ± 0.407 | 1.36 ± 1.09 | -25.5 ± 33.8 | +6.63·torso_height +1.9·torso_upright -0.787·horizontal_velocity -0.0867·angmomentum -4.58 | 9.74 | 0.170 | overlap:torso_height;overlap:torso_upright;overlap:horizontal_velocity |
