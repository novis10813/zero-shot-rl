# LoLA + ANFIS Diagnosis & Remedies

**Question:** Although 4-sensor Cartesian ANFIS spans $\mathbb{R}^{50}$ (T6.3) and `LolaUpdater` already samples perturbations isotropically in $z$-space, why does `LoLA + ANFIS` underperform `LoLA (z)`—and can preconditioning, membership freezing, or decoupled projection close the gap on clean environments?

## Experiments

| Experiment | Status | Document | Notes |
|---|---|---|---|
| Stage A diagnosis & Stage B remedies on clean Walker | Plan only | [lola-anfis-plan.md](lola-anfis-plan.md) | Clean env only; Stage A SVD projection + step telemetry gates Stage B training arms |
