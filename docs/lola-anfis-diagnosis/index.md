# LoLA + ANFIS Diagnosis & Remedies

**Question:** Although 4-sensor Cartesian ANFIS spans $\mathbb{R}^{50}$ (T6.3) and `LolaUpdater` already samples perturbations isotropically in $z$-space, why does `LoLA + ANFIS` underperform `LoLA (z)`—and can preconditioning, membership freezing, or decoupled projection close the gap on clean environments?

## Experiments

| Experiment | Status | Document | Notes |
|---|---|---|---|
| Stage A diagnosis & Stage B remedies (plan) | Approved | [lola-anfis-plan.md](lola-anfis-plan.md) | Clean Walker; A0–A3 causal diagnosis gates Stage B remedies |
| Stage A diagnosis results (A0–A3) | Complete (Gate passed) | [stage-a-report.md](stage-a-report.md) | Tangent $\kappa = 1{,}424\text{--}1{,}840$; $k=10$ loses 81–100% gain; `tangent_align` drops 3×; $\theta^*$-init collapses; Stage B unlocked |
