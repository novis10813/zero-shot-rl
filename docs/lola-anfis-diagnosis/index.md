# LoLA + ANFIS Diagnosis & Remedies

**Question:** Although 4-sensor Cartesian ANFIS spans $\mathbb{R}^{50}$ (T6.3) and `LolaUpdater` already samples perturbations isotropically in $z$-space, why does `LoLA + ANFIS` underperform `LoLA (z)`—and can preconditioning, membership freezing, or decoupled projection close the gap on clean environments?

**Status:** Archived and excluded from the paper (legacy unconstrained 3,2,3,2). The reports are kept as a record and are not refreshed on the `constrained_bounded` checkpoints.

## Experiments

| Experiment | Status | Document | Notes |
|---|---|---|---|
| Stage A diagnosis & Stage B remedies (plan) | Approved | [lola-anfis-plan.md](lola-anfis-plan.md) | Clean Walker; A0–A3 causal diagnosis gates Stage B remedies |
| Stage A diagnosis results (A0–A3) | Complete (Gate passed) | [stage-a-report.md](stage-a-report.md) | Tangent $\kappa = 1{,}424\text{--}1{,}840$; $k=10$ loses 81–100% gain; `tangent_align` drops 3×; $\theta^*$-init collapses |
| Stage B remedies & Pareto frontier (10 seeds) | Complete | [stage-b-report.md](stage-b-report.md) | `T2 (λ=1e-4)` recovers 86.0% of held-out `Final` gap (`Drop = 4.2` pts), partial on `Best` (39.3%), revealing a sharp return-vs.-interpretability Pareto frontier ($R^2: 0.649 \to 0.039$, $\|\theta\|_{\text{fixed}}: 74.5 \to 1{,}781$) |
