# Post-Hoc ANFIS Policy-Gap Explanation and Return Landscapes

**Question:** Can existing frozen FB and Soft FB baseline latents be projected post-hoc onto a shared Takagi-Sugeno ANFIS basis, with zero baseline retraining, to explain why policies differ in return and stability (including why `ANFIS` trails `LoLA` and `ReLA`), causally verify those explanations via top-$k$ rule transplant, and compare methods on 2D return landscapes?

## Experiments

| Experiment | Status | Document | Notes |
|---|---|---|---|
| Stage A: Post-hoc ANFIS projection, policy-gap attribution and rule transplant, and 2D return landscapes (Walker, 9 methods, 10 seeds) | Complete (Stage B held: RQ2B 0/4 passing) | [stage-a-report.md](stage-a-report.md) (plan: [stage-a-plan.md](stage-a-plan.md)) | Offline baselines (`Frozen FB`, `Soft FB`, `BLS`) and `ANFIS` beat the random-$z$ null on 4/4 tasks at $\rho_{\text{task}}$ (retention 0.86 to 1.39; `BLS` confirmed on `stand` 1.02, `walk` 1.19, `run` 1.39, inconclusive on `flip` 0.89; `Soft FB` confirmed on `walk` 1.07, `run` 1.00, inconclusive on `stand` 0.92, `flip` 0.86), while direct-$z$ methods (`LoLA`, `ReLA`, `CMA-ES`) fail (retention 0.43 to 0.85). RQ2A: 10/10 significant gaps are `basis_norm_limit` even in learned-MF bases. RQ2B: 0/4 tasks pass (falsified). Outputs in `artifacts/posthoc-anfis-projection/stage-a-s2/`. |
| Task 2.1: Second-domain post-hoc projection, basis-norm attribution, and View B physical gradients (Quadruped, 9 methods, 10 seeds; RQ2B and View A skipped) | Planned (nothing launched) | [task-2-1-plan.md](task-2-1-plan.md) | Pre-registration anchored to Stage A and `stage_a_s2_merged` (`quadruped`: `stand`, `jump`, `roll`, `roll_fast`). 12,800 inference episodes on `idlab1` GPU0 (`artifacts/posthoc-anfis-projection/quadruped/`). |
