# Post-Hoc ANFIS Policy-Gap Explanation and Return Landscapes

**Question:** Can existing frozen FB and Soft FB baseline latents be projected post-hoc onto a shared Takagi-Sugeno ANFIS basis, with zero baseline retraining, to explain why policies differ in return and stability (including why `ANFIS` trails `LoLA` and `ReLA`), causally verify those explanations via top-$k$ rule transplant, and compare methods on 2D return landscapes?

## Experiments

| Experiment | Status | Document | Notes |
|---|---|---|---|
| Stage A: Post-hoc ANFIS projection, policy-gap attribution and rule transplant, and 2D return landscapes (Walker, 9 methods, 10 seeds) | Plan only (nothing launched) | [stage-a-plan.md](stage-a-plan.md) | Uses existing 360 Walker latents from `artifacts/latent-z-stability/stage_a_merged/latents.npz` across 8 standard FB methods plus `Soft FB (z_r)`. Inference only on `idlab1` GPU0. |
