# Post-Hoc ANFIS Projection, Instant Switching, and Return Landscapes

**Question:** Can existing frozen FB and Soft FB baseline latents be projected post-hoc onto a shared Takagi-Sugeno ANFIS basis, with zero baseline retraining, so that black-box methods inherit rule interpretability, instant v2/O1 behavior switching, and comparable 2D return-landscape visualizations?

## Experiments

| Experiment | Status | Document | Notes |
|---|---|---|---|
| Stage A: Post-hoc ANFIS projection, switching transfer, and 2D return landscapes (Walker, 9 methods, 10 seeds) | Plan only (nothing launched) | [stage-a-plan.md](stage-a-plan.md) | Uses existing 360 Walker latents from `artifacts/latent-z-stability/stage_a_merged/latents.npz` across 8 standard FB methods plus `Soft FB (z_r)`. Inference only on `idlab1` GPU0. |
