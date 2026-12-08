# Latent $z$ Stability

**Question:** On clean environments (`walker`, `quadruped`, `point_mass_maze`), do online-finetuned latents $z$ exhibit higher stability (lower between-$z$ return variance, lower within-$z$ rollout variance, and tighter geometric/semantic consistency) than zero-shot $z_r$ and offline BLS?

**Status:** Stage A complete (Stage B waived).

## Experiments

| Experiment | Status | Document | Notes |
|---|---|---|---|
| Clean-env stability & variance decomposition (Plan) | Complete (Stage B waived) | [stability-plan.md](stability-plan.md) | 3 clean domains; separates data-seed, finetune-seed, and eval-seed variance; Soft FB kept as backbone-level reference |
| Stage A stability results & variance decomposition | Stage A complete (Stage B waived) | [stability-report.md](stability-report.md) | 1,080 latents / 21,600 episodes on `idlab1` GPU0; online finetuning lifts CVaR-20% and cuts $\hat{\sigma}_e$, while `ANFIS (sep-CMA-ES)` uniquely preserves geometric/semantic consistency ($\overline{\cos} = 0.800 / 0.920 / 0.617$) |
