# Latent $z$ Stability

**Question:** On clean environments (`walker`, `quadruped`, `point_mass_maze`), do online-finetuned latents $z$ exhibit higher stability (lower between-$z$ return variance, lower within-$z$ rollout variance, and tighter geometric/semantic consistency) than zero-shot $z_r$ and offline BLS?

## Experiments

| Experiment | Status | Document | Notes |
|---|---|---|---|
| Clean-env stability & variance decomposition | Plan only | [stability-plan.md](stability-plan.md) | 3 clean domains; separates data-seed, finetune-seed, and eval-seed variance; Soft FB kept as backbone-level reference |
