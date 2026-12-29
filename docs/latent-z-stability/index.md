# Latent $z$ Stability

**Question:** On clean environments (`walker`, `quadruped`, `point_mass_maze`), do online-finetuned latents $z$ exhibit higher stability (lower between-$z$ return variance, lower within-$z$ rollout variance, and tighter geometric/semantic consistency) than zero-shot $z_r$ and offline BLS?

**Status:** Stage A complete (Stage B waived).

## Experiments

| Experiment | Status | Document | Notes |
|---|---|---|---|
| Clean-env stability & variance decomposition (Plan) | Complete (Stage B waived) | [stability-plan.md](stability-plan.md) | 3 clean domains; separates data-seed, finetune-seed, and eval-seed variance; Soft FB kept as backbone-level reference |
| Stage A stability results & variance decomposition | Stage A complete (Stage B waived) | [stability-report.md](stability-report.md) | 1,080 latents / 21,600 episodes on `idlab1` GPU0; `CMA-ES (z)`, `LoLA (z)` and `ANFIS (sep-CMA-ES)` lift CVaR-20% on all 3 domains, `ReLA (z)` at its 800k final checkpoints falls below `Frozen FB (z_r)` on `quadruped` and `point_mass_maze`, `constrained_bounded` ANFIS has higher implied-$r$ corr than direct-$z$ search on all 3 domains ($0.698 / 0.917 / 0.528$) and also beats it on $\hat{\sigma}_z$ and $\overline{\cos}$ on `quadruped` but only partially confirms the secondary check, and $z_r$-initialized `OpTI-BFM` achieves tight consistency ($\overline{\cos} = 0.990\text{–}1.000$) and lowest $\hat{\sigma}_z$ on `walker` (3.5 for UCB) |
