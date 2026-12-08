# Experiment Log

Chronological log of experiments, proposals, and milestones for `zero-shot-rl`.

## 2026-12-07

- Switched experiment documentation and reporting to `docs/` with MkDocs (`mkdocs.yml`).
- Froze legacy `tasks/` directories as historical records (no further edits or moves).
- Added `./scripts/verify.sh` and `tests/test_no_pickle.py` for automated linting, unit tests, and checkpoint-safety enforcement.

## 2026-12-08

- Drafted three clean-environment pre-registration proposals: `docs/latent-z-stability/stability-plan.md`, `docs/anfis-semantic-viz/viz-plan.md`, and `docs/lola-anfis-diagnosis/lola-anfis-plan.md`.
- Completed Stage A of `latent-z-stability` across all 3 clean domains (9 arms, 1,080 latents, 21,600 episodes on `idlab1` GPU0; commits `c20c748`, `fbe8abf`, `f6d4e8e`) and published `docs/latent-z-stability/stability-report.md`. Online finetuning lifts CVaR-20% and reduces within-$z$ rollout noise $\hat{\sigma}_e$, but direct-$z$ search increases between-$z$ variance $\hat{\sigma}_z$ and geometric/semantic dispersion, whereas `ANFIS (sep-CMA-ES)` confirms the secondary consistency check ($\overline{\cos} = 0.800 / 0.920 / 0.617$). Waived Stage B (user approved Option A) because `Frozen FB (z_r)` had $\hat{\sigma}_z < 30$ on 11/12 tasks (walker domain mean `11.85`).
