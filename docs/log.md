# Experiment Log

Chronological log of experiments, proposals, and milestones for `zero-shot-rl`.

## 2026-12-07

- Switched experiment documentation and reporting to `docs/` with MkDocs (`mkdocs.yml`).
- Froze legacy `tasks/` directories as historical records (no further edits or moves).
- Added `./scripts/verify.sh` and `tests/test_no_pickle.py` for automated linting, unit tests, and checkpoint-safety enforcement.

## 2026-12-08

- Drafted three clean-environment pre-registration proposals: `docs/latent-z-stability/stability-plan.md`, `docs/anfis-semantic-viz/viz-plan.md`, and `docs/lola-anfis-diagnosis/lola-anfis-plan.md`.
- Completed Stage A of `latent-z-stability` across all 3 clean domains (9 arms, 1,080 latents, 21,600 episodes on `idlab1` GPU0; commits `c20c748`, `fbe8abf`, `f6d4e8e`) and published `docs/latent-z-stability/stability-report.md`. Online finetuning lifts CVaR-20% and reduces within-$z$ rollout noise $\hat{\sigma}_e$, but direct-$z$ search increases between-$z$ variance $\hat{\sigma}_z$ and geometric/semantic dispersion, whereas `ANFIS (sep-CMA-ES)` confirms the secondary consistency check ($\overline{\cos} = 0.800 / 0.920 / 0.617$). Waived Stage B (user approved Option A) because `Frozen FB (z_r)` had $\hat{\sigma}_z < 30$ on 11/12 tasks (walker domain mean `11.85`).

## 2026-12-09

- (Superseded by the next bullet.) Revised the `anfis-semantic-viz` pre-registration (`docs/anfis-semantic-viz/viz-plan.md`): the question is now rule-level causal attribution (switch rules back to warm-start values, removal and restoration, against random rule sets), with visualization as the supporting half. Old T6.2/T6.3 plots are identified as M plots; hypotheses H1–H4 are tied to concrete tests and H5 (policy sees only the span of $B$) is added. Added a Step 0 z-space gate, angle-based rule importance plus support, agreement metrics, three-level decision criteria, and a budget (about 90k episodes in two tiers). Plan only: nothing launched, run set awaits approval; warm-start models must be regenerated (not saved by T6.5).
- Re-revised the same plan the same day: the first revision over-weighted causal attribution (switch-back and significance tests) and the previous bullet is superseded. `viz-plan.md` is back to the visualization goal: post-hoc, descriptive views of existing T6.5 checkpoints (no training, no return comparison, no ablation), a CPU-only analysis plus a 160-episode inference-only rollout set that awaits approval. Nothing launched.
- Decided for `anfis-semantic-viz`: no separation rule is pre-registered; all cross-task vs cross-seed numbers (Δ view and raw view) are reported and the user judges by eye. Accepted the `torso_upright` cutoffs (0.7, 0) and the two-largest-H-pairs rule. The rollout set still awaits approval.
- Completed `anfis-semantic-viz` (Walker, one ANFIS seed per task, seed 1000): rollout-only data (no RND), 160 inference episodes on 2 latents (`z_r`, `z_ft`), `IF…THEN` tables with leave-one-rule-out importance, ALE/ICE/H views and rule-activation timelines; report in `docs/anfis-semantic-viz/report.md`. Scope narrowed by the user to one seed per task; $\Delta r_\phi$, visible fraction and cross-seed agreement dropped. Outputs regenerate byte-identically with `zero_shot_rl.analysis.anfis_semantic_viz.run_all --check`.

## 2026-12-10

- Restructure step 1 (branch `restructure`, pre-change state tagged `archive/pre-restructure`): kept FB / soft FB, ANFIS, BLS, and LoLA, ReLA, CEM, CMA-ES, OpTI-BFM, OpTI-BFM-TS. Removed the other baselines (CFB, SF, CQL, SAC, TD3, ReBRAC, GCIQL, CQL-ExORL), REINFORCE (default `algo` of `finetune anfis_z` is now `lola`), FB-AA, value correction, shift detectors, D4RL, jaco, and the frozen `tasks/` directories. Configs that tests and analysis read moved to `configs/adapt/`, `configs/latent-z-stability/manifests/` and `configs/zdict-rank/`.
- Restructure step 2: moved `agents/`, `rewards/`, `custom_dmc_tasks/` and `analysis/` into the `zero_shot_rl` package (`zero_shot_rl/agents`, `zero_shot_rl/envs/rewards`, `zero_shot_rl/envs/dmc_tasks`, `zero_shot_rl/analysis`) and renamed `zero_shot_rl/env` to `zero_shot_rl/envs`. The project is now an installed package (`uv sync`), so `PYTHONPATH=.` is no longer needed. `load_agent` maps the `agents.` class paths of older checkpoints. FB training checkpoints now go to `artifacts/saved_models/<algo>/`. Dropped unused dependencies (chardet, gymnasium, google-cloud-storage, h5py, POT, rliable, scikit-learn, tabulate) and `requirements.txt`.
