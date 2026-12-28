# ANFIS Semantic-Dynamical Dictionary and Free Fuzzy Successor Features

**Question:** Can the ANFIS reward on a frozen FB model be read as exact physical `IF-THEN` rules and edited at runtime (channel-level and rule-level) across seeds and domains?

Both reports were refreshed on 2026-12-28 with `constrained_bounded` checkpoints (3 terms per sensor).

## Experiments

| Experiment | Status | Document | Notes |
|---|---|---|---|
| Priority 1: multi-seed and cross-domain `IF-THEN` rule tables (1.1), O1 rule-to-edit alignment (1.2), 10-seed editing and `point_mass_maze` (1.3), channel vs. rule selection criterion (1.4) | Complete (1.1 confirmed, 1.2 partial, 1.3 confirmed 1/4 Walker and 0/3 Maze, 1.4 falsified) | [p1-explainability-editing-report.md](p1-explainability-editing-report.md), plan: [p1-explainability-editing-plan.md](p1-explainability-editing-plan.md) | Clean `walker` (40 checkpoints, 81 rules) and 2-sensor `point_mass_maze` (30 checkpoints, 9 rules), inference only. Reconstruction error at most $3.7\times 10^{-6}$. Walker `rule_zero` beats the random mask and keeps posture only on `stand` (9/10). `walk` (9/10) and `run` (7/10) fail the posture gate, `flip` wins 6/10. Pooled $\rho = -0.007$ and $0.416$ in Task 1.4. |
| v2 + O1: instant behavior switching (channel-level 1A/1C and rule-level O1) and free total and per-sensor Q (2A, 2B), 1B optional | Complete (2A gate failed, Stage B held, O1 `direction_confirmed` false) | [report.md](report.md), plans: [viz-plan.md](viz-plan.md) and [o1-rule-switching-plan.md](o1-rule-switching-plan.md) | Walker `stand, walk, run, flip`, one best seed per task, inference only. `rule_zero` nearly stops `run` (1.77 to 0.02 m/s) and crouches `stand`, ties `channel_zero` on `walk`, and is partial on `flip`. `rule_neg` falls on 3 of 4 tasks. Both levers about 0.026 ms on CUDA. 2B decomposition error 5.7e-14 (pass), no task reaches 2A $\rho \ge 0.60$ (fail). Outputs in `artifacts/anfis-semantic-viz/v2-constrained-t3/` and `v2-o1-constrained-t3/`. |
| v1: rule visualization (seed 1000) | Archived (superseded by the v2 plan) | [archive-v1/report-v1.md](archive-v1/report-v1.md), [archive-v1/plan-review.md](archive-v1/plan-review.md) | Descriptive `IF…THEN` tables, ALE/ICE/H views, rule timelines. Kept for reference under `archive-v1/`, and v1 artifacts and ablation videos stay untouched under `artifacts/`. |
