# ANFIS Semantic-Dynamical Dictionary and Free Fuzzy Successor Features

**Question:** Can the 4-sensor ANFIS on a frozen FB model be read as exact physical `IF-THEN` rules and edited at runtime (channel-level and rule-level) across seeds and domains?

## Experiments

| Experiment | Status | Document | Notes |
|---|---|---|---|
| Priority 1: Multi-seed & cross-domain `IF-THEN` rule tables (1.1), O1 rule-to-edit alignment (1.2), 10-seed editing + `point_mass_maze` (1.3), and channel vs. rule selection criterion (1.4) | Complete (1.1/1.2 confirmed, 1.3 confirmed 3/4 Walker / 0/3 Maze, 1.4 falsified) | [p1-explainability-editing-report.md](p1-explainability-editing-report.md), plan: [p1-explainability-editing-plan.md](p1-explainability-editing-plan.md) | Clean `walker` (40 checkpoints) and `point_mass_maze` (30 checkpoints) on `idlab1` GPU0, inference only. Recon error $\le 2.26\times 10^{-6}$. Walker `rule_zero` beats `random_rule_mask` on `stand` (7/10), `walk` (8/10), `flip` (7/10) and reverses 1-seed `run` (0.854 vs `channel_zero` 0.119). Maze 0/3 vs random mask. Task 1.4 falsified ($\rho = -0.200$ / $-0.083$). |
| v2 + O1: instant behavior switching (channel-level 1A/1C and rule-level O1) and free total/per-sensor Q (2A, 2B); 1B optional | Complete (2A gate failed, Stage B held; O1 `direction_confirmed` false) | [report.md](report.md), plans: [viz-plan.md](viz-plan.md) and [o1-rule-switching-plan.md](o1-rule-switching-plan.md) | Walker `stand, walk, run, flip` on `idlab1` GPU0, inference only. RQ1: `rule_zero` fixes `flip` and `stand` and strengthens `walk`, `channel_zero` wins on `run`, `rule_neg` falls on 3/4 tasks, both levers under 0.03 ms CUDA. RQ2: 2B decomposition error 8.5e-14 (pass), 2A rho >= 0.60 only for `run` (fail). Outputs in `artifacts/anfis-semantic-viz/v2/` and `v2-o1/`. |
| v1: Rule visualization (seed 1000) | Archived (superseded by the v2 plan) | [archive-v1/report-v1.md](archive-v1/report-v1.md), [archive-v1/plan-review.md](archive-v1/plan-review.md) | Descriptive `IF…THEN` tables, ALE/ICE/H views, rule timelines. Kept for reference under `archive-v1/`; v1 artifacts and ablation videos stay untouched under `artifacts/`. |
