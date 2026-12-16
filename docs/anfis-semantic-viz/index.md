# ANFIS Semantic-Dynamical Dictionary and Free Fuzzy Successor Features

**Question:** Can the 4-sensor ANFIS on a frozen FB model be split exactly into per-sensor channels so that (1) behavior switches instantly with $z_w \propto \mathbf{Z}_{\text{dict}}\mathbf{w}$ (suppress one sensor's drive mid-episode), and (2) the total Q and a per-sensor Q (sensor-sum Q) come for free from $F(s,a,z)^\top u^{(d)}$? No training or finetuning; one best T6.5 seed per task.

## Experiments

| Experiment | Status | Document | Notes |
|---|---|---|---|
| v2 + O1: instant behavior switching (channel-level 1A/1C and rule-level O1) and free total/per-sensor Q (2A, 2B); 1B optional | Complete (2A gate failed, Stage B held; O1 `direction_confirmed` false) | [report.md](report.md), plans: [viz-plan.md](viz-plan.md) and [o1-rule-switching-plan.md](o1-rule-switching-plan.md) | Walker `stand, walk, run, flip` on `idlab1` GPU0, inference only. RQ1: `rule_zero` fixes `flip` and `stand` and strengthens `walk`, `channel_zero` wins on `run`, `rule_neg` falls on 3/4 tasks, both levers under 0.03 ms CUDA. RQ2: 2B decomposition error 8.5e-14 (pass), 2A rho >= 0.60 only for `run` (fail). Outputs in `artifacts/anfis-semantic-viz/v2/` and `v2-o1/`. |
| v1: Rule visualization (seed 1000) | Archived (superseded by the v2 plan) | [archive-v1/report-v1.md](archive-v1/report-v1.md), [archive-v1/plan-review.md](archive-v1/plan-review.md) | Descriptive `IF…THEN` tables, ALE/ICE/H views, rule timelines. Kept for reference under `archive-v1/`; v1 artifacts and ablation videos stay untouched under `artifacts/`. |
