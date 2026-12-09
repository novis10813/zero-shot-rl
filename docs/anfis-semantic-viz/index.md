# 4-Sensor ANFIS Semantic Visualization

**Question:** Why do existing 1D marginal plots of the 4-sensor ANFIS look nearly identical across clean tasks, and do change-from-warm-start views, ALE/ICE and H-statistic plots, structured `IF...THEN...` rule tables and rollout rule-activation timelines show distinct meaning for `stand`, `walk`, `run` and `flip`? Post-hoc analysis of existing T6.5 checkpoints only: no training, no return comparison, no ablation.

## Experiments

| Experiment | Status | Document | Notes |
|---|---|---|---|
| Clean 4-sensor ANFIS rule visualization (seed 1000) | Complete (Walker, Stage A); Stage B not started | [report.md](report.md), [viz-plan.md](viz-plan.md), [plan-review.md](plan-review.md) | Rollout-only data (no RND), per-task `IF…THEN` tables, ALE/ICE/H views and rule timelines for one ANFIS seed per task; descriptive, judged by eye |
