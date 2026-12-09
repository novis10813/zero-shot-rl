# 4-Sensor ANFIS Semantic Visualization

**Question:** Why do existing 1D marginal plots of the 4-sensor ANFIS look nearly identical across clean tasks, and do change-from-warm-start views, ALE/ICE and H-statistic plots, structured `IF...THEN...` rule tables and rollout rule-activation timelines show distinct meaning for `stand`, `walk`, `run` and `flip`? Post-hoc analysis of existing T6.5 checkpoints only: no training, no return comparison, no ablation.

## Experiments

| Experiment | Status | Document | Notes |
|---|---|---|---|
| Clean 4-sensor ANFIS rule visualization | Plan only (revised 2026-12-09, rollout set awaiting approval) | [viz-plan.md](viz-plan.md) | CPU analysis of T6.5 `<task>_best.pt` checkpoints (rule table, importance and support in z space, agreement across seeds and tasks) plus a 160-episode inference-only rollout set for timelines |
