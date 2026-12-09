# 4-Sensor ANFIS Semantic Visualization

**Question:** Do the 36 learned rules of the 4-sensor ANFIS carry task-specific meaning that explains its gain on clean Walker, or is ANFIS mostly a generic, task-independent reshaping? The plan tests this with rule-level causal switch-back tests (removal and restoration against random rule sets) and uses re-designed plots (change from warm-start, ALE/ICE, H-statistic, rollout timelines) as support.

## Experiments

| Experiment | Status | Document | Notes |
|---|---|---|---|
| Clean 4-sensor ANFIS rule-level causal attribution & visualization | Plan only (revised 2026-12-09, run set awaiting approval) | [viz-plan.md](viz-plan.md) | Step 0 z-space gate, rule importance (angle in z space) and support, removal/restoration tests with consequent revert and term revert, agreement across seeds and tasks; zero training, eval-only on T6.5 checkpoints (about 90k episodes in two tiers) |
