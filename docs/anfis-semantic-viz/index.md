# ANFIS Semantic-Dynamical Dictionary and Free Fuzzy Successor Features

**Question:** Can the 4-sensor ANFIS on a frozen FB model be split exactly into per-sensor channels so that (1) behavior switches instantly with $z_w \propto \mathbf{Z}_{\text{dict}}\mathbf{w}$ (suppress one sensor's drive mid-episode), and (2) the total Q and a per-sensor Q (sensor-sum Q) come for free from $F(s,a,z)^\top u^{(d)}$? No training or finetuning; one best T6.5 seed per task.

## Experiments

| Experiment | Status | Document | Notes |
|---|---|---|---|
| v2: 4-task behavior suppression (1A), switching latency (1C), Q and sensor-sum Q prediction (2A, 2B); 1B optional | Stage A complete (2A gate failed; Stage B held) | [report.md](report.md), [viz-plan.md](viz-plan.md) | Stage A `walker / clean` (`stand, walk, run, flip`) on `idlab1`. Gate: 2A $\rho\ge0.60$, clear 1A suppression, 2B decomposition error $<10^{-5}$. 1B (safety-constraint sweep) is exploratory and does not gate Stage B. Result: 2B decomposition error 8.5e-14 (pass), 1A suppression clear for walk/run, 2A rho >= 0.60 only for run (fail). Outputs in `artifacts/anfis-semantic-viz/v2/`. |
| O1: rule-level (physical firing-region) switching vs v2 channel zeroing on Walker | Pre-registration | [o1-rule-switching-plan.md](o1-rule-switching-plan.md) | Pre-registration, awaiting approval. Inference-only, idlab1 GPU0; outputs to `artifacts/anfis-semantic-viz/v2-o1/`. |
| v1: Rule visualization (seed 1000) | Superseded by the v2 plan | [report-v1.md](report-v1.md), [plan-review.md](plan-review.md) | Descriptive `IF…THEN` tables, ALE/ICE/H views, rule timelines. Kept for reference; v1 artifacts and ablation videos stay untouched until v2 outputs replace them. |
