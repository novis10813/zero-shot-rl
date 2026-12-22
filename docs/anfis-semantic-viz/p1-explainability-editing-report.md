# Results: Multi-Seed IF-THEN Explainability and Rule-Based Runtime Editing (Priority 1)

- **Author:** Chih-Chung, Chang
- **Date:** 2026-12-22
- **Plan:** [p1-explainability-editing-plan.md](p1-explainability-editing-plan.md) (frozen at `c7e9268`)
- **Code commit:** `aac5f07` on `main` (211 tests passing)
- **Scope:** Clean `walker` (4 tasks $\times$ 10 seeds = 40 checkpoints) and clean `point_mass_maze` (3 solved tasks $\times$ 10 seeds = 30 checkpoints), pure inference on `idlab1` GPU0, Free-Q calibration skipped.
- **Provenance and reproducibility:** see [Appendix D](#appendix-d-delivery-checklist-provenance-and-reproducibility) for artifact paths, checkpoints, and exact commands.

## Summary

**Core question.** Can T6.5 ANFIS checkpoints be expressed as exact, readable `IF-THEN` rules across 10 seeds and two domains, do O1 `rule_zero` edits beat a matched-count `random_rule_mask` control across seeds and domains, and do MF coverage or cross-sensor coupling predict when `channel_zero` beats `rule_zero`?

**Verdict.** `IF-THEN` extraction and O1 alignment succeed on both domains, multi-seed `rule_zero` editing is confirmed on 3 of 4 Walker tasks against `random_rule_mask` (0 of 3 on `point_mass_maze`), and the pre-registered `channel_zero` vs. `rule_zero` selection criterion is falsified.

| Task / Sub-question | Scope | Headline result | Verdict | Bottom line |
|---|---|---|---|---|
| Task 1.1: `IF-THEN` tables | 40 Walker + 30 Maze checkpoints (rollout states only) | Max recon error $2.26\times 10^{-6}$ (Walker), $1.04\times 10^{-6}$ (Maze). Maze top-rule region match 10/10 on `reach_top_left`/`right`, Walker 6/10 to 8/10 on `stand`/`walk`/`flip` | Confirmed `[pre-registered]` | Readable, mathematically exact physical rules with no RND fallback |
| Task 1.2: O1 rule alignment | Existing Walker O1 `rule_zero` checkpoints | `stand` and `flip` masked rules carry positive base and target slopes, while `run` masked rules carry mixed/negative speed slopes | Confirmed `[pre-registered]` | Masked rule semantics directly explain both successes and the single-seed `run` failure |
| Task 1.3: Multi-seed editing (Walker) | 4 tasks $\times$ 10 seeds, 5 arms incl. `random_rule_mask` | `rule_zero` beats `random_rule_mask` on `stand` (7/10), `walk` (8/10, upright OK), `flip` (7/10). Fails gate on `run` (6/10, height 0.75 m) | Confirmed 3/4 `[pre-registered]` | Rule-level editing generalizes across seeds and reverses the 1-seed `run` reading (`rule_zero` 0.854 vs `channel_zero` 0.119) |
| Task 1.3: Multi-seed editing (Maze) | 3 solved tasks $\times$ 10 seeds, 5 arms | `rule_zero` wins 6/10 (`reach_top_left`), 4/10 (`reach_top_right`), 1/10 (`reach_bottom_right`) vs `random_rule_mask` | Not confirmed (0/3) `[pre-registered]` | Tightly localized goal policies fail to separate structured from random rule masks |
| Task 1.4: Selection criterion | 40 Walker task-seed pairs | Pooled $\rho(C_{\max}, \Delta_{\text{edit}}) = -0.200$, $\rho(H_{\text{cross}}, -\Delta_{\text{edit}}) = -0.083$ | Falsified `[pre-registered]` | Neither MF coverage nor cross-sensor coupling predicts when `channel_zero` beats `rule_zero` |

## Finding Walkthrough

### Task 1.1 and 1.2: Physical `IF-THEN` Rules and O1 Alignment

**Idea.** Replace v1's unconstrained Gaussian parameters ($\mu \pm \sigma$) and hand-written prose with firing-weighted rollout intervals $[q_{10}, q_{90}]$, domain-fixed physical semantic labels, and centered exact linear consequents $f_k(x) = \bar{r}_k + \sum_d W_{kd}(x_d - \bar{x}_{kd})$. `[pre-registered]`

**What happened.** Every checkpoint across both domains passes the $10^{-5}$ reconstruction gate using rollout states alone (zero RND data read). On `point_mass_maze`, top rules localize the goal coordinates tightly (for example `reach_top_right` rule 16 fires in `pos_x` $[0.135, 0.156]$, `pos_y` $[0.147, 0.188]$ with importance 50.5 deg), and 10/10 seeds share the dominant goal region on `reach_top_left` and `reach_top_right`. On Walker, 8/10 seeds on `stand` share `standing / upright` with positive height slope, and 6/10 on `walk` share `standing / upright / walk` with positive velocity slope. Mapping O1 `rule_zero` masks back to these rules (Task 1.2) shows why `stand` and `flip` suppressed cleanly (positive base and target-sensor slopes on masked rules), whereas the single-seed `run` checkpoint (`ft1010`) had negative velocity slopes ($-0.216$ to $-0.393$) inside its top masked rules.

**Why / catch.** Unconstrained CMA-ES still produces diffuse rule sets on harder tasks (`run` 3/10 to 5/10 cross-seed match, and 3 of 10 `reach_bottom_right` seeds never solved the task with `best_iqm` $\le 20.7$). Stage 0 Task 1.2 intervals were computed on the O1 reference set (RND) to match O1's exact mask selection, so their `[q10, q90]` ranges are wider than Task 1.1's rollout-state tables.

### Task 1.3: Multi-Seed Runtime Editing (Walker and Point-Mass Maze)

**Idea.** Extend mid-episode ($t = 250$) editing from 1 best seed to all 10 seeds per domain and add a matched-count `random_rule_mask` control (5 random active-rule subsets of equal cardinality per checkpoint) to prove that physical rule semantics, not mere perturbation, drive suppression. `[pre-registered]`

**What happened.** On Clean Walker, `rule_zero` passes the pre-registered gate ($\ge 7/10$ seed wins over `random_rule_mask`, upright preserved on `walk`/`run`) on 3 of 4 tasks: `stand` (7/10, median suppression 0.319 vs 0.0925), `walk` (8/10, 1.11 vs 0.247 m/s, height 0.911 m, upright 0.575), and `flip` (7/10, 2.16 vs 0.952, whereas `channel_zero` is $-0.0147$). Crucially, 10-seed evaluation reverses the earlier single-seed `run` finding: across 10 seeds, `rule_zero` suppresses `run` velocity far more than `channel_zero` (median 0.854 vs 0.119 m/s), though it misses the gate (6/10 wins, height 0.749 m below 0.85 m). On `point_mass_maze`, `rule_zero` passes 0 of 3 tasks against `random_rule_mask`.

![Multi-seed editing suppression on Clean Walker](figures/p1/walker_editing_suppression.png)

*Per-task post-switch primary-sensor suppression across 10 Walker seeds for all five arms (`full`, `channel_zero`, `rule_zero`, `rule_neg`, `random_rule_mask`). Higher values indicate stronger suppression of the target sensor after step 250.*

![Multi-seed editing suppression on Clean Point-Mass Maze](figures/p1/maze_editing_suppression.png)

*Per-task increase in target distance over `full` across 10 `point_mass_maze` seeds for all five arms after step 250.*

**Why / catch.** On `point_mass_maze`, two domain mechanics defeat the structured-vs-random test. On `reach_top_left`, the agent stays in a single tight corner, so masking almost any active rule subset knocks it off target (`rule_zero` return drop 199 vs `random_rule_mask` 199, 6/10 wins). On `reach_top_right`, once the mass sits at the goal by step 250, zeroing a subset leaves `cos` at 0.970 and barely moves it (only `rule_neg` pushes it away, return drop 68.1). On `reach_bottom_right`, 3/10 seeds failed training and median `full` 500-step return is only 28.9. `(post-hoc / descriptive)`

### Task 1.4: `channel_zero` vs. `rule_zero` Selection Criterion

**Idea.** Test across all 40 Walker `(task, seed)` pairs whether primary-sensor max MF coverage ($C_{\max}$) or off-target firing coupling ($H_{\text{cross}}$) predicts $\Delta_{\text{edit}} = \text{supp}_{\text{channel\_zero}} - \text{supp}_{\text{rule\_zero}}$. `[pre-registered]`

**What happened.** Both predictors fail the pre-registered $\rho \ge 0.50$ gate. Pooled $\rho(C_{\max}, \Delta_{\text{edit}}) = -0.200$, with opposite signs inside tasks (`stand` $+0.709$, `walk` $-0.139$, `run` $-0.758$, `flip` $-0.394$). Pooled $\rho(H_{\text{cross}}, -\Delta_{\text{edit}}) = -0.083$ (within-task $-0.576$ to $+0.236$).

![Task 1.4 predictor scatter against delta_edit on 40 Walker task-seed pairs](figures/p1/task14_selection_scatter.png)

*Scatter of primary-sensor max MF coverage $C_{\max}$ (left) and cross-sensor coupling $H_{\text{cross}}$ (right) against $\Delta_{\text{edit}} = \text{supp}_{\text{channel\_zero}} - \text{supp}_{\text{rule\_zero}}$ across all 40 Clean Walker `(task, seed)` checkpoints, colored by task.*

**Why / catch.** The hypothesis came from a single-seed outlier (`run` `ft1010`). Across 10 seeds, `rule_zero` outperforms `channel_zero` on `walk`, `run`, and `flip`, and only trails on `stand` (0.319 vs 0.519). Within `run`, higher $C_{\max}$ actually correlates negatively with `channel_zero` advantage ($\rho = -0.758$).

## Concrete Examples

| Example | Physical `IF-THEN` rule | Observed editing or consistency effect |
|---|---|---|
| Maze `reach_top_right` (`ft1030`, rule 16) | `IF pos_x right [0.135, 0.156] AND pos_y top [0.147, 0.188] ... THEN +3.84 + 10.5(x - 0.135) + 12.5(y - 0.156)` | Importance 50.5 deg, 10/10 seeds recover this exact goal region with positive `pos_x` slope |
| Walker `walk` (`ft1000`, rule 16) | `IF torso_upright upright [0.26, 1.00] AND horizontal_velocity walk [0.45, 2.27] m/s ... THEN +5.01 + 8.21(h - 1.03) + 0.722(v - 1.39)` | Importance 8.18 deg, 24.5% firing share. Masking high-velocity rules beats random mask on 8/10 seeds |
| Walker `run` 1-seed vs 10-seed reversal | Single-seed `ft1010` masked rules had negative velocity slopes ($-0.22$ to $-0.39$), while median seed `ft1030` top rules have $+3.44$ and $+1.46$ | 10-seed `rule_zero` median speed drop is 0.854 m/s vs `channel_zero` 0.119 m/s, overturning the v2 single-seed claim |
| Walker `flip` (`ft1000`, O1 rule 27) | `IF horizontal_velocity slow ... AND angmomentum fwd_spin ... THEN +2.83 + 8.72(h - 0.91) - 2.88(u - 0.12) + 0.0363(L - 13.1)` | Masking spin rules drops angular momentum by 2.16 (7/10 wins vs random) while `channel_zero` is $-0.0147$ |

## What This Report Does Not Prove

- **No cross-domain confirmation of structured rule editing.** `rule_zero` did not beat `random_rule_mask` on `point_mass_maze` (0/3 tasks). Generalization beyond locomotion (`walker`) remains unproven (testing `quadruped` would isolate locomotion vs. spatial-goal effects).
- **No validated automatic selector between `channel_zero` and `rule_zero`.** Both pre-registered predictors ($C_{\max}$, $H_{\text{cross}}$) failed on 40 Walker checkpoints.
- **No OOD dynamics or online adaptation.** All 70 checkpoints are clean-environment T6.5 models evaluated with pure inference.
- **Unsolved checkpoints dilute `reach_bottom_right`.** Three of 10 T6.5 `reach_bottom_right` seeds (1010, 1020, 1040) failed training (`best_iqm` $\le 20.7$), reducing the 10-seed median `full` return to 28.9.

## Appendix A: Setup and Implementation Details

- **Codebase:** `zero_shot_rl/analysis/anfis_p1/` (`config.py`, `common.py`, `if_then.py`, `run_rollouts.py`, `align_o1.py`, `run_editing.py`, `selection_criterion.py`) and `tests/test_anfis_p1.py`, merged to `main` at `aac5f07`.
- **Checkpoints and reference sets:**
  - `walker`: FB `walker-T4.1.3.1-zsrl-297/checkpoints/660000.pt` (sha256 `9b194f35…`), 40 T6.5 `cmaes_anfis_walker_clean_ft1000..1090` checkpoints, reference set `artifacts/anfis-semantic-viz/v2/reference_set.npz` (10k seed-42 RND transitions).
  - `point_mass_maze`: FB `point_mass_maze-T6.5-zsrl-159/checkpoints/840000.pt` (sha256 `e008cbd9…`), 30 T6.5 `cmaes_anfis_point_mass_maze_clean_ft1000..1090` checkpoints, reference set `artifacts/anfis-semantic-viz/p1/reference/point_mass_maze_reference_set.npz` built from `datasets/point_mass_maze/rnd/dataset.npz` (100k loaded, 10k seed-42 replayed, $\gamma = 0.98$).
- **Exact centered THEN identity:** $f_k(x) = \bar{r}_k + \sum_d W_{kd}(x_d - \bar{x}_{kd})$ with $\bar{r}_k = \sum_d W_{kd}\bar{x}_{kd} + b_k$. Verified to $< 10^{-12}$ in unit tests and $\le 2.26\times 10^{-6}$ across all 70 checkpoints in physical units.
- **Dictionary reconstruction error:** max $< 2.0\times 10^{-14}$ across all 70 checkpoints (gate $10^{-6}$). On `point_mass_maze` `reach_bottom_right`, seed 1090 triggered the pre-registered fallback predicate ($\bar{x}_{k,\text{pos\_y}} < 0$, 12 of 36 active rules) because the strict quadrant had 0 active rules.

## Appendix B: Pre-Registered Diagnostic Tables

### B1. Task 1.3 Multi-Seed Editing Summary (Clean Walker, 10 Seeds)

| Task | Arm | Median suppression | Median return | Median return drop | Median cos to full |
|---|---|---:|---:|---:|---:|
| `stand` | `full` | 0.006 | 381 | 0.0 | 1.000 |
| `stand` | `channel_zero` | 0.519 | 261 | 111.0 | 0.335 |
| `stand` | `rule_zero` | 0.319 | 306 | 70.4 | 0.918 |
| `stand` | `rule_neg` | 0.315 | 297 | 65.8 | 0.565 |
| `stand` | `random_rule_mask` | 0.093 | 372 | 12.8 | 0.953 |
| `walk` | `full` | -0.061 | 326 | 0.0 | 1.000 |
| `walk` | `channel_zero` | 0.748 | 285 | 32.7 | 0.967 |
| `walk` | `rule_zero` | 1.110 | 230 | 96.3 | 0.781 |
| `walk` | `rule_neg` | 1.370 | 161 | 141.0 | -0.845 |
| `walk` | `random_rule_mask` | 0.247 | 276 | 33.7 | 0.919 |
| `run` | `full` | -0.079 | 97.7 | 0.0 | 1.000 |
| `run` | `channel_zero` | 0.119 | 95.3 | 2.5 | 0.943 |
| `run` | `rule_zero` | 0.854 | 85.3 | 11.5 | 0.869 |
| `run` | `rule_neg` | 1.680 | 57.1 | 32.5 | -0.068 |
| `run` | `random_rule_mask` | 0.295 | 78.0 | 7.1 | 0.916 |
| `flip` | `full` | -0.180 | 226 | 0.0 | 1.000 |
| `flip` | `channel_zero` | -0.015 | 218 | 2.9 | 0.961 |
| `flip` | `rule_zero` | 2.160 | 155 | 51.4 | 0.415 |
| `flip` | `rule_neg` | 2.040 | 124 | 87.0 | -0.809 |
| `flip` | `random_rule_mask` | 0.952 | 204 | 16.7 | 0.822 |

### B2. Task 1.3 Pre-Registered Gate (`rule_zero` vs. `random_rule_mask`)

| Domain | Task | Seeds | `rule_zero` wins | Median `rule_zero` | Median `random` | Upright OK | Confirmed |
|---|---|---:|---:|---:|---:|---|---|
| `walker` | `stand` | 10 | 7 | 0.319 | 0.093 | True | True |
| `walker` | `walk` | 10 | 8 | 1.110 | 0.247 | True (0.911 m, 0.575) | True |
| `walker` | `run` | 10 | 6 | 0.854 | 0.295 | False (0.749 m, 0.447) | False |
| `walker` | `flip` | 10 | 7 | 2.160 | 0.952 | True | True |
| `point_mass_maze` | `reach_top_left` | 10 | 6 | 0.112 | 0.090 | True | False |
| `point_mass_maze` | `reach_top_right` | 10 | 4 | 0.006 | 0.005 | True | False |
| `point_mass_maze` | `reach_bottom_right` | 10 | 1 | 0.001 | 0.016 | True | False |

### B3. Task 1.3 Multi-Seed Editing Summary (`point_mass_maze`, 10 Seeds)

| Task | Arm | Median dist increase | Median return | Median return drop | Median cos to full |
|---|---|---:|---:|---:|---:|
| `reach_top_left` | `full` | 0.000 | 420.0 | 0.0 | 1.000 |
| `reach_top_left` | `channel_zero` | 0.117 | 186.0 | 200.0 | 0.424 |
| `reach_top_left` | `rule_zero` | 0.112 | 207.0 | 199.0 | 0.279 |
| `reach_top_left` | `rule_neg` | 0.155 | 190.0 | 200.0 | -0.601 |
| `reach_top_left` | `random_rule_mask` | 0.090 | 198.0 | 199.0 | 0.551 |
| `reach_top_right` | `full` | 0.000 | 260.0 | 0.0 | 1.000 |
| `reach_top_right` | `channel_zero` | 0.009 | 230.0 | 4.3 | 0.976 |
| `reach_top_right` | `rule_zero` | 0.006 | 215.0 | 10.4 | 0.970 |
| `reach_top_right` | `rule_neg` | 0.011 | 173.0 | 68.1 | 0.858 |
| `reach_top_right` | `random_rule_mask` | 0.005 | 236.0 | 9.3 | 0.976 |
| `reach_bottom_right` | `full` | 0.000 | 28.9 | 0.0 | 1.000 |
| `reach_bottom_right` | `channel_zero` | 0.068 | 0.0 | 28.7 | 0.620 |
| `reach_bottom_right` | `rule_zero` | 0.001 | 0.5 | 2.2 | 0.988 |
| `reach_bottom_right` | `rule_neg` | 0.011 | 0.3 | 4.5 | 0.960 |
| `reach_bottom_right` | `random_rule_mask` | 0.016 | 7.2 | 1.1 | 0.944 |

### B4. Task 1.4 Pooled and Within-Task Spearman Correlations (Walker)

| Predictor | Target | Scope | $n$ | Spearman $\rho$ |
|---|---|---|---:|---:|
| $C_{\max}$ | $\Delta_{\text{edit}}$ | pooled | 40 | -0.200 |
| $C_{\max}$ | $\Delta_{\text{edit}}$ | `stand` | 10 | +0.709 |
| $C_{\max}$ | $\Delta_{\text{edit}}$ | `walk` | 10 | -0.139 |
| $C_{\max}$ | $\Delta_{\text{edit}}$ | `run` | 10 | -0.758 |
| $C_{\max}$ | $\Delta_{\text{edit}}$ | `flip` | 10 | -0.394 |
| $H_{\text{cross}}$ | $-\Delta_{\text{edit}}$ | pooled | 40 | -0.083 |
| $H_{\text{cross}}$ | $-\Delta_{\text{edit}}$ | `stand` | 10 | -0.515 |
| $H_{\text{cross}}$ | $-\Delta_{\text{edit}}$ | `walk` | 10 | -0.382 |
| $H_{\text{cross}}$ | $-\Delta_{\text{edit}}$ | `run` | 10 | -0.576 |
| $H_{\text{cross}}$ | $-\Delta_{\text{edit}}$ | `flip` | 10 | +0.236 |

## Appendix C: Representative Rule Tables and Raw Artifacts

All 70 `(task, seed)` $\times$ 36-rule tables (2,520 rules total), cross-seed consistency tables, and O1 alignment dumps are saved under `artifacts/anfis-semantic-viz/p1/` on `idlab1`:

- **Task 1.1 Walker:** `tables/walker/main_tables.md`, `tables/walker/consistency.md`, `tables/walker/all_rules.csv`, `tables/walker/appendix_all_rules.md` (representative median-IQM seeds: `stand` 1000, `walk` 1000, `run` 1030, `flip` 1090).
- **Task 1.1 Maze:** `tables/point_mass_maze/main_tables.md`, `tables/point_mass_maze/consistency.md`, `tables/point_mass_maze/all_rules.csv`, `tables/point_mass_maze/appendix_all_rules.md` (representative median-IQM seeds: `reach_top_left` 1030, `reach_top_right` 1030, `reach_bottom_right` 1060).
- **Task 1.2 O1 alignment:** `task12/task12_o1_alignment.md`, `task12/task12_o1_alignment.csv`.

## Appendix D: Delivery Checklist, Provenance, and Reproducibility

| Sub-task / delivery | Status | Where |
|---|---|---|
| Task 1.1: Multi-seed & cross-domain `IF-THEN` tables | Complete | `artifacts/anfis-semantic-viz/p1/tables/{walker,point_mass_maze}/` |
| Task 1.2: Align O1 masked rules with `IF-THEN` | Complete | `artifacts/anfis-semantic-viz/p1/task12/task12_o1_alignment.{md,csv}` |
| Task 1.3: Multi-seed editing + `point_mass_maze` | Complete | `artifacts/anfis-semantic-viz/p1/editing/{walker,point_mass_maze}/` |
| Task 1.4: `channel_zero` vs. `rule_zero` criterion | Complete | `artifacts/anfis-semantic-viz/p1/task14/` |

| Stage | Expected cells | Finished | Missing |
|---|---:|---:|---:|
| Stage 0 (Task 1.2 CPU) | 4 | 4 | 0 |
| Stage 1 (Walker 1.1 + 1.3 + 1.4) | 40 | 40 | 0 |
| Stage 2 (Maze 1.1 + 1.3) | 30 | 30 | 0 |

Exact regeneration commands on `idlab1` at commit `aac5f07`:

```bash
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl .venv/bin/python -m zero_shot_rl.analysis.anfis_p1.align_o1
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl .venv/bin/python -m zero_shot_rl.analysis.anfis_p1.run_rollouts --domain walker --device cuda
.venv/bin/python -m zero_shot_rl.analysis.anfis_p1.if_then --domain walker
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl .venv/bin/python -m zero_shot_rl.analysis.anfis_p1.run_editing --domain walker --device cuda
.venv/bin/python -m zero_shot_rl.analysis.anfis_p1.selection_criterion
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl .venv/bin/python -m zero_shot_rl.analysis.anfis_p1.run_rollouts --domain point_mass_maze --device cuda
.venv/bin/python -m zero_shot_rl.analysis.anfis_p1.if_then --domain point_mass_maze
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl .venv/bin/python -m zero_shot_rl.analysis.anfis_p1.run_editing --domain point_mass_maze --device cuda
```
