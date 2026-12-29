# Results: Multi-Seed IF-THEN Explainability and Rule-Based Runtime Editing (Priority 1)

- **Author:** Chih-Chung, Chang
- **Date:** 2026-12-28 (refresh of the 2026-12-22 report on `constrained_bounded` checkpoints)
- **Plan:** [p1-explainability-editing-plan.md](p1-explainability-editing-plan.md) (frozen at `c7e9268`)
- **Code commits:** `a3d14ea` and `386d8f3` (details in [Appendix D](#appendix-d-delivery-checklist-provenance-and-reproducibility))
- **Scope:** Clean `walker` (4 tasks $\times$ 10 seeds = 40 checkpoints, 81 rules) and clean `point_mass_maze` with 2 sensors (3 tasks $\times$ 10 seeds = 30 checkpoints, 9 rules). Pure inference, Free-Q calibration skipped.
- **Deviations from the plan:** the checkpoints are `constrained_bounded` with 3 terms per sensor instead of T6.5, and the Maze uses only `pos_x` and `pos_y` instead of 4 sensors. Both changes came after the first results were known.

## Summary

**Core question.** Can ANFIS checkpoints be expressed as exact, readable `IF-THEN` rules across 10 seeds and two domains, do O1 `rule_zero` edits beat a matched-count `random_rule_mask` control, and do MF coverage or cross-sensor coupling predict when `channel_zero` beats `rule_zero`?

**Verdict.** Exact `IF-THEN` extraction succeeds on both domains. Rule-based editing does not generalize: `rule_zero` passes the random-mask gate on 1 of 4 Walker tasks (`stand`) and 0 of 3 Maze tasks. The selection criterion is falsified.

| Task / Sub-question | Scope | Headline result | Verdict | Bottom line |
|---|---|---|---|---|
| Task 1.1: `IF-THEN` tables | 40 Walker + 30 Maze checkpoints | Max reconstruction error $3.7\times 10^{-6}$ (Walker), $1.0\times 10^{-6}$ (Maze), gate $10^{-5}$ | Confirmed `[pre-registered]` | Rules are exact, but Walker top rules vary across seeds |
| Task 1.2: O1 rule alignment | 4 Walker O1 checkpoints | Masked rules have mixed slope signs on the suppressed sensor | Partial `[pre-registered]` | The mapping is complete, the slope match is not uniform |
| Task 1.3: editing (Walker) | 4 tasks $\times$ 10 seeds, 5 arms | Wins over random: `stand` 9/10, `walk` 9/10, `run` 7/10, `flip` 6/10. Only `stand` also meets the posture gate | Confirmed 1/4 `[pre-registered]` | `walk` and `run` lose upright posture, `flip` does not beat random |
| Task 1.3: editing (Maze) | 3 tasks $\times$ 10 seeds, 5 arms | Wins over random: 5/10, 3/10, 5/10 | Not confirmed (0/3) `[pre-registered]` | Structured masks are no better than random ones |
| Task 1.4: selection criterion | 40 Walker task-seed pairs | Pooled $\rho(C_{\max}, \Delta_{\text{edit}}) = -0.007$, $\rho(H_{\text{cross}}, -\Delta_{\text{edit}}) = 0.416$ | Falsified `[pre-registered]` | Neither predictor reaches the 0.50 gate with a consistent sign |

## Finding Walkthrough

### Task 1.1: Physical `IF-THEN` rules

**Idea.** Replace raw Gaussian parameters with firing-weighted rollout intervals $[q_{10}, q_{90}]$, domain-fixed semantic labels, and centered exact linear consequents $f_k(x) = \bar{r}_k + \sum_d W_{kd}(x_d - \bar{x}_{kd})$. `[pre-registered]`

**What happened.**

- All 70 checkpoints pass the $10^{-5}$ reconstruction gate on rollout states alone.
- On Walker `stand`, a rule with region `standing / upright / walk / neutral` and positive height slope is among the top rules in 9 of 10 seeds.
- On the other Walker tasks the match is weaker. The same kind of check gives 5 of 10 on `walk` and 6 of 10 on `flip` for the best positive-slope rule. The dominant `run` rule matches in 3 of 10 seeds.
- On the Maze, all 10 seeds of `reach_top_left` and `reach_top_right` put their dominant rule in the goal region. `reach_bottom_right` does so in 5 of 10.

**Why / catch.** With 81 rules, each rule carries a small share of the latent: in the representative seeds, removing a top Walker rule turns the latent by about 5 degrees at most. A label comes from the firing center, so an interval can reach across bins.

### Task 1.2: O1 masked rules as `IF-THEN` statements

**Idea.** Map the exact rules that O1 `rule_zero` masked back to their statements. A clean explanation would show masked rules whose slope on the suppressed sensor is positive. `[pre-registered]`

**What happened.** O1 masks many rules (50, 54, 27, and 27 of 81). The firing-weighted slope is positive on `stand` (+1.79), small on `walk` (+0.267) and `run` (+0.148), and near zero on `flip` (−0.0147). Every task has a large minority of negative-slope rules.

**Why / catch.** `run` `rule_zero` stops the robot in O1 even though 11 of its 27 masked rules have a negative speed slope. The slopes alone do not explain the behavior change. The change belongs to the whole masked set. `(post-hoc / descriptive)`

### Task 1.3: Multi-seed runtime editing

**Idea.** Edit at step 250 on all 10 seeds and add `random_rule_mask`, which zeroes the same number of randomly chosen active rules (5 subsets per checkpoint). Physical rule selection is useful only if it beats this control. `[pre-registered]`

**What happened.**

- On Walker `stand`, `rule_zero` wins 9 of 10 seeds (median suppression 0.333 versus 0.129).
- On `walk` it wins 9 of 10 (1.00 versus 0.387 m/s) and on `run` 7 of 10 (1.73 versus 0.531 m/s). Both fail the posture gate. Median height and upright are 0.822 m and 0.442 on `walk`, and 0.710 m and 0.508 on `run`, against a gate of 0.85 m and 0.50.
- On `flip` it wins 6 of 10 and its median (0.706) is below random (0.730).
- `rule_zero` suppresses at least as much as `channel_zero` in the median on all 4 tasks. On `stand` the two are equal (0.333 versus 0.329).
- On the Maze, `rule_zero` passes 0 of 3 tasks.

![Multi-seed editing suppression on Clean Walker](figures/p1/walker_editing_suppression.png)

*Post-switch suppression of the primary sensor (mean before minus mean after) over 10 Walker seeds for all five arms. Each box is one arm. Higher means stronger suppression.*

![Multi-seed editing suppression on Clean Point-Mass Maze](figures/p1/maze_editing_suppression.png)

*Post-switch increase in target distance over `full` over 10 Maze seeds for all five arms. Higher means the edit moves the mass further from the goal.*

**Why / catch.**

- The Walker masks are large (18 to 63 of 81 rules), so a random mask of the same size also disturbs the behavior.
- The Maze `channel_zero` arm zeroes both `pos_x` and `pos_y` on `reach_top_left` and `reach_bottom_right`, which leaves only the bias direction. On `reach_top_right` it zeroes `pos_x` only.
- `reach_bottom_right` is weak evidence. Four seeds (1040, 1070, 1080, 1090) have a near-zero `best_iqm`. Three of the 5 `rule_zero` wins come from them. Its `rule_zero` mask is also a single rule in every seed. `(post-hoc / descriptive)`

### Task 1.4: `channel_zero` vs. `rule_zero` selection criterion

**Idea.** Test whether primary-sensor max MF coverage ($C_{\max}$) or off-target firing coupling ($H_{\text{cross}}$) predicts $\Delta_{\text{edit}} = \text{supp}_{\text{channel\_zero}} - \text{supp}_{\text{rule\_zero}}$ on 40 Walker pairs. `[pre-registered]`

**What happened.** Both fail. $C_{\max}$ has pooled $\rho = -0.007$. $H_{\text{cross}}$ has pooled $\rho = 0.416$, below the 0.50 gate, and its sign on `stand` is opposite (−0.406).

![Task 1.4 predictor scatter against delta_edit on 40 Walker task-seed pairs](figures/p1/task14_selection_scatter.png)

*Each dot is one Walker task-seed pair, colored by task. The x-axis is $C_{\max}$ (left) or $H_{\text{cross}}$ (right) and the y-axis is $\Delta_{\text{edit}}$. Below zero, `rule_zero` suppresses more than `channel_zero`.*

**Why / catch.** $H_{\text{cross}}$ correlates within `walk` (0.648) and `flip` (0.612). That is a lead for a new test, not support for the frozen criterion. `(post-hoc / descriptive)`

## Concrete Examples

| Example | Physical `IF-THEN` rule | What it shows |
|---|---|---|
| Maze `reach_top_right` (`ft1030`, rule 4) | `IF pos_x right [-0.126, 0.146] THEN +8.60 + 13.1(x - 0.081) + 17.7(y - 0.178)` | Removing this one rule turns the latent by 102 degrees. The label comes from the center, and the interval crosses zero |
| Walker `walk` (`ft1000`, rule 42) | `IF standing [0.85, 1.33] m AND upright AND walk [0.69, 2.09] m/s AND neutral THEN +5.65 + 9.73(h - 1.12) + 3.03(u - 0.70) - 0.289(v - 1.39) - 0.033(L - 2.7)` | The most important rule of this seed has a small negative speed slope |
| Walker `run`, 10 seeds | `rule_zero` masks rules with firing center $\bar{v} > 0.5$ m/s | Median suppression 1.73 m/s versus 0.619 for `channel_zero`, but the posture gate fails |
| Maze `reach_bottom_right` (`ft1040`) | `best_iqm` 0, `full` return 0 | `rule_zero` still counts as a win on distance. Such wins carry no information |

## Change from the Unconstrained Baseline

The first version used unconstrained T6.5 checkpoints (36 rules on Walker, 4 sensors on the Maze). Seeds, rule counts, and weights all differ, and the Maze inputs differ, so no change can be attributed to the constraint alone. `(post-hoc / descriptive)`

| Quantity | Unconstrained T6.5 | Constrained, 3 terms |
|---|---|---|
| Walker tasks confirmed against random | 3 of 4 | 1 of 4 |
| Walker `flip` wins over random | 7 of 10 | 6 of 10 |
| Walker `run` median `rule_zero` vs `channel_zero` (m/s) | 0.854 vs 0.119 | 1.73 vs 0.619 |
| Maze tasks confirmed | 0 of 3 (4 sensors) | 0 of 3 (2 sensors) |
| Pooled $\rho$ for $C_{\max}$ and $H_{\text{cross}}$ | −0.200 and −0.083 | −0.007 and 0.416 |

## What This Report Does Not Prove

- **No general benefit of rule-based editing.** 1 of 4 Walker tasks and 0 of 3 Maze tasks beat the random mask under the frozen gate.
- **No validated selector between `channel_zero` and `rule_zero`.** Both pre-registered predictors failed.
- **Not a fresh pre-registration.** The gates are unchanged, but the checkpoints and Maze sensors changed after the first results were known.
- **No OOD dynamics or online adaptation.** All 70 checkpoints are evaluated in clean environments with pure inference.
- **Maze `reach_bottom_right` is not a sound test.** 4 of 10 seeds failed to train and a fifth (1010) has `best_iqm` 97.8.

## Appendix A: Setup and Implementation Details

- **Codebase:** `zero_shot_rl/analysis/anfis_p1/` (`config.py`, `common.py`, `if_then.py`, `run_rollouts.py`, `align_o1.py`, `run_editing.py`, `selection_criterion.py`).
- **Checkpoints:**
  - `walker`: FB `walker-T4.1.3.1-zsrl-297/checkpoints/660000.pt` (sha256 `9b194f35…`), ANFIS `artifacts/anfis-mf-constraints/stage3-multidomain/walker_4d_t3/ft1000` to `ft1090` (3,3,3,3 terms, 81 rules).
  - `point_mass_maze_2d`: FB `point_mass_maze-T6.5-zsrl-159/checkpoints/840000.pt` (sha256 `e008cbd9…`), ANFIS `artifacts/anfis-mf-constraints/stage3-multidomain/maze_2d_t3/ft1000` to `ft1090` (3,3 terms, 9 rules).
- **Reference sets (Task 1.3):** Walker uses `artifacts/anfis-semantic-viz/v2/reference_set.npz`. Its sensors equal those in `v2-constrained-t3/reference_set.npz` and its backward embeddings differ by at most $1.1\times 10^{-6}$. Maze uses `artifacts/anfis-semantic-viz/p1/reference/point_mass_maze_2d_reference_set.npz`, the two position columns of the 4-sensor set.
- **Editing protocol:** 10 env seeds (25 to 34), 500 steps, switch at step 250, 5 jitter draws (relative $10^{-6}$, seed base 1000). `random_rule_mask` uses 5 subsets per checkpoint (seed 2000 plus `ft_seed`) and reports their median.
- **Frozen predicates:** Walker as in the [v2 and O1 report](report.md). Maze `reach_top_left` ($\bar{x} < 0$, $\bar{y} > 0$), `reach_top_right` ($\bar{x} > 0$), `reach_bottom_right` ($\bar{x} > 0$, $\bar{y} < 0$). The `reach_bottom_right` fallback predicate was not triggered.
- **Upright gate:** on `walk` and `run`, median height at least 0.85 m and median upright at least 0.50.
- **Reconstruction:** dictionary error is at most $2.3\times 10^{-14}$ across the 70 editing cells (gate $10^{-6}$).

## Appendix B: Pre-Registered Diagnostic Tables

### B1. Task 1.3 multi-seed editing summary (Walker, medians over 10 seeds)

| Task | Arm | Median suppression | Median return | Median return drop | Median cos to full |
| --- | --- | ---: | ---: | ---: | ---: |
| `stand` | `full` | 0.003 | 393.0 | 0.0 | 1.000 |
| `stand` | `channel_zero` | 0.329 | 320.0 | 66.0 | 0.832 |
| `stand` | `rule_zero` | 0.333 | 299.0 | 73.6 | 0.811 |
| `stand` | `rule_neg` | 0.375 | 297.0 | 76.0 | 0.110 |
| `stand` | `random_rule_mask` | 0.129 | 366.0 | 25.1 | 0.862 |
| `walk` | `full` | −0.002 | 319.0 | 0.0 | 1.000 |
| `walk` | `channel_zero` | 0.505 | 260.0 | 38.9 | 0.894 |
| `walk` | `rule_zero` | 1.000 | 232.0 | 69.1 | 0.829 |
| `walk` | `rule_neg` | 1.300 | 164.0 | 120.0 | −0.127 |
| `walk` | `random_rule_mask` | 0.387 | 246.0 | 57.9 | 0.834 |
| `run` | `full` | −0.103 | 103.0 | 0.0 | 1.000 |
| `run` | `channel_zero` | 0.619 | 90.0 | 9.3 | 0.945 |
| `run` | `rule_zero` | 1.730 | 76.3 | 24.3 | 0.824 |
| `run` | `rule_neg` | 1.850 | 54.6 | 39.4 | −0.222 |
| `run` | `random_rule_mask` | 0.531 | 81.2 | 14.9 | 0.887 |
| `flip` | `full` | −0.015 | 236.0 | 0.0 | 1.000 |
| `flip` | `channel_zero` | 0.230 | 227.0 | 5.7 | 0.899 |
| `flip` | `rule_zero` | 0.706 | 182.0 | 42.0 | 0.760 |
| `flip` | `rule_neg` | −1.350 | 138.0 | 81.3 | −0.124 |
| `flip` | `random_rule_mask` | 0.730 | 209.0 | 25.1 | 0.884 |

### B2. Task 1.3 pre-registered gate (`rule_zero` vs. `random_rule_mask`)

| Domain | Task | Seeds | `rule_zero` wins | Median `rule_zero` | Median `random` | Upright OK | Confirmed |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `walker` | `stand` | 10 | 9 | 0.333 | 0.129 | yes | yes |
| `walker` | `walk` | 10 | 9 | 1.000 | 0.387 | no (0.822 m, 0.442) | no |
| `walker` | `run` | 10 | 7 | 1.730 | 0.531 | no (0.710 m, 0.508) | no |
| `walker` | `flip` | 10 | 6 | 0.706 | 0.730 | yes | no |
| `point_mass_maze_2d` | `reach_top_left` | 10 | 5 | 0.0203 | 0.0212 | yes | no |
| `point_mass_maze_2d` | `reach_top_right` | 10 | 3 | 0.0167 | 0.0241 | yes | no |
| `point_mass_maze_2d` | `reach_bottom_right` | 10 | 5 | 0.0067 | 0.0030 | yes | no |

### B3. Task 1.3 multi-seed editing summary (Maze, medians over 10 seeds)

| Task | Arm | Median dist increase | Median return | Median return drop | Median cos to full |
| --- | --- | ---: | ---: | ---: | ---: |
| `reach_top_left` | `full` | 0.0000 | 419.0 | 0.0 | 1.000 |
| `reach_top_left` | `channel_zero` | 0.0305 | 228.0 | 170.0 | 0.680 |
| `reach_top_left` | `rule_zero` | 0.0203 | 266.0 | 151.0 | 0.780 |
| `reach_top_left` | `rule_neg` | 0.1160 | 193.0 | 199.0 | −0.038 |
| `reach_top_left` | `random_rule_mask` | 0.0212 | 282.0 | 121.0 | 0.853 |
| `reach_top_right` | `full` | 0.0000 | 57.6 | 0.0 | 1.000 |
| `reach_top_right` | `channel_zero` | 0.0245 | 6.5 | 11.2 | 0.654 |
| `reach_top_right` | `rule_zero` | 0.0167 | 2.1 | 11.5 | 0.754 |
| `reach_top_right` | `rule_neg` | 0.0218 | 7.3 | 6.5 | 0.206 |
| `reach_top_right` | `random_rule_mask` | 0.0241 | 0.7 | 17.0 | 0.903 |
| `reach_bottom_right` | `full` | 0.0000 | 4.6 | 0.0 | 1.000 |
| `reach_bottom_right` | `channel_zero` | 0.0642 | $3.9\times 10^{-69}$ | 4.6 | 0.704 |
| `reach_bottom_right` | `rule_zero` | 0.0067 | 4.2 | $2.1\times 10^{-73}$ | 0.992 |
| `reach_bottom_right` | `rule_neg` | 0.0228 | 3.9 | $2.1\times 10^{-73}$ | 0.969 |
| `reach_bottom_right` | `random_rule_mask` | 0.0030 | 1.4 | 1.2 | 0.978 |

### B4. Task 1.4 pooled and within-task Spearman correlations (Walker)

| Predictor | Target | Scope | $n$ | Spearman $\rho$ |
| --- | --- | --- | ---: | ---: |
| $C_{\max}$ | $\Delta_{\text{edit}}$ | pooled | 40 | −0.007 |
| $C_{\max}$ | $\Delta_{\text{edit}}$ | stand | 10 | −0.491 |
| $C_{\max}$ | $\Delta_{\text{edit}}$ | walk | 10 | −0.079 |
| $C_{\max}$ | $\Delta_{\text{edit}}$ | run | 10 | 0.176 |
| $C_{\max}$ | $\Delta_{\text{edit}}$ | flip | 10 | 0.067 |
| $H_{\text{cross}}$ | $-\Delta_{\text{edit}}$ | pooled | 40 | 0.416 |
| $H_{\text{cross}}$ | $-\Delta_{\text{edit}}$ | stand | 10 | −0.406 |
| $H_{\text{cross}}$ | $-\Delta_{\text{edit}}$ | walk | 10 | 0.648 |
| $H_{\text{cross}}$ | $-\Delta_{\text{edit}}$ | run | 10 | 0.382 |
| $H_{\text{cross}}$ | $-\Delta_{\text{edit}}$ | flip | 10 | 0.612 |

### B5. `rule_zero` vs. `channel_zero` by seed count (Walker, post-hoc / descriptive)

| Task | Seeds where `rule_zero` suppresses more | Median `rule_zero` | Median `channel_zero` |
| --- | --- | ---: | ---: |
| `stand` | 5 of 10 | 0.333 | 0.329 |
| `walk` | 9 of 10 | 1.001 | 0.505 |
| `run` | 7 of 10 | 1.735 | 0.619 |
| `flip` | 7 of 10 | 0.706 | 0.230 |

### B6. Maze `reach_bottom_right` by seed (post-hoc / descriptive)

`best_iqm` is the training-time score of the checkpoint. The `full` return is the 500-step editing rollout, so the two are not on the same scale.

| Seed | `best_iqm` | `full` return (500 steps) | `rule_zero` dist increase | `random` dist increase | Win |
| --- | ---: | ---: | ---: | ---: | --- |
| 1000 | 483.3 | 37.2 | 0.0011 | 0.0011 | no |
| 1010 | 97.8 | 17.0 | −0.0025 | 0.0013 | no |
| 1020 | 476.6 | 45.8 | 0.0139 | 0.0002 | yes |
| 1030 | 356.8 | 3.4 | 0.0111 | 0.0048 | yes |
| 1040 | 0 | 0 | 0.0024 | −0.0038 | yes |
| 1050 | 418.7 | 18.9 | −0.0020 | −0.0020 | no |
| 1060 | 401.1 | 5.9 | −0.0003 | 0.0487 | no |
| 1070 | $5.6\times 10^{-253}$ | $8.1\times 10^{-254}$ | 0.0278 | 0.0154 | yes |
| 1080 | $2.5\times 10^{-68}$ | $4.2\times 10^{-73}$ | 0.0726 | 0.0097 | yes |
| 1090 | $2.4\times 10^{-267}$ | 0 | 0.0221 | 0.0221 | no |

The `full` return is also low for several `reach_top_right` seeds (median 57.6, lowest 2.8) although their `best_iqm` is at least 362. We did not investigate why.

### B7. Task 1.2 masked rule sets (Walker)

The slope is the THEN slope on the suppressed sensor. States are the `v2-constrained-t3` reference set.

| Task | Predicate on firing center | Masked of 81 | Masked firing share | Positive / negative slope | Firing-weighted slope |
| --- | --- | ---: | ---: | --- | ---: |
| `stand` | `torso_height > 0.8` | 50 | 0.42 | 28 / 22 | +1.79 |
| `walk` | `horizontal_velocity > 0.5` | 54 | 0.40 | 36 / 18 | +0.267 |
| `run` | `horizontal_velocity > 0.5` | 27 | 0.37 | 16 / 11 | +0.148 |
| `flip` | `angmomentum > 5.0` | 27 | 0.50 | 13 / 14 | −0.0147 |

## Appendix C: Cross-Seed Consistency and Raw Artifacts

A region match counts the seeds that have a rule with the same physical region. The fraction is over 10 seeds.

### C1. Walker

<details markdown="1">
<summary>Cross-seed consistency table</summary>

| Task | Kind | Region | Slope sensors | Sign | Region match | Region and sign match |
| --- | --- | --- | --- | --- | ---: | ---: |
| `stand` | dominant rule | standing / upright / walk / neutral | `torso_height` | `+` | 0.5 | 0.5 |
| `stand` | representative top rule | standing / tilted / walk / neutral | `torso_height` | `+` | 0.6 | 0.6 |
| `stand` | representative top rule | standing / upright / walk / neutral | `torso_height` | `+` | 0.9 | 0.9 |
| `stand` | representative top rule | standing / tilted / walk / neutral | `torso_height` | `-` | 0.6 | 0.1 |
| `walk` | dominant rule | standing / upright / walk / neutral | `horizontal_velocity` | `+` | 0.3 | 0.2 |
| `walk` | representative top rule | standing / upright / walk / neutral | `horizontal_velocity` | `-` | 0.5 | 0.4 |
| `walk` | representative top rule | standing / upright / walk / neutral | `horizontal_velocity` | `+` | 0.5 | 0.5 |
| `walk` | representative top rule | crouched / tilted / walk / neutral | `horizontal_velocity` | `-` | 0.5 | 0.2 |
| `walk` | representative top rule | crouched / upright / walk / neutral | `horizontal_velocity` | `+` | 0.3 | 0.2 |
| `run` | dominant rule | crouched / tilted / fast / fwd_spin | `horizontal_velocity` | `+` | 0.3 | 0.3 |
| `run` | representative top rule | standing / upright / walk / neutral | `horizontal_velocity` | `+` | 0.4 | 0.3 |
| `run` | representative top rule | standing / upright / walk / neutral | `horizontal_velocity` | `-` | 0.4 | 0.2 |
| `flip` | dominant rule | standing / upright / walk / fwd_spin | `angmomentum` | `-` | 0.4 | 0.2 |
| `flip` | representative top rule | crouched / tilted / walk / neutral | `angmomentum` | `-` | 0.3 | 0.3 |
| `flip` | representative top rule | standing / upright / walk / neutral | `angmomentum` | `+` | 0.9 | 0.6 |
| `flip` | representative top rule | crouched / upright / walk / neutral | `angmomentum` | `-` | 0.3 | 0.1 |
| `flip` | representative top rule | crouched / upright / walk / neutral | `angmomentum` | `+` | 0.3 | 0.3 |

</details>

### C2. Point-mass Maze

| Task | Kind | Region | Slope sensors | Sign | Region match | Region and sign match |
| --- | --- | --- | --- | --- | ---: | ---: |
| `reach_top_left` | dominant rule | left / top | `pos_x+pos_y` | `++` | 1 | 0.5 |
| `reach_top_left` | representative top rule | left / top | `pos_x+pos_y` | `+-` | 1 | 0.8 |
| `reach_top_left` | representative top rule | left / top | `pos_x+pos_y` | `-+` | 1 | 0.2 |
| `reach_top_left` | representative top rule | left / top | `pos_x+pos_y` | `++` | 1 | 1 |
| `reach_top_right` | dominant rule | right / top | `pos_x` | `-` | 1 | 0.6 |
| `reach_top_right` | representative top rule | right / top | `pos_x` | `+` | 1 | 0.6 |
| `reach_top_right` | representative top rule | right / top | `pos_x` | `-` | 1 | 0.9 |
| `reach_top_right` | representative top rule | center / top | `pos_x` | `+` | 0.3 | 0.2 |
| `reach_bottom_right` | dominant rule | right / bottom | `pos_x+pos_y` | `--` | 0.5 | 0.3 |
| `reach_bottom_right` | representative top rule | right / bottom | `pos_x+pos_y` | `+-` | 0.7 | 0.1 |
| `reach_bottom_right` | representative top rule | center / top | `pos_x+pos_y` | `-+` | 0.4 | 0.3 |
| `reach_bottom_right` | representative top rule | center / middle | `pos_x+pos_y` | `++` | 0.3 | 0.3 |

### C3. Raw artifacts

All paths are under `artifacts/anfis-semantic-viz/p1-constrained-t3/` on `idlab1`.

- **Task 1.1 Walker:** `tables/walker/` (`main_tables.md`, `consistency.md`, `all_rules.csv`, `appendix_all_rules.md`). Representative median-IQM seeds: `stand` 1030, `walk` 1000, `run` 1000, `flip` 1060.
- **Task 1.1 Maze:** `tables/point_mass_maze_2d/`. Representative seeds: `reach_top_left` 1060, `reach_top_right` 1030, `reach_bottom_right` 1030.
- **Task 1.2:** `task12/task12_o1_alignment.md` and `.csv`.
- **Task 1.3:** `editing/{walker,point_mass_maze_2d}/` (`cells/`, `editing_rows.csv`, `summary.md`).
- **Task 1.4:** `task14/` (`predictors.csv`, `spearman.csv`, `scatter.png`).

## Appendix D: Delivery Checklist, Provenance, and Reproducibility

| Sub-task / delivery | Status | Where |
|---|---|---|
| Task 1.1: multi-seed and cross-domain `IF-THEN` tables | Complete | `tables/` |
| Task 1.2: align O1 masked rules with `IF-THEN` | Complete | `task12/` |
| Task 1.3: multi-seed editing and `point_mass_maze` | Complete | `editing/` |
| Task 1.4: `channel_zero` vs. `rule_zero` criterion | Complete | `task14/` |

| Stage | Expected cells | Finished | Missing |
|---|---:|---:|---:|
| Task 1.2 (CPU) | 4 | 4 | 0 |
| Walker editing | 40 | 40 | 0 |
| Maze editing | 30 | 30 | 0 |

- **Commits:** Walker tables record `a3d14ea`. Task 1.2, Task 1.4, Maze tables, and Maze cells record `386d8f3`. Walker editing cells record a mix of the two. One cell (`run` ft1050) records `git_dirty: true` at `a3d14ea`.
- **Checkpoint check:** the sha256 recorded in all 70 editing cells matches the `constrained_bounded` checkpoint file.
- **Baseline artifacts:** the unconstrained results remain in `artifacts/anfis-semantic-viz/p1/`.

The commands below are reconstructed from the recorded inputs and the CLI of each module. They are not copied from a run log. Run them on `idlab1` from `/mnt/train-data-1-hdd/sam/zero-shot-rl` at commit `386d8f3`.

```bash
export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0
C=artifacts/anfis-mf-constraints/stage3-multidomain
V=artifacts/anfis-semantic-viz
P=$V/p1-constrained-t3
M=zero_shot_rl.analysis.anfis_p1

.venv/bin/python -m $M.align_o1 --anfis-root $C/walker_4d_t3 --o1-dir $V/v2-o1-constrained-t3 \
  --reference-set $V/v2-constrained-t3/reference_set.npz --out $P/task12

for pair in walker:walker_4d_t3 point_mass_maze_2d:maze_2d_t3; do
  D=${pair%:*} R=$C/${pair#*:}
  .venv/bin/python -m $M.run_rollouts --domain $D --anfis-root $R --out $P/rollouts
  .venv/bin/python -m $M.if_then --domain $D --anfis-root $R --rollouts $P/rollouts --out $P/tables
  .venv/bin/python -m $M.run_editing --domain $D --anfis-root $R --out $P/editing
done

.venv/bin/python -m $M.selection_criterion --anfis-root $C/walker_4d_t3 \
  --rollouts $P/rollouts --editing $P/editing/walker --out $P/task14
```
