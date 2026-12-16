# Results: Instant Behavior Switching and Free Q on a Frozen FB Model (v2 Stage A + O1)

- **Author:** Chih-Chung, Chang
- **Date:** 2026-12-14
- **Plans:** [viz-plan.md](viz-plan.md) (v2 Stage A) and [o1-rule-switching-plan.md](o1-rule-switching-plan.md) (O1)
- **Commits:** `a07350f` on `feat/anfis-semantic-viz-v2` (v2 Stage A), `a0db4a6` on `feat/anfis-o1-rule-switching` (O1)
- **Scope:** Walker, 4 tasks (`stand`, `walk`, `run`, `flip`), one best T6.5 ANFIS seed per task, no training or finetuning.
- **Provenance and reproducibility:** see [Appendix D](#appendix-d-delivery-checklist-provenance-and-reproducibility) for artifact paths, checkpoints, and exact commands.
- **Older work:** the v1 rule-table report is archived at [archive-v1/report-v1.md](archive-v1/report-v1.md).

## Summary

**Core question.** Can the ANFIS reward on a frozen FB model be edited at run time, with no retraining, so that (1) behavior switches instantly, at the sensor-channel level (v2) or at the rule level (O1), and (2) the total Q and a per-sensor Q come for free?

**Verdict.** Switching works, and the two levers complement each other. The free Q is exact but not accurate enough, so Stage B (`point_mass_maze`) stays on hold.

- **RQ1, instant switching: conditional yes.** Rule-level zeroing (`rule_zero`) fixes the two tasks where channel zeroing failed (`flip`, `stand`) and strengthens `walk`. Channel zeroing (`channel_zero`) still wins on `run`. Flipping the sign of the rules (`rule_neg`) makes the robot fall on 3 of 4 tasks. The pre-registered O1 flag `direction_confirmed` is false, because `run` under `rule_zero` ends at height 0.78 m, below the 0.85 m gate.
- **RQ2, free Q: no on calibration, yes on exactness.** The per-sensor Q sums to the total Q with error 8.53e-14, far below the 1e-5 gate. The calibration gate 2A fails, since only `run` reaches Spearman $\rho \ge 0.60$ on the total Q.

| Arm | Granularity | CUDA latency | stand (height) | walk (velocity m/s) | run (velocity m/s) | flip (angular momentum) | Safety and posture | Bottom line |
|---|---|---|---|---|---|---|---|---|
| full | none (unedited) | n/a | 1.10 → 1.07 | 1.58 → 1.54 | 1.29 → 1.63 | 2.19 → 3.24 | stays up | Reference behavior |
| channel_zero (v2 1A) | 1 sensor channel | 0.0249 ms | 1.05 → 0.92 | 1.50 → 0.70 | 1.47 → 0.25 | 2.90 → 2.52 | upright 0.30 on stand, otherwise upright ≥ 0.63 | Best on run, weak on flip |
| rule_zero (O1) | rules in a physical firing region | 0.0256 ms | 1.06 → 0.71 | 1.38 → 0.285 | 1.40 → 1.48 | 3.65 → 0.0033 | run height 0.78 m fails the 0.85 m gate | Best on flip, stand, walk |
| rule_neg (O1) | same rules, sign inverted | 0.0256 ms | 1.06 → 0.71 | 1.38 → 0.048 | 1.40 → 1.01 | 3.65 → 0.55 | falls on walk, run, flip | Unsafe, do not use |

Each cell shows the target sensor before the switch (steps 200 to 250) and after it (steps 300 to 500). The switch happens at step 250. The 100k-transition RND rescan that the switch replaces takes 3.624 ms on CUDA.

## Finding Walkthrough

### RQ1: Instant behavior switching at two granularities (v2 1A/1C and O1)

**Idea.** The ANFIS reward splits exactly into pieces, and each piece maps to a latent direction through the frozen backward embedding. Dropping a piece is one matrix-vector product followed by a normalization. The v2 dictionary has one piece per sensor channel. The O1 dictionary has one piece per rule (36 rules), and it switches off the rules whose physical firing center lies in a target region, for example velocity above 0.5 m/s. `[pre-registered]`

**What happened.**

- v2 channel zeroing slowed `run` from 1.47 to 0.25 m/s and `walk` from 1.50 to 0.70 m/s, with the robot upright. It did almost nothing on `flip` (return −1.0%) and it tilted `stand` (upright 0.30).
- O1 `rule_zero` fixed those two gaps. On `flip` the angular momentum fell from 3.65 to 0.0033 while the robot stayed up (height 0.72 m, upright 0.72). On `stand` the robot crouched cleanly (height 1.06 → 0.71 m, upright 0.93). On `walk` the speed fell from 1.38 to 0.285 m/s.
- On `run`, `rule_zero` barely slowed the robot (1.40 → 1.48 m/s) and its height dropped to 0.78 m. That is why `direction_confirmed` is false.
- `rule_neg` (sign inversion) is the safety boundary. It crouches stably on `stand` but the robot falls on `walk` (height 0.30 m), `run` (0.46 m), and `flip` (0.26 m). Binary disabling is safe, sign inversion is not.
- Both levers are one matrix-vector product. The v2 channel switch takes 0.0249 ms on CUDA and the O1 rule switch takes 0.0256 ms, so both run in under 0.03 ms. The v2 channel switch is about 145× faster than rescanning 100k RND transitions (3.624 ms). The O1 gate of 0.05 ms passed. `[pre-registered]`

**Why / catch.** Rule masking breaks the coupling between a rule's firing weight and several sensors, which is what leaves residual behavior on `flip` and `stand` under channel zeroing. `run` goes the other way. The `horizontal_velocity` term t1 ($\mu = -0.17$, $\sigma = 1.38$) covers 81.1% of states, so the linear velocity slope sits inside many broad rules whose mean velocity is below 0.5. The rule mask misses those rules, and zeroing the whole channel is the only handle that removes the slope. This mechanism is read from the membership-function audit and is not an ablation. `(post-hoc / descriptive)`

![O1 comparison grid: target sensor over 500 steps for all four arms](figures/v2-o1/o1_comparison_grid.png)

*Each panel is one task. The x-axis is the episode step (0 to 500) and the switch happens at step 250. The y-axis is the task's target sensor (height for stand, horizontal velocity for walk and run, angular momentum for flip). The four curves are full, channel_zero, rule_zero, and rule_neg, each averaged over 10 episodes and 5 jitter draws.*

### RQ2: Free Q and per-sensor Q (v2 2A and 2B)

**Idea.** The FB forward head gives the total Q as $F(s, a, z)^\top u$. Because $u$ is a sum of per-sensor columns, the same product also gives one Q per sensor, with no extra training. `[pre-registered]`

**What happened.**

- 2B, exact decomposition: the per-sensor Q plus the bias Q equals the total Q to 8.53e-14 over all logged steps. The gate was below 1e-5, so it passes.
- 2A, calibration: Spearman $\rho$ between the predicted total Q and the realized discounted return is 0.622 on `run`, 0.543 on `flip`, 0.433 on `walk`, and 0.297 on `stand`. Only `run` clears $\rho \ge 0.60$, and even `run` fails on its primary sensor channel ($\rho = 0.556$). The 2A gate fails.
- 2B, early warning: of 31 fall events across the 4 tasks, only 6 show a predicted Q drop before the breach. That is too thin to claim a monitor.

**Why / catch.** The decomposition is algebra, so it is exact. The calibration is limited by how well the learned critic tracks returns, and `flip` is the clearest case. Its primary channel (`angmomentum`) has $\rho = -0.103$, so that channel is not a usable handle for the task. A check that drops the last steps of each episode (keeping steps 0 to 750) did not rescue `stand` ($\rho$ 0.297 → 0.261) or `walk` (0.433 → 0.473). That points to critic noise on steady plateaus more than to episode-end truncation. `(post-hoc / descriptive)` This check was run ad hoc and is not saved in the calibration CSV.

![2A scatter summary: predicted Q vs realized return for each task](figures/v2/2a_scatter_summary.png)

*Each panel is one task. The x-axis is the realized discounted return $G_\text{total}$ and the y-axis is the predicted total Q. Each dot is one step from the 20 held-out episodes (20,000 steps per task). The panel title gives Spearman $\rho$ and Pearson $r$.*

![2B early warning: lead time of predicted Q drops before falls](figures/v2/2b_early_warning.png)

*Each marker is one fall event. The y-axis is the lead time in steps between the first predicted drop in Q and the breach (height below 0.5 or upright below 0.3). Most falls have no predicted drop and are not drawn.*

## Concrete Examples

| Example | channel_zero (v2) | rule_zero (O1) | What it shows |
|---|---|---|---|
| flip | angular momentum 2.90 → 2.52, return −1.0% | angular momentum 3.65 → 0.0033, return 210.6 → 150.7 | Rules gate the flip. The channel does not. |
| run | speed 1.47 → 0.25 m/s, height 0.97 m | speed 1.40 → 1.48 m/s, height 0.78 m | The velocity slope hides in broad rules. Only the channel removes it. |
| stand | height 1.05 → 0.92 m, upright 0.30 | height 1.06 → 0.71 m, upright 0.93 | Channel zeroing tilts the robot. Rule zeroing crouches cleanly. |
| walk with rule_neg | not run | speed 1.38 → 0.048 m/s, height 0.30 m, upright −0.75 | Sign inversion does brake, but the robot falls. |

## What This Report Does Not Prove

- **No seed variance.** Each task uses a single best ANFIS seed. Nothing here shows the effect holds for other seeds. The jitter ranges only cover noise on the latent.
- **Stage B is untested.** The `point_mass_maze` stage is on hold because the 2A gate failed. Nothing is claimed beyond clean Walker.
- **The 1B sweep was not run.** The continuous safety-constraint sweep is optional and did not gate Stage B.
- **The rule-versus-channel mechanism is a reading, not an ablation.** The explanation for why `run` favors channel zeroing rests on membership-function coverage numbers. `(post-hoc / descriptive)`
- **Early warning is anecdotal.** Walker falls are few and happen early. 11 to 14 of 20 episodes per task start already down at burn-in and are excluded. With 1 to 3 detections per task, no monitor claim is supported.
- **"Clear" suppression was not frozen numerically.** The 1A verdicts are read from the numbers, and the O1 predicates were frozen before any rollout.

## Appendix A: Setup and implementation details

### Frozen protocol

| Factor | Value |
|---|---|
| Host and GPU | `idlab1` GPU0, inference only, analysis on CPU |
| Repo | `/mnt/train-data-1-hdd/sam/zero-shot-rl` |
| FB checkpoint | `artifacts/runs/fb/walker-T4.1.3.1-zsrl-297/checkpoints/660000.pt`, sha256 `9b194f35…` (matches the expected hash) |
| RND dataset | `datasets/walker/rnd/dataset.npz` (100k transitions, 10k sampled with seed 42 as the reference set) |
| ANFIS checkpoints | One best T6.5 `cmaes_anfis` checkpoint per task, chosen by `best_iqm` over seeds 1000 to 1090, never pooled |
| Seeds and best_iqm | stand 1060 (842.51), walk 1090 (726.21), run 1010 (259.13), flip 1000 (503.57) |
| Episodes | 1A and O1: 10 env seeds (25 to 34), 500 steps, switch at step 250. 2A: 20 env seeds (25 to 44), 1000 steps |
| Jitter protocol | 5 draws, relative jitter 1e-6 on u, seed base 1000. Ranges are min to max of the jitter-draw means |
| Discount | $\gamma = 0.98$ |
| Training or finetuning | None |

### Definitions

- **Channel decomposition (v2).** The first-order ANFIS reward is $r(x) = \sum_k \bar{w}_k \left(\sum_d W_{kd} x_d + b_k\right)$. It splits into per-sensor channels $r_d(x) = \sum_k \bar{w}_k W_{kd} x_d$ plus a bias channel. Each channel projects onto the frozen backward embedding $B(s)$ over the 10k reference transitions to give a column $u_d$. The dictionary is $Z_\text{dict} = [u_1, \ldots, u_D, u_\text{bias}]$.
- **Switching (v2).** $z_w = \sqrt{d_z}\, Z_\text{dict} w / \lVert Z_\text{dict} w \rVert_2$, with the target channel weights in $w$ set to 0 at step 250. 1A suppresses torso_height for `stand`, horizontal_velocity for `walk` and `run`, and torso_upright plus angmomentum for `flip`.
- **Rule decomposition (O1).** $r(x) = \sum_{k=0}^{35} r_k(x)$ with $r_k(x) = \bar{w}_k \left(\sum_d W_{kd} x_d + b_k\right)$. The rule dictionary $Z_\text{rule}$ has one column $u_k$ per rule. The reconstruction error is below 1e-6 on the reference set.
- **Physical firing center.** $\bar{x}_k = \sum_n \bar{w}_k(x_n)\, x_n / \sum_n \bar{w}_k(x_n)$, computed for each active rule ($\sum_n \bar{w}_k > 10^{-3}$). Rules are selected by the firing center, never by term index, because CMA-ES left collapsed and non-monotonic terms.
- **Rule mask.** $m_k = \alpha$ for every selected rule and 1 otherwise. rule_zero uses $\alpha = 0$ and rule_neg uses $\alpha = -1$. The latent is $z = \sqrt{d_z}\, Z_\text{rule} m / \lVert Z_\text{rule} m \rVert_2$.
- **Free Q (2A and 2B).** $Q_\text{total}(s, a) = \bar{F}(s, a, z)^\top u_\text{task}$, with $\bar{F}$ the mean of the twin forward heads. It splits as $\sum_d \bar{F}^\top u_d$ plus a bias term. Targets are discounted returns $G_\text{total}$, $G_\text{true}$, and $G_d$.

### Frozen O1 predicates

These were computed on the reference set before any rollout and were not tuned afterwards.

| Task | Target sensor | Predicate | Selected rules | cos(full, rule_zero) | cos(full, rule_neg) | v2 channel cos |
|---|---|---|---|---|---|---|
| stand | torso_height | mean height > 0.8 m | 12 of 36 | +0.896 | +0.549 | +0.780 |
| walk | horizontal_velocity | mean velocity > 0.5 m/s | 4 of 24 active | +0.782 | −0.814 | +0.980 |
| run | horizontal_velocity | mean velocity > 0.5 m/s | 12 of 36 | +0.862 | +0.370 | +0.924 |
| flip | angmomentum | mean angular momentum > 5.0 | 18 of 36 | +0.411 | −0.900 | +0.970 |

### Pre-registered gates

| Experiment | Gate |
|---|---|
| v2 2A | Spearman $\rho \ge 0.60$ on total Q vs $G_\text{total}$ and on each task's primary sensor channel |
| v2 1A | Clear return and target-sensor suppression after step 250, with `walk` and `run` staying upright. "Clear" is not frozen numerically |
| v2 2B | Max absolute decomposition error below 1e-5 over all logged steps |
| v2 Stage B | Runs only if all three Stage A gates pass. No threshold tuning after seeing results |
| O1 direction | rule_zero strictly beats channel_zero on target reduction for `walk` and `flip`, while `walk` and `run` keep height ≥ 0.85 m and upright ≥ 0.50 |
| O1 safety | Report whether $\alpha = -1$ brakes or falls (height below 0.5 m). $\alpha$ is not tuned post hoc |
| O1 latency | Rule matvec and normalize below 0.05 ms |

Fall threshold for 2B: torso_height below 0.5 or torso_upright below 0.3.

## Appendix B: Pre-registered diagnostic tests and full tables

### O1 head-to-head suppression (full, channel_zero, rule_zero, rule_neg)

`Target` is the task sensor (torso_height for stand, horizontal_velocity for walk and run, angmomentum for flip). Before is the mean over steps 200 to 250 and after is the mean over steps 300 to 500. cos is the cosine similarity of the post-switch latent to full. `[pre-registered]`

| Task | Arm | Predicate | Rules | cos vs full | Return mean (min, max) | Target before | Target after | Height after | Upright after |
|---|---|---|---|---|---|---|---|---|---|
| stand | full | | 0 | 1.000 | 379.2 (357.3, 392.6) | 1.099 | 1.065 | 1.065 | 0.489 |
| stand | channel_zero | | 0 | 0.780 | 349.6 (323.2, 372.0) | 1.051 | 0.918 | 0.918 | 0.301 |
| stand | rule_zero | `torso_height > 0.8` | 12 | 0.896 | 291.6 (284.6, 296.1) | 1.058 | 0.710 | 0.710 | 0.931 |
| stand | rule_neg | `torso_height > 0.8` | 12 | 0.549 | 289.8 (284.5, 292.8) | 1.058 | 0.710 | 0.710 | 0.947 |
| walk | full | | 0 | 1.000 | 327.6 (314.2, 336.7) | 1.577 | 1.542 | 1.072 | 0.759 |
| walk | channel_zero | | 0 | 0.980 | 287.2 (257.9, 304.4) | 1.501 | 0.701 | 1.079 | 0.696 |
| walk | rule_zero | `horizontal_velocity > 0.5` | 4 | 0.782 | 225.5 (208.0, 238.7) | 1.383 | 0.285 | 0.920 | 0.541 |
| walk | rule_neg | `horizontal_velocity > 0.5` | 4 | −0.814 | 153.6 (143.8, 161.9) | 1.383 | 0.048 | 0.302 | −0.751 |
| run | full | | 0 | 1.000 | 96.3 (92.0, 100.2) | 1.289 | 1.627 | 0.884 | 0.623 |
| run | channel_zero | | 0 | 0.924 | 86.5 (77.1, 93.4) | 1.471 | 0.253 | 0.970 | 0.710 |
| run | rule_zero | `horizontal_velocity > 0.5` | 12 | 0.862 | 91.2 (83.9, 96.3) | 1.399 | 1.480 | 0.782 | 0.548 |
| run | rule_neg | `horizontal_velocity > 0.5` | 12 | 0.370 | 64.5 (61.0, 68.7) | 1.399 | 1.012 | 0.460 | −0.069 |
| flip | full | | 0 | 1.000 | 210.6 (204.6, 222.5) | 2.185 | 3.239 | 0.972 | 0.582 |
| flip | channel_zero | | 0 | 0.970 | 208.5 (200.2, 212.1) | 2.901 | 2.518 | 0.942 | 0.629 |
| flip | rule_zero | `angmomentum > 5.0` | 18 | 0.411 | 150.7 (146.9, 159.8) | 3.652 | 0.0033 | 0.724 | 0.724 |
| flip | rule_neg | `angmomentum > 5.0` | 18 | −0.900 | 119.7 (112.7, 129.5) | 3.652 | 0.548 | 0.255 | −0.462 |

Return changes of channel_zero relative to full (v2 1A): stand −7.8%, walk −12.3%, run −10.1%, flip −1.0%. The flip return ranges overlap (204.6 to 222.5 versus 200.2 to 212.1), so that −1.0% is not separable from jitter. The flip suppression targets torso_upright and angmomentum together, yet angmomentum fell only 13% (2.901 → 2.518). A likely reason is that the flip rules rely on height and bias more than on a linear angmomentum term. `(post-hoc / descriptive)`

### Switching latency (v2 1C and O1)

`[pre-registered]`

| Experiment | Device | Method | Repeats | Median (ms) | p95 (ms) | Speedup or gate |
|---|---|---|---|---|---|---|
| v2 1C | CUDA | Full RND scan plus B(s) | 50 | 3.624 | 3.648 | 1× |
| v2 1C | CUDA | $Z_\text{dict} w$ plus normalize | 1000 | 0.0249 | 0.0261 | 145.8× |
| v2 1C | CPU | Full RND scan plus B(s) | 5 | 78.46 | 82.50 | 1× |
| v2 1C | CPU | $Z_\text{dict} w$ plus normalize | 1000 | 0.00864 | 0.00932 | 9,081× |
| O1 | CUDA | `u_rules_matvec_normalize` | 1000 | 0.0256 | 0.0322 | under 0.05 ms, yes |
| O1 | CPU | `u_rules_matvec_normalize` | 1000 | 0.0093 | 0.0097 | under 0.05 ms, yes |

This is latency only. The CPU baseline has just 5 repeats. O1 rule reconstruction error across tasks is at most 9.54e-7 for the reward sum and at most 5.25e-6 for the latent.

### v2 2A calibration

20 held-out episodes (env seeds 25 to 44), 20,000 steps per task. Primary channel is the suppressed target sensor of 1A (`angmomentum` for `flip`). `[pre-registered]`

| Task | $\rho$ total vs $G_\text{total}$ | $r$ | $\rho$ total vs $G_\text{true}$ | Primary channel | $\rho$ primary | Gate |
|---|---|---|---|---|---|---|
| stand | 0.297 | 0.504 | 0.314 | `torso_height` | 0.165 | fail |
| walk | 0.433 | 0.517 | 0.383 | `horizontal_velocity` | 0.426 | fail |
| run | 0.622 | 0.724 | 0.592 | `horizontal_velocity` | 0.556 | fail (primary) |
| flip | 0.543 | 0.676 | 0.479 | `angmomentum` | −0.103 | fail |

`run` passes on total but fails on its primary channel, so the 2A gate fails overall. The tail-exclusion check (steps 0 to 750) gave stand 0.261 and walk 0.473. It is not saved in `calibration.csv`. `(post-hoc / descriptive)`

### v2 2B decomposition and early warning

Max decomposition error is 8.53e-14 over all logged steps (per-episode errors 1.1e-14 to 8.5e-14). Fall means torso_height below 0.5 or torso_upright below 0.3, over 20 episodes per task, from `lead_time.csv`. `[pre-registered]`

| Task | Already down at burn-in (excluded) | Fall events | Predicted drop before breach | Lead time (steps) |
|---|---|---|---|---|
| stand | 14 | 6 | 1 | 50 |
| walk | 11 | 9 | 1 | 26 |
| run | 11 | 9 | 1 | 50 |
| flip | 13 | 7 | 3 | 50, 39, 5 |

Most fall events breach within roughly the first 20 to 75 steps and have no predicted drop recorded. With 1 to 3 detections per task, no early-warning claim is supported. `(post-hoc / descriptive)`

### v2 1A suppression table

10 episodes (env seeds 25 to 34) times 5 jitter draws. Target mean before is steps 200 to 250 and after is steps 300 to 500. `[pre-registered]`

| Task | Suppressed channel(s) | Full return (range) | Suppressed return (range) | $\Delta$ return | Target before → after | Height / upright after |
|---|---|---|---|---|---|---|
| stand | `torso_height` | 379.2 (357.3 to 392.6) | 349.6 (323.2 to 372.0) | −7.8% | height 1.051 → 0.918 | 0.918 / 0.301 |
| walk | `horizontal_velocity` | 327.6 (314.2 to 336.7) | 287.2 (257.9 to 304.4) | −12.3% | velocity 1.501 → 0.701 | 1.079 / 0.696 |
| run | `horizontal_velocity` | 96.3 (92.0 to 100.2) | 86.5 (77.1 to 93.4) | −10.1% | velocity 1.471 → 0.253 | 0.970 / 0.710 |
| flip | `torso_upright` + `angmomentum` | 210.6 (204.6 to 222.5) | 208.5 (200.2 to 212.1) | −1.0% | angmomentum 2.901 → 2.518 | 0.942 / 0.629 |

The walk upright of 0.696 is just under 0.70.

### Gate verdicts

| Experiment | Check | Result | Verdict |
|---|---|---|---|
| v2 2A | $\rho \ge 0.60$ on total and primary channel | only run total passes (0.622), no primary channel passes | **fail** |
| v2 1A | clear return and target suppression, walk and run upright | walk and run yes, stand partial, flip weak | pass (descriptive) |
| v2 2B | decomposition error below 1e-5 | 8.53e-14 | **pass** |
| v2 1C | latency only | 145.8× CUDA, 9,081× CPU | descriptive |
| v2 Stage A | all three gates | 2A fails | Stage B held |
| O1 | `rule_zero_beats_channel_zero_walk` | pass | pass |
| O1 | `rule_zero_beats_channel_zero_flip` | pass | pass |
| O1 | `walk_upright_ok` | pass (0.92 m, 0.54) | pass |
| O1 | `run_upright_ok` | fail (0.78 m below 0.85 m) | **fail** |
| O1 | `direction_confirmed` | false | **false** |
| O1 | latency below 0.05 ms | 0.0256 ms CUDA, 0.0093 ms CPU | pass |
| O1 | rule_neg safety | no fall on stand, fell on walk (0.30 m), run (0.46 m), flip (0.26 m) | unsafe |

Engineering takeaway: channel-level and rule-level dictionaries are complementary levers, both under 0.03 ms with zero retraining. Rule masking breaks non-linear antecedent coupling (walk, flip, stand). Channel masking removes linear slopes spread across broad rules (run). Binary disable ($\alpha = 0$) is safe. Sign inversion ($\alpha = -1$) causes locomotion falls. The mechanism wording is `(post-hoc / descriptive)`.

## Appendix C: Membership function audit and per-task figures

### mf_audit.csv key findings

Source: `mf_audit.csv` (z-scored means $\mu$, widths $\sigma$, dominance fraction dom_frac, term-order monotonicity per sensor). The full 38-row table is in the CSV. These rows drive the verdict. `[pre-registered]`

| Task | Sensor | Finding |
|---|---|---|
| walk | horizontal_velocity | non-monotonic order, term 0 collapsed ($\sigma = 0.090$, dom_frac = 0.006), term 2 dominates (0.673) |
| walk | angmomentum | non-monotonic, term 1 dominates (0.994, $\sigma = 5.83$), term 0 dom_frac = 0.006 |
| walk | torso_height | term 1 dominates (1.0), terms 0 and 2 collapsed ($\sigma = 0.106$ and 0.368, dom_frac = 0) |
| run | torso_height | non-monotonic order, three terms share coverage (0.36, 0.29, 0.35) |
| run | horizontal_velocity | monotonic, term 1 ($\mu = -0.17$, $\sigma = 1.38$) covers 0.811, term 0 dom_frac = 0.022 |
| stand | torso_upright | term 0 dominates (1.0), term 1 unused (0.0) |
| stand | torso_height | monotonic, coverage 0.50, 0.38, 0.13 |
| flip | all sensors | monotonic, no collapsed term (angmomentum term 0 $\sigma = 0.178$, narrow but dom_frac = 0.249) |

The 81.1% coverage of the run velocity term is the basis for the rule-versus-channel reading in the main body. `(post-hoc / descriptive)`

### v2 1A suppression timelines

![1A suppression grid](figures/v2/1a_suppression_grid.png)

| stand | walk |
|---|---|
| ![1A stand](figures/v2/1a_suppression_stand.png) | ![1A walk](figures/v2/1a_suppression_walk.png) |
| **run** | **flip** |
| ![1A run](figures/v2/1a_suppression_run.png) | ![1A flip](figures/v2/1a_suppression_flip.png) |

### v2 2A scatter plots

| stand | walk |
|---|---|
| ![2A stand](figures/v2/2a_scatter_stand.png) | ![2A walk](figures/v2/2a_scatter_walk.png) |
| **run** | **flip** |
| ![2A run](figures/v2/2a_scatter_run.png) | ![2A flip](figures/v2/2a_scatter_flip.png) |

### v2 2B Q decomposition timelines

| run | walk |
|---|---|
| ![2B run](figures/v2/2b_q_decomp_run.png) | ![2B walk](figures/v2/2b_q_decomp_walk.png) |
| **stand** | **flip** |
| ![2B stand](figures/v2/2b_q_decomp_stand.png) | ![2B flip](figures/v2/2b_q_decomp_flip.png) |

The horizontal_velocity Q drops at step 250 in `run` and `walk`.

### O1 per-task comparison panels

| stand | walk |
|---|---|
| ![O1 stand](figures/v2-o1/o1_comparison_stand.png) | ![O1 walk](figures/v2-o1/o1_comparison_walk.png) |
| **run** | **flip** |
| ![O1 run](figures/v2-o1/o1_comparison_run.png) | ![O1 flip](figures/v2-o1/o1_comparison_flip.png) |

## Appendix D: Delivery checklist, provenance and reproducibility

### Delivery checklist

| Sub-task / delivery | Status | Where |
|---|---|---|
| v2 1A suppression table, figures, videos | done | Appendix B, `artifacts/anfis-semantic-viz/v2/1a/` |
| v2 1C latency | done | Appendix B, `1c/latency.csv` |
| v2 2A calibration | done, gate failed | Appendix B, `2a/calibration.csv` |
| v2 2B decomposition and lead time | done | Appendix B, `2b/lead_time.csv` |
| v2 1B safety sweep | not run (optional) | n/a |
| v2 Stage B (`point_mass_maze`) | held | Summary |
| O1 membership function audit | done | Appendix C, `mf_audit.csv` |
| O1 rule_zero and rule_neg head-to-head | done | Appendix B, `o1_suppression_table.csv` |
| O1 latency | done | Appendix B, `latency.csv` |

### Run status

| Arm | finished | running | missing | expected |
|---|---|---|---|---|
| v2 1A (suppression, 4 tasks) | 4 | 0 | 0 | 4 |
| v2 1C (latency, CUDA and CPU) | 2 | 0 | 0 | 2 |
| v2 2A (calibration, 4 tasks) | 4 | 0 | 0 | 4 |
| v2 2B (Q decomposition, 4 tasks) | 4 | 0 | 0 | 4 |
| v2 Stage B (`point_mass_maze`) | 0 | 0 | 0 | held |
| O1 rule_zero (4 tasks) | 4 | 0 | 0 | 4 |
| O1 rule_neg (4 tasks) | 4 | 0 | 0 | 4 |
| O1 latency (CUDA and CPU) | 2 | 0 | 0 | 2 |
| O1 mf_audit (4 tasks) | 4 | 0 | 0 | 4 |

Operational notes:

- v2 ran once at commit `a07350f` (`git_dirty: false`) and O1 ran once at commit `a0db4a6` (clean worktree), both on `idlab1` GPU0 as planned. No resumes, cancellations, or deviations.
- O1 re-evaluated full and channel_zero in the same run (env seeds 25 to 34, 5 jitter draws, relative jitter 1e-6) from the v2 dictionary.
- 1B (optional safety sweep) was not run and does not gate Stage B.
- v1 artifacts under `artifacts/anfis-semantic-viz/` are untouched. In `docs/`, v1 files moved to `archive-v1/`.

### Provenance

- Frozen FB checkpoint sha256: `9b194f3546a8377ce8d918c1f4512571b1123166333d6dd3948b71cc48bc31a8` (matches the expected hash).
- ANFIS checkpoints (single best T6.5 seed per task): stand 1060, walk 1090, run 1010, flip 1000. Path pattern: `artifacts/T6.5-more-env/dicos-zsrl-t65/runs/cmaes_anfis_walker_clean_ft<seed>/out/cmaes_anfis_walker_clean_ft<seed>/models/<task>_best.pt`.
- v2 artifacts: `artifacts/anfis-semantic-viz/v2/` with `manifest.json`, `1a/suppression_table.csv`, `1c/latency.csv`, `2a/calibration.csv`, `2b/lead_time.csv`, and `reference_set.npz`.
- O1 artifacts: `artifacts/anfis-semantic-viz/v2-o1/` with `manifest.json`, `o1_suppression_table.csv`, `mf_audit.csv`, `latency.csv`.
- Figures are PNG mirrors in `figures/v2/` and `figures/v2-o1/`. Videos stay under `artifacts/` and are not in git.
- v2 videos (full until step 250, then suppressed): `artifacts/anfis-semantic-viz/v2/1a/videos/1a_{stand,walk,run,flip}_mid_episode.mp4`.
- O1 videos: `artifacts/anfis-semantic-viz/v2-o1/videos/o1_{stand,walk,run,flip}_{rule_zero,rule_neg}.mp4` (8 files).

### Reproduce

Run both on `idlab1` from `/mnt/train-data-1-hdd/sam/zero-shot-rl`. O1 needs the v2 output directory first.

```bash
# v2 Stage A (1A, 1C, 2A, 2B), idlab1 GPU0
MUJOCO_GL=egl uv run python -m zero_shot_rl.analysis.anfis_safety_v2.run_stage_a \
  --out artifacts/anfis-semantic-viz/v2 --device cuda:0

# O1 rule-level switching
MUJOCO_GL=egl uv run python -m zero_shot_rl.analysis.anfis_safety_v2.run_o1 \
  --v2-dir artifacts/anfis-semantic-viz/v2 --out artifacts/anfis-semantic-viz/v2-o1 --device cuda:0
```
