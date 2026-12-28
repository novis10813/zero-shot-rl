# Results: Instant Behavior Switching and Free Q on a Frozen FB Model (v2 Stage A + O1)

- **Author:** Chih-Chung, Chang
- **Date:** 2026-12-28 (refresh of the 2026-12-14 report on `constrained_bounded` checkpoints)
- **Plans:** [viz-plan.md](viz-plan.md) (v2 Stage A) and [o1-rule-switching-plan.md](o1-rule-switching-plan.md) (O1)
- **Code commit:** `f8e4733` for both runs, clean worktree
- **Scope:** Walker, 4 tasks (`stand`, `walk`, `run`, `flip`), one best `constrained_bounded` ANFIS seed per task (3 terms per sensor, 81 rules), no training or finetuning. The plans' protocol and gates are unchanged. The checkpoints changed after the first results were known.
- **Provenance and reproducibility:** see [Appendix D](#appendix-d-delivery-checklist-provenance-and-reproducibility) for artifact paths, checkpoints, and exact commands.
- **Older work:** the v1 rule-table report is archived at [archive-v1/report-v1.md](archive-v1/report-v1.md).

## Summary

**Core question.** Can the ANFIS reward on a frozen FB model be edited at run time, with no retraining, so that (1) behavior switches instantly, at the sensor-channel level (v2) or at the rule level (O1), and (2) the total Q and a per-sensor Q come for free?

**Verdict.** Switching works on some tasks. The free Q is exact but not accurate enough, so Stage B (`point_mass_maze`) stays on hold.

- **RQ1, instant switching: conditional yes.** Rule-level zeroing (`rule_zero`) nearly stops `run` and crouches `stand`. It slows `walk` about as much as channel zeroing (`channel_zero`). Its effect on `flip` is partial and leaves the robot tilted. `channel_zero` has a clear effect only on `walk`. The O1 flag `direction_confirmed` is false, because `rule_zero` reduces `walk` speed slightly less than `channel_zero` does.
- **RQ2, free Q: no on calibration, yes on exactness.** The per-sensor Q sums to the total Q with error 5.68e-14, below the 1e-5 gate. The calibration gate 2A fails on all 4 tasks.

| Arm | Granularity | CUDA latency | stand (height m) | walk (velocity m/s) | run (velocity m/s) | flip (angular momentum) | Falls | Bottom line |
|---|---|---|---|---|---|---|---|---|
| full | unedited | n/a | 0.89 → 0.94 | 1.63 → 1.64 | 2.18 → 1.83 | 3.22 → 3.37 | none | Reference behavior |
| channel_zero | 1 sensor channel (2 on flip) | 0.0262 ms | 1.00 → 0.93 | 1.54 → 0.56 | 1.79 → 1.46 | 3.27 → 2.95 | none | Clear on walk only |
| rule_zero | rules in a physical firing region | 0.0255 ms | 1.02 → 0.73 | 1.52 → 0.57 | 1.77 → 0.02 | 3.55 → 2.00 | none | Best on run and stand |
| rule_neg | same rules, sign inverted | 0.0255 ms | 1.02 → 0.71 | 1.52 → 0.29 | 1.77 → 0.02 | 3.55 → 4.06 | walk, run, flip | Unsafe, do not use |

Each cell shows the target sensor before the switch (steps 200 to 250) and after it (steps 300 to 500). The switch happens at step 250. A fall is a mean torso height below 0.5 m after the switch. The `full` cells come from 1 jitter draw and the other cells average 5 draws, so compare the after values across arms with care.

## Finding Walkthrough

### RQ1: Instant behavior switching at two granularities (v2 1A/1C and O1)

**Idea.** The ANFIS reward splits exactly into pieces, and each piece maps to a latent direction through the frozen backward embedding. Dropping a piece is one matrix-vector product followed by a normalization. The v2 dictionary has one piece per sensor channel. The O1 dictionary has one piece per rule (81 rules), and it switches off the rules whose physical firing center lies in a target region, for example velocity above 0.5 m/s. `[pre-registered]`

**What happened.**

- `run` shows the largest difference between the two levers. `rule_zero` takes the speed from 1.77 to 0.02 m/s with height 0.95 m and upright 0.70. `channel_zero` only reaches 1.46 m/s, against 1.83 m/s for `full`.
- On `stand`, `rule_zero` crouches the robot (height 0.73 m, upright 0.96). `channel_zero` ends at 0.93 m, which is where `full` ends (0.94 m).
- On `walk`, both levers work. The reduction is 0.95 m/s for `rule_zero` and 0.98 m/s for `channel_zero`.
- On `flip`, `rule_zero` cuts angular momentum from 3.55 to 2.00, but height falls to 0.67 m and upright to 0.20. That is not a clean stop.
- `rule_neg` (sign inversion) is the safety boundary. It crouches stably on `stand`, but the robot falls on `walk` (height 0.47 m), `run` (0.35 m), and `flip` (0.42 m).
- Both levers take about 0.026 ms on CUDA. The v2 channel switch is 163× faster than rescanning 100k RND transitions (4.27 ms). The O1 gate of 0.05 ms passed. `[pre-registered]`

**Why / catch.** The `walk` gate failure is a difference of 0.03 m/s. Arms that share one latent before the switch still differ by up to 0.41 m/s on `run` in the pre-switch window, because tiny latent differences make the trajectories diverge. Read the `walk` result as a tie, not as evidence that channels beat rules. `(post-hoc / descriptive)` We have no tested explanation for why `channel_zero` barely moves `run`.

![O1 comparison grid: target sensor over 500 steps for all four arms](figures/v2-o1/o1_comparison_grid.png)

*Each panel is one task. The x-axis is the episode step (0 to 500) and the dashed line marks the switch at step 250. The y-axis is the target sensor (height for stand, horizontal velocity for walk and run, angular momentum for flip). The curves are full, channel_zero, rule_zero, and rule_neg. Each is the mean over 10 env seeds of the first jitter draw, with a one standard deviation band.*

### RQ2: Free Q and per-sensor Q (v2 2A and 2B)

**Idea.** The FB forward head gives the total Q as $F(s, a, z)^\top u$. Because $u$ is a sum of per-sensor columns, the same product also gives one Q per sensor, with no extra training. `[pre-registered]`

**What happened.**

- 2B, exact decomposition: the per-sensor Q plus the bias Q equals the total Q to 5.68e-14 over all logged steps. The gate was below 1e-5, so it passes.
- 2A, calibration: Spearman $\rho$ between the predicted total Q and the realized discounted return is 0.497 on `run`, 0.443 on `stand`, 0.402 on `walk`, and 0.362 on `flip`. No task reaches $\rho \ge 0.60$. The primary sensor channel is near zero on `run` (−0.012) and `flip` (0.031).
- 2B, early warning: of 34 fall events across the 4 tasks, only 7 show a predicted Q drop before the breach. That is too thin to claim a monitor.

**Why / catch.** The decomposition is algebra, so it is exact. The calibration depends on how well the learned critic tracks returns, and it does not track them well enough here. A per-sensor Q with $\rho$ near zero is not a usable handle for that sensor.

![2A scatter summary: predicted Q vs realized return for each task](figures/v2/2a_scatter_summary.png)

*Each panel is one task. The x-axis is the predicted total Q and the y-axis is the realized discounted return $G_\text{total}$. Each dot is one step from the 20 held-out episodes (a 4,000-point sample). The panel title gives Spearman $\rho$ and Pearson $r$.*

![2B early warning: lead time of predicted Q drops and event-aligned Q](figures/v2/2b_early_warning.png)

*Left: lead time in steps between the first predicted Q drop and the breach (height below 0.5 or upright below 0.3), for falls that have a predicted drop. Right: predicted total Q around the breach, in standard deviations of its baseline, averaged over falls with enough history before the breach (n in the legend).*

## Concrete Examples

| Example | channel_zero (v2) | rule_zero (O1) | What it shows |
|---|---|---|---|
| run | speed 1.79 → 1.46 m/s, return −1.0% | speed 1.77 → 0.02 m/s, height 0.95 m | Rules stop the run. The channel does not. |
| stand | height 1.00 → 0.93 m | height 1.02 → 0.73 m, upright 0.96 | Rule zeroing crouches cleanly. |
| walk | speed 1.54 → 0.56 m/s | speed 1.52 → 0.57 m/s | The two levers tie. |
| flip | angular momentum 3.27 → 2.95 | angular momentum 3.55 → 2.00, upright 0.20 | Neither gives a clean stop. |

## Change from the Unconstrained Baseline

The first version of this report used unconstrained checkpoints with 3,2,3,2 terms (36 rules). This refresh uses `constrained_bounded` checkpoints with 3,3,3,3 terms (81 rules), which keep membership centers ordered and widths bounded. Seeds, rule counts, and weights all differ, so no change below can be attributed to the constraint alone. `(post-hoc / descriptive)`

| Quantity | Unconstrained 3,2,3,2 | Constrained 3,3,3,3 |
|---|---|---|
| Task and sensor pairs with non-ordered terms | 3 of 16 | 0 of 16 |
| run `rule_zero` speed (m/s) | 1.40 → 1.48 | 1.77 → 0.02 |
| flip `rule_zero` angular momentum | 3.65 → 0.0033 | 3.55 → 2.00 |
| walk `rule_zero` beats `channel_zero` | yes | no (tie) |
| Best 2A total $\rho$ | 0.622 (run) | 0.497 (run) |
| `direction_confirmed` | false (run height) | false (walk reduction) |

## What This Report Does Not Prove

- **No seed variance.** Each task uses a single best ANFIS seed. The jitter ranges only cover noise on the latent. The 10-seed check is in the [Priority 1 report](p1-explainability-editing-report.md), and it confirms rule editing against a random mask on 1 of 4 Walker tasks.
- **Not a fresh pre-registration.** The gates were frozen before the first run, but this refresh changes checkpoints after those results were known.
- **Stage B is untested.** The `point_mass_maze` stage is on hold because the 2A gate failed. Nothing is claimed beyond clean Walker.
- **The 1B sweep was not run.** The continuous safety-constraint sweep is optional and did not gate Stage B.
- **Early warning is anecdotal.** 11 to 12 of 20 episodes per task start already down at burn-in and are excluded. Each task has 1 or 2 detections.
- **"Clear" suppression was not frozen numerically.** The 1A verdicts are read from the numbers.

## Appendix A: Setup and implementation details

### Frozen protocol

| Factor | Value |
|---|---|
| Host and GPU | `idlab1`, device `cuda:0`, inference only |
| Repo | `/mnt/train-data-1-hdd/sam/zero-shot-rl` |
| FB checkpoint | `artifacts/runs/fb/walker-T4.1.3.1-zsrl-297/checkpoints/660000.pt`, sha256 `9b194f35…` (matches the expected hash) |
| RND dataset | `datasets/walker/rnd/dataset.npz` (100k transitions, 10k sampled with seed 42 as the reference set) |
| ANFIS checkpoints | `constrained_bounded` `walker_4d_t3`, 3,3,3,3 terms, 81 rules, one checkpoint per task chosen by `best_iqm` over seeds 1000 to 1090 |
| Seeds and best_iqm | stand 1000 (855.83), walk 1060 (747.10), run 1070 (272.85), flip 1090 (546.48) |
| Episodes | 1A and O1: 10 env seeds (25 to 34), 500 steps, switch at step 250. 2A: 20 env seeds (25 to 44), 1000 steps |
| Jitter protocol | 5 draws, relative jitter 1e-6 on u, seed base 1000. Ranges are min to max of the jitter-draw means |
| Discount | $\gamma = 0.98$ |
| Training or finetuning | None |

### Definitions

- **Channel decomposition (v2).** The first-order ANFIS reward is $r(x) = \sum_k \bar{w}_k \left(\sum_d W_{kd} x_d + b_k\right)$. It splits into per-sensor channels $r_d(x) = \sum_k \bar{w}_k W_{kd} x_d$ plus a bias channel. Each channel projects onto the frozen backward embedding $B(s)$ over the 10k reference transitions to give a column $u_d$. The dictionary is $Z_\text{dict} = [u_1, \ldots, u_D, u_\text{bias}]$.
- **Switching (v2).** $z_w = \sqrt{d_z}\, Z_\text{dict} w / \lVert Z_\text{dict} w \rVert_2$, with the target channel weights in $w$ set to 0 at step 250. 1A suppresses torso_height for `stand`, horizontal_velocity for `walk` and `run`, and torso_upright plus angmomentum for `flip`.
- **Rule decomposition (O1).** $r(x) = \sum_{k=0}^{80} r_k(x)$ with $r_k(x) = \bar{w}_k \left(\sum_d W_{kd} x_d + b_k\right)$. The rule dictionary $Z_\text{rule}$ has one column $u_k$ per rule.
- **Physical firing center.** $\bar{x}_k = \sum_n \bar{w}_k(x_n)\, x_n / \sum_n \bar{w}_k(x_n)$, computed for each active rule ($\sum_n \bar{w}_k > 10^{-3}$). Rules are selected by the firing center, not by term index.
- **Rule mask.** $m_k = \alpha$ for every selected rule and 1 otherwise. rule_zero uses $\alpha = 0$ and rule_neg uses $\alpha = -1$. The latent is $z = \sqrt{d_z}\, Z_\text{rule} m / \lVert Z_\text{rule} m \rVert_2$.
- **Free Q (2A and 2B).** $Q_\text{total}(s, a) = \bar{F}(s, a, z)^\top u_\text{task}$, with $\bar{F}$ the mean of the twin forward heads. It splits as $\sum_d \bar{F}^\top u_d$ plus a bias term. Targets are discounted returns $G_\text{total}$, $G_\text{true}$, and $G_d$.

### Frozen O1 predicates

The predicates are frozen in code. The selected rules are computed on the reference set.

| Task | Predicate on firing center | Selected rules (of 81) | cos rule_zero | cos rule_neg | cos channel_zero |
| --- | --- | --- | --- | --- | --- |
| stand | `torso_height > 0.8` | 50 | 0.566 | −0.161 | 0.964 |
| walk | `horizontal_velocity > 0.5` | 54 | 0.867 | 0.035 | 0.893 |
| run | `horizontal_velocity > 0.5` | 27 | 0.858 | −0.242 | 0.980 |
| flip | `angmomentum > 5.0` | 27 | 0.624 | −0.500 | 0.880 |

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

| Task | Arm | Rules | cos vs full | Return mean (min, max) | Target before | Target after | Height after | Upright after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| stand | full | 0 | 1.000 | 355.4 (329.9, 386.1) | 0.889 | 0.940 | 0.940 | 0.516 |
| stand | channel_zero | 0 | 0.964 | 343.0 (316.6, 379.6) | 1.001 | 0.934 | 0.934 | 0.506 |
| stand | rule_zero | 50 | 0.566 | 285.5 (276.8, 296.1) | 1.019 | 0.730 | 0.730 | 0.960 |
| stand | rule_neg | 50 | −0.161 | 280.8 (273.4, 292.8) | 1.019 | 0.705 | 0.705 | 0.942 |
| walk | full | 0 | 1.000 | 353.1 (337.5, 366.2) | 1.625 | 1.644 | 1.082 | 0.796 |
| walk | channel_zero | 0 | 0.893 | 293.5 (273.8, 307.4) | 1.543 | 0.564 | 1.058 | 0.716 |
| walk | rule_zero | 54 | 0.867 | 285.8 (271.8, 297.4) | 1.521 | 0.574 | 1.020 | 0.728 |
| walk | rule_neg | 54 | 0.035 | 185.9 (175.9, 197.2) | 1.521 | 0.285 | 0.469 | −0.424 |
| run | full | 0 | 1.000 | 119.0 (110.4, 126.3) | 2.177 | 1.831 | 0.990 | 0.765 |
| run | channel_zero | 0 | 0.980 | 117.8 (105.9, 130.7) | 1.789 | 1.464 | 1.029 | 0.704 |
| run | rule_zero | 27 | 0.858 | 99.4 (93.0, 101.7) | 1.768 | 0.022 | 0.950 | 0.696 |
| run | rule_neg | 27 | −0.242 | 60.7 (58.5, 62.4) | 1.768 | 0.016 | 0.353 | −0.943 |
| flip | full | 0 | 1.000 | 255.6 (223.0, 279.6) | 3.221 | 3.369 | 1.083 | 0.803 |
| flip | channel_zero | 0 | 0.880 | 245.0 (233.6, 256.4) | 3.265 | 2.954 | 1.077 | 0.825 |
| flip | rule_zero | 27 | 0.624 | 174.2 (162.2, 187.4) | 3.549 | 1.997 | 0.672 | 0.203 |
| flip | rule_neg | 27 | −0.500 | 147.3 (137.2, 157.9) | 3.549 | 4.061 | 0.423 | −0.336 |

In the `full` rows, the return averages 5 jitter draws but the four sensor columns come from draw 0 only. `run_o1.py` reads them from the saved v2 `full_sensors` array. The first report had the same behavior.

The same draw-0 trajectories give a like-for-like comparison. All arms share the latent before step 250 up to floating-point error, yet the pre-switch window already differs between the v2 and O1 runs (for example 2.18 versus 1.81 m/s on `run`). The draw-0 post-switch `run` speeds are 1.83 (full), 1.78 (channel_zero), 0.31 (rule_zero), and 0.01 m/s (rule_neg). `(post-hoc / descriptive)`

### Switching latency (v2 1C and O1)

`[pre-registered]`

| Experiment | Device | Method | Repeats | Median (ms) | p95 (ms) | Speedup or gate |
| --- | --- | --- | --- | --- | --- | --- |
| v2 1C | CUDA | Full RND scan plus B(s) | 50 | 4.2736 | 4.6602 | 1× |
| v2 1C | CUDA | $Z_\text{dict} w$ plus normalize | 1000 | 0.0262 | 0.0386 | 163× |
| v2 1C | CPU | Full RND scan plus B(s) | 5 | 173.2423 | 174.0932 | 1× |
| v2 1C | CPU | $Z_\text{dict} w$ plus normalize | 1000 | 0.0088 | 0.0122 | 19,731× |
| O1 | CPU | `u_rules_matvec_normalize` | 1000 | 0.0095 | 0.0098 | under 0.05 ms, yes |
| O1 | CUDA | `u_rules_matvec_normalize` | 1000 | 0.0255 | 0.0322 | under 0.05 ms, yes |

This is latency only. The CPU baseline has just 5 repeats. O1 rule reconstruction error across tasks is at most 1.43e-6 for the reward sum and at most 5.96e-6 for the latent.

### v2 2A calibration

20 held-out episodes (env seeds 25 to 44), 20,000 steps per task. Primary channel is the suppressed target sensor of 1A (`angmomentum` for `flip`). `[pre-registered]`

| Task | $\rho$ total vs $G_\text{total}$ | $r$ | $\rho$ total vs $G_\text{true}$ | Primary channel | $\rho$ primary | Gate |
| --- | --- | --- | --- | --- | --- | --- |
| stand | 0.443 | 0.622 | 0.457 | `torso_height` | 0.421 | fail |
| walk | 0.402 | 0.415 | 0.334 | `horizontal_velocity` | 0.507 | fail |
| run | 0.497 | 0.518 | 0.457 | `horizontal_velocity` | −0.012 | fail |
| flip | 0.362 | 0.412 | 0.306 | `angmomentum` | 0.031 | fail |

Spearman $\rho$ of each channel Q against its channel return:

| Task | `torso_height` | `torso_upright` | `horizontal_velocity` | `angmomentum` | `bias` |
| --- | --- | --- | --- | --- | --- |
| stand | 0.421 | 0.179 | 0.117 | −0.151 | 0.461 |
| walk | 0.405 | −0.300 | 0.507 | 0.069 | 0.533 |
| run | 0.550 | 0.493 | −0.012 | 0.201 | 0.336 |
| flip | 0.392 | 0.354 | 0.345 | 0.031 | 0.311 |

### v2 2B decomposition and early warning

Max decomposition error is 5.68e-14 over all logged steps (per-task maxima 1.42e-14 to 5.68e-14). Fall means torso_height below 0.5 or torso_upright below 0.3, over 20 episodes per task, from `lead_time.csv`. `[pre-registered]`

| Task | Already down at burn-in (excluded) | Fall events | Predicted drop before breach | Lead time (steps) |
| --- | --- | --- | --- | --- |
| stand | 11 | 9 | 2 | 29, 45 |
| walk | 12 | 8 | 2 | 18, 37 |
| run | 11 | 9 | 2 | 48, 30 |
| flip | 12 | 8 | 1 | 24 |

With 1 or 2 detections per task, no early-warning claim is supported. `(post-hoc / descriptive)`

### v2 1A suppression table

10 episodes (env seeds 25 to 34) times 5 jitter draws. Target before is steps 200 to 250 and after is steps 300 to 500, both on the suppressed arm. `[pre-registered]`

| Task | Suppressed channel(s) | Full return (range) | Suppressed return (range) | $\Delta$ return | Target before → after | Height / upright after |
| --- | --- | --- | --- | --- | --- | --- |
| stand | `torso_height` | 355.4 (329.9 to 386.1) | 343.0 (316.6 to 379.6) | −3.5% | height 1.001 → 0.934 | 0.934 / 0.506 |
| walk | `horizontal_velocity` | 353.1 (337.5 to 366.2) | 293.5 (273.8 to 307.4) | −16.9% | velocity 1.543 → 0.564 | 1.058 / 0.716 |
| run | `horizontal_velocity` | 119.0 (110.4 to 126.3) | 117.8 (105.9 to 130.7) | −1.0% | velocity 1.789 → 1.464 | 1.029 / 0.704 |
| flip | `torso_upright` + `angmomentum` | 255.6 (223.0 to 279.6) | 245.0 (233.6 to 256.4) | −4.2% | angmomentum 3.265 → 2.954 | 1.077 / 0.825 |

Only the `walk` return ranges are disjoint. The `stand`, `run`, and `flip` ranges overlap, so those return drops are not separable from jitter. Against `full` after the switch (draw 0), `walk` velocity drops from 1.644 to 0.564 and `run` from 1.831 to 1.464. `stand` height (0.940 versus 0.934) barely moves and `flip` angular momentum (3.369 versus 2.954) moves little. `(post-hoc / descriptive)`

### Gate verdicts

| Experiment | Check | Result | Verdict |
|---|---|---|---|
| v2 2A | $\rho \ge 0.60$ on total and primary channel | no task passes either (best total 0.497, run) | **fail** |
| v2 1A | clear return and target suppression, walk and run upright | clear on walk only; run and flip weak, stand none | **partial (descriptive)** |
| v2 2B | decomposition error below 1e-5 | 5.68e-14 | **pass** |
| v2 1C | latency only | 163× CUDA, 19,731× CPU | descriptive |
| v2 Stage A | all three gates | 2A fails | Stage B held |
| O1 | `rule_zero_beats_channel_zero_walk` | reduction 0.947 versus 0.979 m/s | **fail** |
| O1 | `rule_zero_beats_channel_zero_flip` | reduction 1.551 versus 0.311 | pass |
| O1 | `walk_upright_ok` | 1.02 m, 0.73 | pass |
| O1 | `run_upright_ok` | 0.95 m, 0.70 | pass |
| O1 | `direction_confirmed` | false | **false** |
| O1 | latency below 0.05 ms | 0.0255 ms CUDA, 0.0095 ms CPU | pass |
| O1 | rule_neg safety | no fall on stand, fell on walk (0.47 m), run (0.35 m), flip (0.42 m) | unsafe |

The `rule_neg` velocity on `walk` (0.285 m/s) and `run` (0.016 m/s) stays above zero, so the manifest records no reverse braking. `(post-hoc / descriptive)`

## Appendix C: Membership function audit and per-task figures

### Membership functions (`mf_audit.csv`)

Each row lists the three terms of one sensor on the reference set. All 16 task and sensor pairs keep ordered centers. The smallest dominance fraction is 0.0055 (`stand` angmomentum, term 0). `[pre-registered]`

| Task | Sensor | Centers $\mu$ (z-score) | Widths $\sigma$ | Dominance fraction | Ordered |
| --- | --- | --- | --- | --- | --- |
| stand | `torso_height` | −0.27, 0.77, 1.81 | 0.57, 0.51, 0.56 | 0.625, 0.239, 0.136 | yes |
| stand | `torso_upright` | −1.34, 0.36, 1.50 | 1.00, 0.87, 0.62 | 0.398, 0.363, 0.239 | yes |
| stand | `horizontal_velocity` | −1.24, 0.83, 1.90 | 1.36, 1.09, 0.59 | 0.481, 0.458, 0.060 | yes |
| stand | `angmomentum` | −2.51, −1.44, 2.23 | 0.70, 1.44, 2.49 | 0.005, 0.487, 0.508 | yes |
| walk | `torso_height` | −0.14, 0.58, 2.17 | 0.42, 0.69, 0.88 | 0.506, 0.360, 0.134 | yes |
| walk | `torso_upright` | −1.21, 0.61, 1.58 | 1.24, 0.90, 0.65 | 0.476, 0.331, 0.193 | yes |
| walk | `horizontal_velocity` | 0.03, 0.53, 0.94 | 0.19, 0.22, 0.19 | 0.630, 0.163, 0.207 | yes |
| walk | `angmomentum` | −1.00, 0.72, 2.23 | 1.07, 1.09, 0.86 | 0.472, 0.468, 0.060 | yes |
| run | `torso_height` | −0.93, 0.13, 1.99 | 0.61, 0.94, 1.18 | 0.378, 0.424, 0.198 | yes |
| run | `torso_upright` | −1.58, 0.10, 1.41 | 1.12, 0.98, 0.77 | 0.324, 0.388, 0.289 | yes |
| run | `horizontal_velocity` | −1.85, −0.49, 1.65 | 0.86, 1.15, 1.33 | 0.094, 0.618, 0.288 | yes |
| run | `angmomentum` | −2.12, −0.23, 2.24 | 1.26, 1.28, 1.59 | 0.111, 0.707, 0.182 | yes |
| flip | `torso_height` | −0.54, 0.58, 1.77 | 0.57, 0.71, 0.49 | 0.525, 0.341, 0.134 | yes |
| flip | `torso_upright` | −1.49, −0.31, 1.53 | 0.75, 1.03, 1.24 | 0.229, 0.408, 0.363 | yes |
| flip | `horizontal_velocity` | −0.60, 0.84, 1.94 | 0.93, 0.86, 0.68 | 0.584, 0.343, 0.073 | yes |
| flip | `angmomentum` | −1.25, −0.48, 0.42 | 0.33, 0.35, 0.40 | 0.190, 0.316, 0.495 | yes |

### v2 1A suppression timelines

![1A suppression grid](figures/v2/1a_suppression_grid.png)

*Blue is full and red is the suppressed arm, each the mean over 10 env seeds of the first jitter draw.*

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

The horizontal_velocity Q drops at step 250 in `run` and `walk`, by more on `walk`.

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
| v2 1A suppression table, figures, videos | done | Appendix B, `v2-constrained-t3/1a/` |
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

### Provenance

- Frozen FB checkpoint sha256: `9b194f3546a8377ce8d918c1f4512571b1123166333d6dd3948b71cc48bc31a8` (matches the expected hash).
- ANFIS checkpoints: `artifacts/anfis-mf-constraints/stage3-multidomain/walker_4d_t3/ft<seed>/models/<task>_best.pt` with seeds stand 1000, walk 1060, run 1070, flip 1090. Per-file sha256 values are in both manifests.
- Training commit of the checkpoints: see `provenance.txt` in each `ft<seed>` directory. The configuration is described in the [MF constraint report](../anfis-mf-constraints/report.md).
- v2 artifacts: `artifacts/anfis-semantic-viz/v2-constrained-t3/` with `manifest.json`, `1a/suppression_table.csv`, `1c/latency.csv`, `2a/calibration.csv`, `2b/lead_time.csv`, and `reference_set.npz`.
- O1 artifacts: `artifacts/anfis-semantic-viz/v2-o1-constrained-t3/` with `manifest.json`, `o1_suppression_table.csv`, `mf_audit.csv`, `latency.csv`.
- Both manifests record commit `f8e473398387ac997d17a5fbb02cd7984104e4f1` with `git_dirty: false`.
- The unconstrained baseline artifacts remain in `artifacts/anfis-semantic-viz/v2/` and `v2-o1/`.
- Figures are PNG copies in `figures/v2/` and `figures/v2-o1/`. Videos stay under `artifacts/` and are not in git.
- Videos: `v2-constrained-t3/1a/videos/1a_{stand,walk,run,flip}_mid_episode.mp4` and `v2-o1-constrained-t3/videos/o1_{stand,walk,run,flip}_{rule_zero,rule_neg}.mp4`.

### Reproduce

Run on `idlab1` from `/mnt/train-data-1-hdd/sam/zero-shot-rl` at commit `f8e4733`. The arguments are the ones in the two manifests. O1 needs the v2 output directory first.

```bash
ROOT=artifacts/anfis-mf-constraints/stage3-multidomain/walker_4d_t3
SEEDS=stand=1000,walk=1060,run=1070,flip=1090
OUT=artifacts/anfis-semantic-viz

# v2 Stage A (1A, 1C, 2A, 2B)
MUJOCO_GL=egl .venv/bin/python -m zero_shot_rl.analysis.anfis_safety_v2.run_stage_a \
  --anfis-root $ROOT --anfis-seeds $SEEDS --out $OUT/v2-constrained-t3 --device cuda:0

# O1 rule-level switching
MUJOCO_GL=egl .venv/bin/python -m zero_shot_rl.analysis.anfis_safety_v2.run_o1 \
  --anfis-root $ROOT --anfis-seeds $SEEDS --v2-dir $OUT/v2-constrained-t3 \
  --out $OUT/v2-o1-constrained-t3 --device cuda:0
```
