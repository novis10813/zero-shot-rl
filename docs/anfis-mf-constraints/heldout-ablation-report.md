# ANFIS held-out ablation on seeds 25..44

Author: Chih-Chung, Chang. Date: 2026-12-31.

Scope: 17 arms, 34 checkpoint sets (`*_best.pt` and `*_final.pt`), 1,080 latents and 21,600 held-out episodes on evaluation seeds 25..44, `idlab1` GPU0, clean environments only.

Commits: `88bcf2c` (sensor-expansion runs), `362a949` (held-out manifests). Provenance and regeneration commands are in Appendix D. The earlier training-time study is [report.md](report.md).

## Summary

**Core question.** How do MF constraints, rule-grid resolution, consequent order, sensor expansion and checkpoint selection (`*_best.pt` or `*_final.pt`) affect held-out return, seed variance and membership health on independent test seeds 25..44?

**Verdict.** No single arm wins on every axis.

- **Return.** Adding velocity inputs gives a large gain on Point Mass Maze. `walker_5d_t3` has the highest Walker mean, but on `*_best.pt` the interval of its gain over `walker_4d_t3` includes zero. Quadruped is highest with three sensors and three terms.
- **Membership health.** Bounded ordered centers remove term crossing and most dead rules at level Walker mean return, with a higher seed spread. Two-term grids have no dead rules. Larger grids and zero-order consequents add dead rules.
- **Seed variance.** The lowest between-seed spread on `*_best.pt` is `unconstrained_3232` on Walker, `quadruped_3d_t3` on Quadruped and `maze_2d_t2` on Maze, which also has the lowest Maze mean.
- **Checkpoint.** All 12 ten-seed arms have a higher mean on `*_best.pt` than on `*_final.pt`.

### All ten-seed arms

Each cell reads best / final. Arm names give the input count and the terms per sensor, so `walker_4d_t3` has four sensors, three terms each and 81 rules. The suffix `_3232` means 3, 2, 3 and 2 terms. The suffix `_zero` marks a `zero_order` consequent, where each rule outputs a constant. Every ten-seed arm except `unconstrained_3232` uses bounded ordered centers.

Mean is the average return. CVaR-20% is the mean of the two worst finetune seeds of each task. $\hat{\sigma}_z$ is the return spread between finetune seeds, and $\hat{\sigma}_e$ is the spread between episodes of one latent. $\overline{\cos}$ is the mean pairwise cosine of the latents across finetune seeds. A dead rule has mean firing below 0.001.

<!-- BEGIN generated: summary -->

| Domain | Arm | Rules | Mean | IQM | CVaR-20% | $\hat{\sigma}_z$ | $\hat{\sigma}_e$ | $\overline{\cos}$ | Dead rules (%) |
|---|---|---|---|---|---|---|---|---|---|
| Walker | `unconstrained_3232` | 36 | 548.7 / 536.7 | 551.8 / 541.6 | 520.3 / 501.5 | 8.1 / 10.4 | 72.0 / 73.1 | 0.819 / 0.815 | 18.4 / 23.4 |
| Walker | `bounded_3232` | 36 | 545.1 / 537.5 | 547.4 / 541.6 | 506.9 / 485.7 | 15.1 / 30.2 | 83.1 / 84.0 | 0.774 / 0.740 | 1.1 / 1.5 |
| Walker | `walker_4d_t2` | 16 | 539.1 / 527.0 | 542.9 / 536.1 | 490.5 / 451.4 | 25.5 / 43.7 | 84.0 / 91.6 | 0.711 / 0.712 | 0.0 / 0.0 |
| Walker | `walker_4d_t3` | 81 | 542.5 / 536.7 | 546.9 / 541.7 | 482.4 / 472.5 | 33.9 / 37.6 | 103.4 / 101.4 | 0.686 / 0.679 | 8.9 / 9.1 |
| Walker | `walker_4d_t3_zero` | 81 | 541.7 / 531.5 | 543.6 / 534.3 | 506.4 / 486.0 | 18.2 / 26.6 | 74.0 / 79.1 | 0.904 / 0.890 | 53.1 / 53.5 |
| Walker | `walker_5d_t3` | 243 | 556.3 / 552.2 | 561.5 / 561.4 | 508.1 / 493.2 | 20.0 / 30.5 | 104.4 / 90.7 | 0.772 / 0.780 | 27.4 / 27.7 |
| Quadruped | `quadruped_3d_t2` | 8 | 738.2 / 718.5 | 743.9 / 719.7 | 690.8 / 673.7 | 17.2 / 14.4 | 118.3 / 137.7 | 0.933 / 0.922 | 0.0 / 0.0 |
| Quadruped | `quadruped_3d_t3` | 27 | 738.8 / 736.5 | 740.0 / 738.3 | 700.6 / 702.8 | 7.3 / 10.1 | 118.1 / 113.0 | 0.926 / 0.909 | 0.9 / 1.5 |
| Quadruped | `quadruped_4d_t3` | 81 | 732.5 / 726.9 | 734.6 / 728.5 | 687.1 / 677.9 | 13.0 / 12.8 | 131.6 / 138.9 | 0.896 / 0.870 | 13.1 / 13.2 |
| Maze | `maze_2d_t2` | 4 | 309.9 / 297.7 | 315.9 / 308.3 | 226.6 / 184.4 | 55.6 / 67.0 | 105.8 / 114.4 | 0.758 / 0.749 | 0.0 / 0.0 |
| Maze | `maze_2d_t3` | 9 | 411.6 / 395.5 | 400.6 / 390.5 | 312.4 / 283.4 | 94.2 / 105.1 | 100.4 / 112.0 | 0.525 / 0.549 | 0.0 / 0.0 |
| Maze | `maze_4d_t3` | 81 | 518.5 / 503.5 | 529.1 / 512.2 | 396.1 / 375.2 | 98.7 / 99.4 | 44.4 / 75.9 | 0.556 / 0.525 | 0.4 / 0.5 |

<!-- END generated: summary -->

## Finding 1: sensor expansion transforms Maze, hurts Quadruped, and trades dead rules for return on Walker

**Idea.** The smaller grids read only the reward sensors. The expanded arms add `vel_x` and `vel_y` on Maze (81 rules), `torso_vel_x` on Quadruped (81 rules) and `com_vz` on Walker (243 rules), all with three terms per sensor.

**What happened.** The table gives each expanded arm (a) minus its smaller grid (b), paired by finetune seed.

<!-- BEGIN generated: sensor_contrasts -->

| Arm a | Arm b | `best`: a minus b [95% CI] | Seeds a wins | final: a minus b [95% CI] | Seeds a wins |
|---|---|---|---|---|---|
| `maze_4d_t3` | `maze_2d_t3` | +107.0 [+46.4, +164.5] | 8/10 | +107.9 [+45.8, +165.9] | 8/10 |
| `quadruped_4d_t3` | `quadruped_3d_t3` | -6.3 [-22.1, +6.2] | 6/10 | -9.6 [-19.8, +1.2] | 3/10 |
| `walker_5d_t3` | `walker_4d_t3` | +13.8 [-7.2, +33.6] | 7/10 | +15.5 [+0.2, +28.1] | 8/10 |

<!-- END generated: sensor_contrasts -->

- **Maze.** Mean rises from 411.6 to 518.5 on `*_best.pt`, and both intervals are far above zero. The episode spread $\hat{\sigma}_e$ falls from 100.4 to 44.4, while $\hat{\sigma}_z$ moves only from 94.2 to 98.7 and dead rules stay near zero (0.4%).
- **Quadruped.** Mean falls by 6.3 and 9.6 points, and both intervals include zero. The clearer harm is to the rules and the spread. Dead rules rise from 0.9% to 13.1% on `*_best.pt` (13.2% on `*_final.pt`), and $\hat{\sigma}_z$ rises from 7.3 to 13.0.
- **Walker.** Mean rises by 13.8 points on `*_best.pt`, with an interval that includes zero, and by 15.5 points on `*_final.pt`, with an interval just above zero. $\hat{\sigma}_z$ falls to 20.0 and 30.5 from 33.9 and 37.6. Dead rules rise to 27.4% and 27.7% from 8.9% and 9.1%.

**Examples.** The Maze gain sits in two goals. On `*_best.pt`, `reach_bottom_right` goes from 175.1 to 388.9 and `reach_top_right` from 527.3 to 763.5. `reach_top_left` moves from 910.4 to 897.8, and `reach_bottom_left` stays below 35 in both arms.

**Why, and the catch.** The rules of the expanded Maze arm can depend on velocity. This report does not test why that helps. Each added three-term sensor triples the rule count, so the rule table gets harder to read even when return improves.

![Held-out return and variance across all 12 ten-seed arms](figures/fig7_heldout_ablation_overview.png)

*Held-out results for the 12 ten-seed arms. Rows are domains. Columns are mean return, CVaR-20% and spread. Filled markers are best, open markers are final. In the spread column circles are $\hat{\sigma}_z$ and orange squares are $\hat{\sigma}_e$. Each panel has its own x range, so compare positions within a panel only.*

## Finding 2: rules and consequent order expose a return-variance-readability trade-off

**Idea.** More rules and first-order consequents let the task weight vary more finely over states. They also give the search more parameters and give the reader more rules.

**Consequent order.** `walker_4d_t3_zero` holds held-out mean on par with `walker_4d_t3`: 541.7 against 542.5 on `*_best.pt`, a difference of -0.9 (95% CI -13.1 to +10.0). It cuts $\hat{\sigma}_z$ from 33.9 to 18.2 and raises $\overline{\cos}$ to 0.904. The cost is 53.1% dead rules and 18.5% collapsed $\sigma$. The two-term `walker_4d_t2` has no dead rules and is also level with the zero-order arm on mean (zero-order minus two-term +2.6, 95% CI -10.7 to +16.9).

**MF constraints.** `bounded_3232` and `unconstrained_3232` are level on held-out mean: -3.6 (95% CI -13.1 to +6.5) on `*_best.pt` and +0.8 (95% CI -14.3 to +13.4) on `*_final.pt`.

- Bounded centers have 0/240 order violations. Unconstrained centers have 29/240 on `*_best.pt` and 40/240 on `*_final.pt`.
- Dead rules are 1.1% and 1.5% against 18.4% and 23.4%.
- The bounded arm has a higher $\hat{\sigma}_z$: 15.1 against 8.1 on `*_best.pt`, and 30.2 against 10.4 on `*_final.pt`. Its CVaR-20% is also lower.

**Two terms or three.**

- **Quadruped.** `quadruped_3d_t3` halves $\hat{\sigma}_z$ on `*_best.pt`, to 7.3 from 17.2. Mean is level on `*_best.pt` (+0.6) and 18.0 points higher on `*_final.pt` (95% CI +3.7 to +32.8).
- **Maze.** `maze_2d_t3` adds +101.6 and +97.8 points over `maze_2d_t2`, and wins on 10/10 seeds. The price is agreement between seeds: $\hat{\sigma}_z$ rises from 55.6 to 94.2 and $\overline{\cos}$ falls from 0.758 to 0.525 on `*_best.pt`.
- **Walker.** The 81-rule grid differs from the 16-rule grid by +3.5 and +9.6 points, and both intervals include zero.

**The catch for the adopted setting.** [report.md](report.md#adopted-configuration-for-the-paper) adopts bounded centers with three terms per sensor, which is `walker_4d_t3` on Walker. Among the six Walker arms on `*_best.pt`, that arm has the largest $\hat{\sigma}_z$ (33.9), the lowest CVaR-20% (482.4) and the lowest $\overline{\cos}$ (0.686). These are point estimates from a (post-hoc / descriptive) comparison.

![Held-out return vs dead rules and variance vs latent cosine](figures/fig8_heldout_tradeoffs.png)

*Left column: mean return (y) against the percentage of dead rules (x). Right column: $\overline{\cos}$ (y) against $\hat{\sigma}_z$ (x). Rows are domains. Filled dots are best, open dots are final, and a line joins the two checkpoints of one arm. Axis ranges differ by domain.*

## Finding 3: best checkpoints beat final checkpoints on held-out seeds, with smaller gaps than on selection seeds

**Idea.** `*_best.pt` is chosen by return on the selection seeds 5..24, so its advantage there includes luck. Seeds 25..44 played no part in the choice.

**What happened.** All 12/12 ten-seed arms score higher on `*_best.pt` than on `*_final.pt` on seeds 25..44, by +2.3 to +19.7 points. The 95% interval is above zero for 7/12 arms. $\hat{\sigma}_z$ is lower on `*_best.pt` for 10/12 arms.

**The gap is mostly smaller than on the selection seeds.** This holds for 10/12 arms. For `quadruped_4d_t3` it is +5.6 held-out against +39.9 on selection seeds, and for `walker_5d_t3` it is +4.1 against +24.6. The exceptions are `maze_2d_t2` (+12.2 against +12.1) and `maze_4d_t3` (+15.1 against +11.2).

**Why, and the catch.** The shrinking gap points to selection inflation on seeds 5..24. Paper tables should therefore report the held-out seeds 25..44. `*_best.pt` keeps an advantage on unseen seeds, but it is often too small to separate from zero with 10 finetune seeds. The full table is in Appendix B.

## What this report does not prove

- All episodes use clean environments. Nothing here speaks to dynamics shift.
- The five Stage 2 arms `frozen_mf_3232`, `cumulative_3232`, `bounded_sigbound_3232`, `cumulative_sigbound_3232` and `cumulative_noscale_3232` have only 3 seeds and low power. They appear in Appendix B and are not ranked here.
- At evaluation time, prior to commit `5d2df60`, `point_mass_maze.py` sampled the initial position with the global `np.random.uniform` instead of the per-environment generator. Maze episodes therefore varied slightly across runs even for identical latents (411.6 here against 413.2 in `latent-z-stability`). Walker and Quadruped reproduce 800/800 episodes with a largest error of 0.0.
- All contrasts beyond the pre-registered `latent-z-stability` Stage A check are (post-hoc / descriptive). The intervals are not corrected for multiple comparisons.

## Appendix A: Protocol, metric definitions, and reproducibility cross-check

### Protocol

| Factor | Value |
|---|---|
| Latent source | Saved `*_best.pt` and `*_final.pt` ANFIS models of each finetune run |
| Arms | 12 with 10 finetune seeds, 5 with 3 finetune seeds (135 runs) |
| Tasks | 4 per domain |
| Latents | 135 runs, 2 checkpoints and 4 tasks give 1,080 |
| Evaluation seeds | 25..44, one episode per latent and seed |
| Episodes | 21,600 |
| Selection seeds | 5..24, used during training to pick `*_best.pt` |

### Held-out metrics

Each metric is computed per task over $M$ finetune seeds and $E = 20$ evaluation seeds, then averaged over the four tasks of the domain.

- **Mean.** The average of all episode returns.
- **$\hat{\sigma}_z$ and $\hat{\sigma}_e$.** One-way random-effects ANOVA of the return matrix, with finetune seed as the group. $MS_b$ and $MS_w$ are the between-group and within-group mean squares:

$$\hat{\sigma}_z = \sqrt{\max\left(0, \frac{MS_b - MS_w}{E}\right)}, \qquad \hat{\sigma}_e = \sqrt{MS_w}$$

- **IQM.** The interquartile mean of the $M$ per-latent mean returns.
- **CVaR-20%.** The mean of the lowest $\max(1, \lfloor 0.2 M \rfloor)$ per-latent mean returns. That is 2 latents for $M = 10$ and 1 latent for $M = 3$.
- **$\overline{\cos}$.** The mean cosine over all pairs of different latents of the same task.
- **Intervals.** Differences are paired by finetune seed on the four-task mean return. The 95% interval is a percentile bootstrap over the 10 seeds with 10,000 resamples.
- **Membership health.** Computed on stored reference states. The three new arms were audited by the build script. For `walker_4d_t3`, `quadruped_3d_t3` and `maze_2d_t3` the same audit reproduces the saved values in `mf_health.json`.

The IQM in [report.md](report.md) is a different quantity. It is the Table-6 IQM over the four tasks, computed from training-time evaluation episodes. Do not compare its values with the Mean or IQM columns here.

### Reproducibility cross-check

Three arms were also evaluated in `latent-z-stability` with the same latents and seeds.

<!-- BEGIN generated: reproducibility -->

| Domain | Arm (`best`) | Identical latents | Identical episodes | Largest episode gap | Mean, this run | Mean, `latent-z-stability` |
|---|---|---|---|---|---|---|
| walker | `walker_4d_t3` | 40/40 | 800/800 | 0.0 | 542.5 | 542.5 |
| quadruped | `quadruped_3d_t3` | 40/40 | 800/800 | 0.0 | 738.8 | 738.8 |
| point_mass_maze | `maze_2d_t3` | 40/40 | 43/800 | 795.1 | 411.6 | 413.2 |

<!-- END generated: reproducibility -->

## Appendix B: Complete arm tables, paired bootstrap CIs, and membership health

### All paired contrasts

<!-- BEGIN generated: contrasts -->

| Contrast | Arm a | Arm b | `best`: a minus b [95% CI] | Seeds a wins | final: a minus b [95% CI] | Seeds a wins |
|---|---|---|---|---|---|---|
| MF constraints | `bounded_3232` | `unconstrained_3232` | -3.6 [-13.1, +6.5] | 4/10 | +0.8 [-14.3, +13.4] | 5/10 |
| Rule grid | `walker_4d_t2` | `bounded_3232` | -6.1 [-23.0, +7.7] | 4/10 | -10.5 [-29.1, +6.8] | 5/10 |
| Rule grid | `walker_4d_t3` | `bounded_3232` | -2.6 [-15.8, +11.6] | 4/10 | -0.9 [-14.1, +12.9] | 4/10 |
| Rule grid | `walker_4d_t3` | `walker_4d_t2` | +3.5 [-16.5, +24.4] | 5/10 | +9.6 [-11.2, +30.4] | 6/10 |
| Rule grid | `quadruped_3d_t3` | `quadruped_3d_t2` | +0.6 [-11.8, +12.7] | 6/10 | +18.0 [+3.7, +32.8] | 6/10 |
| Rule grid | `maze_2d_t3` | `maze_2d_t2` | +101.6 [+72.6, +133.2] | 10/10 | +97.8 [+62.9, +137.8] | 10/10 |
| Consequent order | `walker_4d_t3_zero` | `walker_4d_t3` | -0.9 [-13.1, +10.0] | 6/10 | -5.2 [-17.7, +8.6] | 3/10 |
| Consequent order | `walker_4d_t3_zero` | `walker_4d_t2` | +2.6 [-10.7, +16.9] | 6/10 | +4.4 [-13.8, +24.0] | 6/10 |
| Sensor expansion | `maze_4d_t3` | `maze_2d_t3` | +107.0 [+46.4, +164.5] | 8/10 | +107.9 [+45.8, +165.9] | 8/10 |
| Sensor expansion | `quadruped_4d_t3` | `quadruped_3d_t3` | -6.3 [-22.1, +6.2] | 6/10 | -9.6 [-19.8, +1.2] | 3/10 |
| Sensor expansion | `walker_5d_t3` | `walker_4d_t3` | +13.8 [-7.2, +33.6] | 7/10 | +15.5 [+0.2, +28.1] | 8/10 |

<!-- END generated: contrasts -->

### Checkpoint gaps

<!-- BEGIN generated: checkpoint_gaps -->

| Arm | Held-out `best` minus final [95% CI] | Seeds `best` wins | Same gap on selection seeds 5..24 |
|---|---|---|---|
| `unconstrained_3232` | +11.9 [+6.1, +18.4] | 10/10 | +24.4 |
| `bounded_3232` | +7.6 [-2.4, +18.2] | 5/10 | +22.7 |
| `walker_4d_t2` | +12.0 [+3.8, +21.1] | 7/10 | +25.7 |
| `walker_4d_t3` | +5.9 [-8.6, +20.2] | 6/10 | +14.9 |
| `walker_4d_t3_zero` | +10.2 [+4.0, +16.5] | 8/10 | +29.3 |
| `walker_5d_t3` | +4.1 [-5.9, +13.5] | 6/10 | +24.6 |
| `quadruped_3d_t2` | +19.7 [+3.4, +36.2] | 7/10 | +46.1 |
| `quadruped_3d_t3` | +2.3 [-7.0, +12.2] | 5/10 | +23.8 |
| `quadruped_4d_t3` | +5.6 [-8.1, +18.0] | 7/10 | +39.9 |
| `maze_2d_t2` | +12.2 [+1.4, +23.5] | 7/10 | +12.1 |
| `maze_2d_t3` | +16.0 [+0.8, +34.2] | 7/10 | +27.5 |
| `maze_4d_t3` | +15.1 [+7.4, +22.9] | 9/10 | +11.2 |

<!-- END generated: checkpoint_gaps -->

### All arms, including the 3-seed arms

<!-- BEGIN generated: all_arms -->

<details markdown="1">
<summary>All 17 arms, one row per checkpoint</summary>

| Domain | Arm | Checkpoint | Seeds | Rules | Params | Mean | IQM | CVaR-20% | $\hat{\sigma}_z$ | $\hat{\sigma}_e$ | $\overline{\cos}$ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Walker | `unconstrained_3232` | best | 10 | 36 | 200 | 548.7 | 551.8 | 520.3 | 8.1 | 72.0 | 0.819 |
| Walker | `unconstrained_3232` | final | 10 | 36 | 200 | 536.7 | 541.6 | 501.5 | 10.4 | 73.1 | 0.815 |
| Walker | `bounded_3232` | best | 10 | 36 | 200 | 545.1 | 547.4 | 506.9 | 15.1 | 83.1 | 0.774 |
| Walker | `bounded_3232` | final | 10 | 36 | 200 | 537.5 | 541.6 | 485.7 | 30.2 | 84.0 | 0.740 |
| Walker | `walker_4d_t2` | best | 10 | 16 | 96 | 539.1 | 542.9 | 490.5 | 25.5 | 84.0 | 0.711 |
| Walker | `walker_4d_t2` | final | 10 | 16 | 96 | 527.0 | 536.1 | 451.4 | 43.7 | 91.6 | 0.712 |
| Walker | `walker_4d_t3` | best | 10 | 81 | 429 | 542.5 | 546.9 | 482.4 | 33.9 | 103.4 | 0.686 |
| Walker | `walker_4d_t3` | final | 10 | 81 | 429 | 536.7 | 541.7 | 472.5 | 37.6 | 101.4 | 0.679 |
| Walker | `walker_4d_t3_zero` | best | 10 | 81 | 105 | 541.7 | 543.6 | 506.4 | 18.2 | 74.0 | 0.904 |
| Walker | `walker_4d_t3_zero` | final | 10 | 81 | 105 | 531.5 | 534.3 | 486.0 | 26.6 | 79.1 | 0.890 |
| Walker | `walker_5d_t3` | best | 10 | 243 | 1488 | 556.3 | 561.5 | 508.1 | 20.0 | 104.4 | 0.772 |
| Walker | `walker_5d_t3` | final | 10 | 243 | 1488 | 552.2 | 561.4 | 493.2 | 30.5 | 90.7 | 0.780 |
| Quadruped | `quadruped_3d_t2` | best | 10 | 8 | 44 | 738.2 | 743.9 | 690.8 | 17.2 | 118.3 | 0.933 |
| Quadruped | `quadruped_3d_t2` | final | 10 | 8 | 44 | 718.5 | 719.7 | 673.7 | 14.4 | 137.7 | 0.922 |
| Quadruped | `quadruped_3d_t3` | best | 10 | 27 | 126 | 738.8 | 740.0 | 700.6 | 7.3 | 118.1 | 0.926 |
| Quadruped | `quadruped_3d_t3` | final | 10 | 27 | 126 | 736.5 | 738.3 | 702.8 | 10.1 | 113.0 | 0.909 |
| Quadruped | `quadruped_4d_t3` | best | 10 | 81 | 429 | 732.5 | 734.6 | 687.1 | 13.0 | 131.6 | 0.896 |
| Quadruped | `quadruped_4d_t3` | final | 10 | 81 | 429 | 726.9 | 728.5 | 677.9 | 12.8 | 138.9 | 0.870 |
| Maze | `maze_2d_t2` | best | 10 | 4 | 20 | 309.9 | 315.9 | 226.6 | 55.6 | 105.8 | 0.758 |
| Maze | `maze_2d_t2` | final | 10 | 4 | 20 | 297.7 | 308.3 | 184.4 | 67.0 | 114.4 | 0.749 |
| Maze | `maze_2d_t3` | best | 10 | 9 | 39 | 411.6 | 400.6 | 312.4 | 94.2 | 100.4 | 0.525 |
| Maze | `maze_2d_t3` | final | 10 | 9 | 39 | 395.5 | 390.5 | 283.4 | 105.1 | 112.0 | 0.549 |
| Maze | `maze_4d_t3` | best | 10 | 81 | 429 | 518.5 | 529.1 | 396.1 | 98.7 | 44.4 | 0.556 |
| Maze | `maze_4d_t3` | final | 10 | 81 | 429 | 503.5 | 512.2 | 375.2 | 99.4 | 75.9 | 0.525 |
| Walker | `frozen_mf_3232` | best | 3 | 36 | 200 | 533.8 | 533.8 | 497.4 | 25.6 | 90.3 | 0.830 |
| Walker | `frozen_mf_3232` | final | 3 | 36 | 200 | 533.4 | 533.4 | 491.6 | 31.3 | 81.2 | 0.806 |
| Walker | `cumulative_3232` | best | 3 | 36 | 200 | 537.3 | 537.3 | 496.8 | 27.4 | 106.5 | 0.695 |
| Walker | `cumulative_3232` | final | 3 | 36 | 200 | 539.2 | 539.2 | 504.4 | 23.3 | 101.6 | 0.757 |
| Walker | `bounded_sigbound_3232` | best | 3 | 36 | 200 | 545.7 | 545.7 | 524.5 | 5.4 | 94.3 | 0.733 |
| Walker | `bounded_sigbound_3232` | final | 3 | 36 | 200 | 534.3 | 534.3 | 507.1 | 15.4 | 93.1 | 0.727 |
| Walker | `cumulative_sigbound_3232` | best | 3 | 36 | 200 | 541.5 | 541.5 | 521.5 | 6.2 | 95.2 | 0.792 |
| Walker | `cumulative_sigbound_3232` | final | 3 | 36 | 200 | 541.6 | 541.6 | 500.4 | 34.3 | 79.8 | 0.813 |
| Walker | `cumulative_noscale_3232` | best | 3 | 36 | 200 | 511.8 | 511.8 | 443.2 | 59.8 | 92.3 | 0.590 |
| Walker | `cumulative_noscale_3232` | final | 3 | 36 | 200 | 493.5 | 493.5 | 425.2 | 54.8 | 105.1 | 0.550 |

</details>

<!-- END generated: all_arms -->

### Membership health

<!-- BEGIN generated: health -->

<details markdown="1">
<summary>MF health, pooled over seeds and tasks</summary>

| Arm | Checkpoint | Models | Order violations / pairs | Collapsed $\sigma$ (%) | Blown-up $\sigma$ (%) | Dead, max firing (%) | Dead, mean firing (%) | Effective rules (%) | Coverage p05 |
|---|---|---|---|---|---|---|---|---|---|
| `unconstrained_3232` | best | 40 | 29 / 240 | 9.0 | 8.8 | 4.0 | 18.4 | 54.9 | 0.222 |
| `unconstrained_3232` | final | 40 | 40 / 240 | 9.8 | 12.3 | 5.3 | 23.4 | 50.5 | 0.205 |
| `bounded_3232` | best | 40 | 0 / 240 | 5.5 | 1.3 | 0.0 | 1.1 | 81.9 | 0.231 |
| `bounded_3232` | final | 40 | 0 / 240 | 5.5 | 2.0 | 0.0 | 1.5 | 79.7 | 0.216 |
| `walker_4d_t2` | best | 40 | 0 / 160 | 6.2 | 5.9 | 0.0 | 0.0 | 89.9 | 0.160 |
| `walker_4d_t2` | final | 40 | 0 / 160 | 6.6 | 5.6 | 0.0 | 0.0 | 89.4 | 0.154 |
| `walker_4d_t3` | best | 40 | 0 / 320 | 5.4 | 0.0 | 0.0 | 8.9 | 67.9 | 0.190 |
| `walker_4d_t3` | final | 40 | 0 / 320 | 5.8 | 0.0 | 0.0 | 9.1 | 67.8 | 0.191 |
| `walker_4d_t3_zero` | best | 40 | 0 / 320 | 18.5 | 1.3 | 10.3 | 53.1 | 29.7 | 0.008 |
| `walker_4d_t3_zero` | final | 40 | 0 / 320 | 17.9 | 1.0 | 10.6 | 53.5 | 29.3 | 0.010 |
| `walker_5d_t3` | best | 40 | 0 / 400 | 7.2 | 0.0 | 0.1 | 27.4 | 60.1 | 0.118 |
| `walker_5d_t3` | final | 40 | 0 / 400 | 7.2 | 0.0 | 0.1 | 27.7 | 60.1 | 0.125 |
| `quadruped_3d_t2` | best | 40 | 0 / 120 | 0.0 | 5.4 | 0.0 | 0.0 | 97.4 | 0.707 |
| `quadruped_3d_t2` | final | 40 | 0 / 120 | 0.0 | 4.6 | 0.0 | 0.0 | 97.5 | 0.700 |
| `quadruped_3d_t3` | best | 40 | 0 / 240 | 1.4 | 0.0 | 0.0 | 0.9 | 76.3 | 0.619 |
| `quadruped_3d_t3` | final | 40 | 0 / 240 | 1.4 | 0.0 | 0.0 | 1.5 | 75.9 | 0.617 |
| `quadruped_4d_t3` | best | 40 | 0 / 320 | 1.7 | 0.0 | 0.3 | 13.1 | 60.7 | 0.571 |
| `quadruped_4d_t3` | final | 40 | 0 / 320 | 2.1 | 0.0 | 0.3 | 13.2 | 60.5 | 0.566 |
| `maze_2d_t2` | best | 40 | 0 / 80 | 0.0 | 0.6 | 0.0 | 0.0 | 98.2 | 0.738 |
| `maze_2d_t2` | final | 40 | 0 / 80 | 0.0 | 0.6 | 0.0 | 0.0 | 98.3 | 0.746 |
| `maze_2d_t3` | best | 40 | 0 / 160 | 0.0 | 0.0 | 0.0 | 0.0 | 91.3 | 0.717 |
| `maze_2d_t3` | final | 40 | 0 / 160 | 0.0 | 0.0 | 0.0 | 0.0 | 91.4 | 0.717 |
| `maze_4d_t3` | best | 40 | 0 / 320 | 2.7 | 0.0 | 0.0 | 0.4 | 84.8 | 0.633 |
| `maze_4d_t3` | final | 40 | 0 / 320 | 2.7 | 0.0 | 0.0 | 0.5 | 83.6 | 0.620 |
| `frozen_mf_3232` | best | 12 | 0 / 72 | 2.5 | 0.0 | 0.0 | 0.0 | 83.7 | 0.271 |
| `frozen_mf_3232` | final | 12 | 0 / 72 | 2.5 | 0.0 | 0.0 | 0.0 | 83.7 | 0.271 |
| `cumulative_3232` | best | 12 | 0 / 72 | 5.0 | 1.7 | 0.0 | 0.0 | 86.1 | 0.327 |
| `cumulative_3232` | final | 12 | 0 / 72 | 3.3 | 1.7 | 0.0 | 0.0 | 84.8 | 0.313 |
| `bounded_sigbound_3232` | best | 12 | 0 / 72 | 0.8 | 0.0 | 0.0 | 0.7 | 77.6 | 0.194 |
| `bounded_sigbound_3232` | final | 12 | 0 / 72 | 0.8 | 0.0 | 0.0 | 1.9 | 75.4 | 0.206 |
| `cumulative_sigbound_3232` | best | 12 | 0 / 72 | 2.5 | 0.8 | 0.0 | 0.9 | 78.2 | 0.301 |
| `cumulative_sigbound_3232` | final | 12 | 0 / 72 | 2.5 | 0.8 | 0.0 | 1.4 | 77.5 | 0.306 |
| `cumulative_noscale_3232` | best | 12 | 0 / 72 | 2.5 | 5.0 | 0.0 | 7.6 | 66.6 | 0.132 |
| `cumulative_noscale_3232` | final | 12 | 0 / 72 | 4.2 | 3.3 | 0.0 | 11.6 | 64.9 | 0.108 |

</details>

<!-- END generated: health -->

## Appendix C: Per-task held-out breakdown

<!-- BEGIN generated: per_task -->

<details markdown="1">
<summary>Walker, per task (cells are `best` / final)</summary>

| Task | Arm | Mean | IQM | CVaR-20% | $\hat{\sigma}_z$ | $\hat{\sigma}_e$ | $\overline{\cos}$ |
|---|---|---|---|---|---|---|---|
| `stand` | `unconstrained_3232` | 801.5 / 772.3 | 803.5 / 775.3 | 779.2 / 741.4 | 0.0 / 0.0 | 75.0 / 104.9 | 0.949 / 0.919 |
| `stand` | `bounded_3232` | 798.3 / 794.7 | 798.4 / 793.7 | 780.3 / 767.1 | 0.0 / 16.2 | 92.8 / 71.8 | 0.924 / 0.902 |
| `stand` | `walker_4d_t2` | 802.7 / 798.1 | 803.8 / 798.9 | 782.5 / 761.6 | 0.0 / 15.8 | 69.9 / 89.2 | 0.949 / 0.924 |
| `stand` | `walker_4d_t3` | 798.1 / 789.3 | 805.4 / 796.6 | 745.0 / 718.3 | 19.5 / 34.6 | 119.6 / 114.0 | 0.917 / 0.876 |
| `stand` | `walker_4d_t3_zero` | 766.6 / 767.8 | 769.0 / 771.2 | 713.4 / 714.9 | 34.3 / 32.7 | 90.0 / 75.1 | 0.942 / 0.938 |
| `stand` | `walker_5d_t3` | 799.1 / 809.5 | 807.4 / 818.9 | 747.0 / 759.4 | 22.1 / 28.3 | 107.6 / 62.0 | 0.888 / 0.884 |
| `stand` | `frozen_mf_3232` | 808.8 / 806.7 | 808.8 / 806.7 | 792.2 / 799.8 | 0.0 / 0.0 | 79.8 / 57.9 | 0.942 / 0.971 |
| `stand` | `cumulative_3232` | 791.3 / 801.0 | 791.3 / 801.0 | 738.5 / 772.4 | 37.9 / 4.9 | 123.9 / 108.3 | 0.930 / 0.909 |
| `stand` | `bounded_sigbound_3232` | 809.8 / 792.1 | 809.8 / 792.1 | 795.0 / 749.6 | 6.4 / 33.5 | 85.0 / 82.8 | 0.866 / 0.887 |
| `stand` | `cumulative_sigbound_3232` | 795.7 / 822.2 | 795.7 / 822.2 | 760.9 / 801.5 | 25.0 / 15.1 | 91.4 / 56.0 | 0.941 / 0.918 |
| `stand` | `cumulative_noscale_3232` | 810.8 / 774.9 | 810.8 / 774.9 | 806.8 / 770.2 | 0.0 / 0.0 | 56.0 / 108.3 | 0.924 / 0.950 |
| `walk` | `unconstrained_3232` | 691.8 / 692.7 | 695.9 / 697.7 | 654.0 / 662.2 | 8.5 / 0.0 | 112.3 / 83.4 | 0.945 / 0.921 |
| `walk` | `bounded_3232` | 687.3 / 661.4 | 689.6 / 666.2 | 655.6 / 601.2 | 0.0 / 29.6 | 110.1 / 157.2 | 0.909 / 0.865 |
| `walk` | `walker_4d_t2` | 646.4 / 633.2 | 656.3 / 659.3 | 538.8 / 471.6 | 59.9 / 93.0 | 171.8 / 150.0 | 0.793 / 0.777 |
| `walk` | `walker_4d_t3` | 649.7 / 650.0 | 656.9 / 654.1 | 542.7 / 567.8 | 63.7 / 48.4 | 182.2 / 166.1 | 0.653 / 0.642 |
| `walk` | `walker_4d_t3_zero` | 692.0 / 665.2 | 695.0 / 668.8 | 652.4 / 605.1 | 13.5 / 35.4 | 96.7 / 112.0 | 0.939 / 0.915 |
| `walk` | `walker_5d_t3` | 685.9 / 682.3 | 691.8 / 703.0 | 613.5 / 562.0 | 29.7 / 67.4 | 169.0 / 152.2 | 0.686 / 0.729 |
| `walk` | `frozen_mf_3232` | 641.3 / 668.1 | 641.3 / 668.1 | 605.1 / 605.1 | 25.3 / 44.8 | 170.9 / 143.2 | 0.858 / 0.861 |
| `walk` | `cumulative_3232` | 643.8 / 641.1 | 643.8 / 641.1 | 574.0 / 577.7 | 43.8 / 51.0 | 186.6 / 195.3 | 0.796 / 0.838 |
| `walk` | `bounded_sigbound_3232` | 693.0 / 684.8 | 693.0 / 684.8 | 655.5 / 655.5 | 0.0 / 9.8 | 163.9 / 148.2 | 0.904 / 0.908 |
| `walk` | `cumulative_sigbound_3232` | 631.2 / 612.7 | 631.2 / 612.7 | 602.8 / 514.0 | 0.0 / 78.4 | 177.1 / 186.0 | 0.558 / 0.628 |
| `walk` | `cumulative_noscale_3232` | 594.0 / 594.0 | 594.0 / 594.0 | 453.6 / 453.6 | 116.7 / 116.7 | 165.1 / 165.1 | 0.681 / 0.681 |
| `run` | `unconstrained_3232` | 227.9 / 218.5 | 231.8 / 227.6 | 189.9 / 171.2 | 24.1 / 25.2 | 40.8 / 38.1 | 0.481 / 0.517 |
| `run` | `bounded_3232` | 207.4 / 211.8 | 210.7 / 215.8 | 156.0 / 164.0 | 33.8 / 30.6 | 46.3 / 35.7 | 0.399 / 0.351 |
| `run` | `walker_4d_t2` | 210.9 / 197.0 | 215.1 / 198.4 | 169.5 / 144.3 | 28.1 / 36.1 | 44.6 / 57.0 | 0.258 / 0.324 |
| `run` | `walker_4d_t3` | 220.5 / 218.8 | 222.2 / 218.1 | 178.6 / 175.2 | 29.4 / 33.1 | 49.8 / 49.5 | 0.352 / 0.369 |
| `run` | `walker_4d_t3_zero` | 236.1 / 236.8 | 238.6 / 240.6 | 216.1 / 213.8 | 5.8 / 9.9 | 50.2 / 45.0 | 0.870 / 0.858 |
| `run` | `walker_5d_t3` | 246.4 / 231.3 | 251.0 / 235.2 | 210.0 / 192.8 | 17.3 / 21.4 | 60.5 / 75.2 | 0.670 / 0.692 |
| `run` | `frozen_mf_3232` | 219.6 / 214.1 | 219.6 / 214.1 | 176.0 / 159.1 | 37.3 / 48.3 | 36.8 / 38.2 | 0.569 / 0.573 |
| `run` | `cumulative_3232` | 224.6 / 218.9 | 224.6 / 218.9 | 191.8 / 175.1 | 27.7 / 37.4 | 37.4 / 36.1 | 0.235 / 0.365 |
| `run` | `bounded_sigbound_3232` | 200.5 / 194.8 | 200.5 / 194.8 | 179.3 / 172.2 | 15.0 / 18.2 | 54.0 / 58.4 | 0.278 / 0.330 |
| `run` | `cumulative_sigbound_3232` | 242.8 / 245.4 | 242.8 / 245.4 | 239.8 / 243.0 | 0.0 / 0.0 | 27.9 / 26.0 | 0.941 / 0.939 |
| `run` | `cumulative_noscale_3232` | 214.1 / 192.8 | 214.1 / 192.8 | 195.4 / 185.2 | 26.5 / 0.0 | 35.9 / 50.9 | 0.259 / 0.209 |
| `flip` | `unconstrained_3232` | 473.6 / 463.4 | 476.1 / 465.9 | 458.2 / 431.1 | 0.0 / 16.5 | 59.9 / 66.1 | 0.903 / 0.903 |
| `flip` | `bounded_3232` | 487.5 / 482.2 | 490.7 / 490.6 | 435.5 / 410.5 | 26.8 / 44.4 | 83.1 / 71.3 | 0.864 / 0.841 |
| `flip` | `walker_4d_t2` | 496.1 / 479.9 | 496.3 / 487.5 | 471.1 / 428.2 | 14.0 / 30.0 | 49.7 / 70.2 | 0.844 / 0.822 |
| `flip` | `walker_4d_t3` | 501.8 / 488.6 | 503.1 / 498.0 | 463.2 / 428.7 | 23.0 / 34.5 | 62.2 / 76.1 | 0.821 / 0.831 |
| `flip` | `walker_4d_t3_zero` | 472.0 / 456.0 | 471.7 / 456.8 | 443.8 / 410.0 | 19.4 / 28.4 | 59.0 / 84.3 | 0.865 / 0.849 |
| `flip` | `walker_5d_t3` | 493.7 / 485.8 | 495.7 / 488.5 | 461.9 / 458.6 | 10.9 / 4.8 | 80.3 / 73.3 | 0.842 / 0.816 |
| `flip` | `frozen_mf_3232` | 465.5 / 444.8 | 465.5 / 444.8 | 416.2 / 402.4 | 39.6 / 32.0 | 73.7 / 85.5 | 0.953 / 0.819 |
| `flip` | `cumulative_3232` | 489.7 / 495.7 | 489.7 / 495.7 | 482.8 / 492.2 | 0.0 / 0.0 | 78.1 / 66.7 | 0.820 / 0.916 |
| `flip` | `bounded_sigbound_3232` | 479.4 / 465.5 | 479.4 / 465.5 | 468.2 / 451.1 | 0.0 / 0.0 | 74.5 / 82.9 | 0.884 / 0.781 |
| `flip` | `cumulative_sigbound_3232` | 496.2 / 486.1 | 496.2 / 486.1 | 482.6 / 442.9 | 0.0 / 43.6 | 84.4 / 51.2 | 0.728 / 0.769 |
| `flip` | `cumulative_noscale_3232` | 428.1 / 412.2 | 428.1 / 412.2 | 317.0 / 291.8 | 96.1 / 102.4 | 112.0 / 96.1 | 0.496 / 0.358 |

</details>

<details markdown="1">
<summary>Quadruped, per task (cells are `best` / final)</summary>

| Task | Arm | Mean | IQM | CVaR-20% | $\hat{\sigma}_z$ | $\hat{\sigma}_e$ | $\overline{\cos}$ |
|---|---|---|---|---|---|---|---|
| `stand` | `quadruped_3d_t2` | 922.4 / 912.1 | 930.0 / 913.3 | 870.3 / 878.8 | 23.1 / 0.0 | 113.8 / 151.1 | 0.948 / 0.963 |
| `stand` | `quadruped_3d_t3` | 907.0 / 908.6 | 910.5 / 916.8 | 848.3 / 860.8 | 17.6 / 19.8 | 149.6 / 123.8 | 0.904 / 0.895 |
| `stand` | `quadruped_4d_t3` | 891.5 / 873.7 | 897.2 / 872.8 | 810.9 / 819.2 | 34.1 / 0.0 | 181.8 / 205.2 | 0.851 / 0.826 |
| `jump` | `quadruped_3d_t2` | 670.3 / 632.5 | 673.0 / 628.9 | 640.0 / 592.2 | 0.0 / 7.4 | 118.3 / 144.0 | 0.980 / 0.947 |
| `jump` | `quadruped_3d_t3` | 662.3 / 646.5 | 658.4 / 646.0 | 635.5 / 599.4 | 0.0 / 20.5 | 123.0 / 131.8 | 0.950 / 0.885 |
| `jump` | `quadruped_4d_t3` | 656.7 / 652.3 | 658.6 / 663.7 | 612.3 / 564.9 | 17.9 / 48.9 | 114.5 / 135.5 | 0.933 / 0.908 |
| `roll` | `quadruped_3d_t2` | 832.3 / 821.7 | 838.6 / 826.5 | 759.4 / 749.9 | 30.5 / 38.2 | 165.0 / 167.9 | 0.860 / 0.856 |
| `roll` | `quadruped_3d_t3` | 867.2 / 865.6 | 869.8 / 865.5 | 832.2 / 843.4 | 11.5 / 0.0 | 101.1 / 116.9 | 0.932 / 0.906 |
| `roll` | `quadruped_4d_t3` | 850.2 / 860.2 | 852.1 / 855.5 | 808.1 / 828.0 | 0.0 / 0.0 | 159.6 / 143.5 | 0.884 / 0.891 |
| `roll_fast` | `quadruped_3d_t2` | 527.9 / 507.9 | 533.8 / 510.2 | 493.7 / 473.8 | 15.1 / 12.0 | 76.3 / 87.9 | 0.943 / 0.922 |
| `roll_fast` | `quadruped_3d_t3` | 518.7 / 525.4 | 521.3 / 525.0 | 486.3 / 507.5 | 0.0 / 0.0 | 98.7 / 79.7 | 0.920 / 0.949 |
| `roll_fast` | `quadruped_4d_t3` | 531.4 / 521.4 | 530.4 / 522.0 | 517.0 / 499.5 | 0.0 / 2.4 | 70.7 / 71.5 | 0.916 / 0.854 |

</details>

<details markdown="1">
<summary>Point Mass Maze, per task (cells are `best` / final)</summary>

| Task | Arm | Mean | IQM | CVaR-20% | $\hat{\sigma}_z$ | $\hat{\sigma}_e$ | $\overline{\cos}$ |
|---|---|---|---|---|---|---|---|
| `reach_top_left` | `maze_2d_t2` | 788.8 / 759.6 | 824.3 / 819.1 | 569.6 / 420.3 | 136.6 / 199.4 | 188.7 / 175.9 | 0.833 / 0.821 |
| `reach_top_left` | `maze_2d_t3` | 910.4 / 902.5 | 915.6 / 905.1 | 868.6 / 862.2 | 21.7 / 26.7 | 55.6 / 61.1 | 0.825 / 0.855 |
| `reach_top_left` | `maze_4d_t3` | 897.8 / 875.7 | 911.7 / 896.2 | 812.3 / 753.5 | 44.3 / 60.7 | 96.1 / 148.7 | 0.340 / 0.321 |
| `reach_top_right` | `maze_2d_t2` | 384.1 / 362.4 | 376.7 / 363.7 | 325.3 / 308.3 | 39.9 / 0.0 | 183.2 / 201.0 | 0.710 / 0.715 |
| `reach_top_right` | `maze_2d_t3` | 527.3 / 466.7 | 513.3 / 474.9 | 370.7 / 259.1 | 128.3 / 145.2 | 134.4 / 157.3 | 0.231 / 0.158 |
| `reach_top_right` | `maze_4d_t3` | 763.5 / 752.9 | 763.4 / 755.4 | 749.0 / 723.8 | 9.8 / 17.7 | 20.5 / 36.4 | 0.731 / 0.670 |
| `reach_bottom_left` | `maze_2d_t2` | 13.5 / 13.1 | 13.5 / 13.4 | 11.6 / 9.0 | 0.0 / 2.4 | 8.0 / 7.3 | 0.966 / 0.951 |
| `reach_bottom_left` | `maze_2d_t3` | 33.5 / 44.7 | 13.8 / 14.6 | 10.1 / 12.5 | 61.3 / 93.9 | 77.5 / 75.8 | 0.863 / 0.864 |
| `reach_bottom_left` | `maze_4d_t3` | 23.9 / 21.2 | 19.3 / 17.4 | 15.9 / 13.6 | 16.6 / 13.8 | 6.1 / 7.1 | 0.689 / 0.694 |
| `reach_bottom_right` | `maze_2d_t2` | 53.4 / 56.0 | 49.0 / 36.9 | 0.0 / 0.0 | 45.8 / 66.1 | 43.1 / 73.5 | 0.522 / 0.510 |
| `reach_bottom_right` | `maze_2d_t3` | 175.1 / 168.2 | 159.7 / 167.3 | 0.0 / 0.0 | 165.4 / 154.7 | 134.2 / 153.7 | 0.181 / 0.319 |
| `reach_bottom_right` | `maze_4d_t3` | 388.9 / 364.0 | 422.2 / 379.9 | 7.3 / 9.8 | 324.0 / 305.2 | 54.8 / 111.3 | 0.466 / 0.414 |

</details>

<!-- END generated: per_task -->

## Appendix D: Provenance and regeneration commands

### Training runs

<!-- BEGIN generated: runs -->

| Arm | Run directory under `artifacts/anfis-mf-constraints/` | Finished runs | Training commit |
|---|---|---|---|
| `unconstrained_3232` | `stage2-walker-pilot/unconstrained_gaussian` | 10 | `d9412c5` |
| `bounded_3232` | `stage2-walker-pilot/constrained_bounded` | 10 | `d8162b3`, `d9412c5` |
| `walker_4d_t2` | `stage3-multidomain/walker_4d_t2` | 10 | `7858abc` |
| `walker_4d_t3` | `stage3-multidomain/walker_4d_t3` | 10 | `7858abc` |
| `walker_4d_t3_zero` | `stage3-multidomain/walker_4d_t3_zero` | 10 | `c06561e` |
| `walker_5d_t3` | `stage3-multidomain/walker_5d_t3` | 10 | `88bcf2c` |
| `quadruped_3d_t2` | `stage3-multidomain/quadruped_3d_t2` | 10 | `7858abc` |
| `quadruped_3d_t3` | `stage3-multidomain/quadruped_3d_t3` | 10 | `7858abc` |
| `quadruped_4d_t3` | `stage3-multidomain/quadruped_4d_t3` | 10 | `88bcf2c` |
| `maze_2d_t2` | `stage3-multidomain/maze_2d_t2` | 10 | `7858abc` |
| `maze_2d_t3` | `stage3-multidomain/maze_2d_t3` | 10 | `7858abc` |
| `maze_4d_t3` | `stage3-multidomain/maze_4d_t3` | 10 | `88bcf2c` |
| `frozen_mf_3232` | `stage2-walker-pilot/frozen_mf` | 3 | `d8162b3` |
| `cumulative_3232` | `stage2-walker-pilot/constrained_cumulative` | 3 | `d8162b3` |
| `bounded_sigbound_3232` | `stage2-walker-pilot/constrained_bounded_sigbound` | 3 | `8c44ef2` |
| `cumulative_sigbound_3232` | `stage2-walker-pilot/constrained_cumulative_sigbound` | 3 | `8c44ef2` |
| `cumulative_noscale_3232` | `stage2-walker-pilot/constrained_cumulative_noscale` | 3 | `8c44ef2` |

<!-- END generated: runs -->

### FB checkpoints

<!-- BEGIN generated: checkpoints -->

| FB checkpoint | SHA256 |
|---|---|
| `artifacts/runs/fb/point_mass_maze-T6.5-zsrl-159/checkpoints/840000.pt` | `e008cbd9cef5df61d527c62b4395d837d7af5298cf165d5e7b657d2063c030a5` |
| `artifacts/runs/fb/quadruped-T6.5-zsrl-155/checkpoints/220000.pt` | `968d13de2c8920dd013cf4c8b02d6a99ceb19ff51a614ed46a21c40b39bddb6e` |
| `artifacts/runs/fb/walker-T4.1.3.1-zsrl-297/checkpoints/660000.pt` | `9b194f3546a8377ce8d918c1f4512571b1123166333d6dd3948b71cc48bc31a8` |

<!-- END generated: checkpoints -->

### Artifacts

| Path | Content |
|---|---|
| `artifacts/anfis-mf-constraints/heldout_eval/shards/` | Per-domain evaluation output and logs |
| `artifacts/anfis-mf-constraints/heldout_eval/merged/` | Merged episodes and latents |
| `artifacts/anfis-mf-constraints/heldout_eval/merged/summary/` | Per-task and per-domain summaries, `heldout_ablation_summary.json` |
| `configs/anfis-mf-constraints/heldout_manifests/` | Manifests, `generate.py` and `build_heldout_report.py` |

### Regenerate

Run from the repository root. Evaluation needs a GPU. The other steps run on CPU. The evaluation was run at commit `362a949`.

```bash
MANIFESTS=configs/anfis-mf-constraints/heldout_manifests
OUT=artifacts/anfis-mf-constraints/heldout_eval

# 1. manifests
uv run python $MANIFESTS/generate.py

# 2. evaluation, one shard per domain
run_domain() {
  local domain=$1; shift
  local methods=()
  for arm in "$@"; do methods+=("$arm (best)" "$arm (final)"); done
  CUDA_VISIBLE_DEVICES=0 uv run python $MANIFESTS/generate.py eval --domains $domain \
    --methods "${methods[@]}" --manifest-overrides $domain=$MANIFESTS/$domain.json \
    --device cuda:0 --eval-seeds-start 25 --num-eval-seeds 20 --eval-batch-size 1 \
    --implied-ref-seed 42 --out-dir $OUT/shards/$domain --resume
}
run_domain walker unconstrained_3232 bounded_3232 walker_4d_t2 walker_4d_t3 walker_4d_t3_zero \
  walker_5d_t3 frozen_mf_3232 cumulative_3232 bounded_sigbound_3232 cumulative_sigbound_3232 \
  cumulative_noscale_3232
run_domain quadruped quadruped_3d_t2 quadruped_3d_t3 quadruped_4d_t3
run_domain point_mass_maze maze_2d_t2 maze_2d_t3 maze_4d_t3

# 3. merge and analyze
uv run python zero_shot_rl/analysis/latent_z_stability.py --mode merge \
  --in-dirs $OUT/shards/walker $OUT/shards/quadruped $OUT/shards/point_mass_maze --out-dir $OUT/merged
uv run python zero_shot_rl/analysis/latent_z_stability.py --mode analyze --in-dir $OUT/merged

# 4. tables, figures 7 and 8, summary JSON (the default held-out seeds are 45..64, this report is on 25..44)
CUDA_VISIBLE_DEVICES="" uv run python $MANIFESTS/build_heldout_report.py --eval-seeds-start 25
```
