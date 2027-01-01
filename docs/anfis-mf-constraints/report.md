# ANFIS membership constraints and multi-domain rule grids

Author: Chih-Chung, Chang. Date: 2026-12-29.

Run code: `85974cf` with config commits `d8162b3`, `8c44ef2`, `d9412c5`, `7858abc`, `c06561e`. Analysis code: branch `feat/anfis-mf-zero-order-report`.

Scope: 105 sep-CMA-ES runs on `idlab1` (RTX 5090, CUDA), clean environments only. Provenance and the one command that rebuilds every number and figure are in Appendix D.

> **Read first: these are selection numbers, not test numbers.** Every return in this report comes from the training-loop validation episodes on seeds 5..24, the same episodes that pick the best checkpoint. Paper test numbers are in the [held-out ablation report](heldout-ablation-report.md). Membership-health metrics are computed offline on 10,000 reference states per domain, not on rollout states.

## Summary

**Core question.** Can we constrain the membership functions (MFs) of the ANFIS task-weight model so that its rules stay readable, without losing return?

**Verdict: yes.** Use bounded ordered centers with spacing-coupled widths and a smaller CMA-ES step on MF parameters (`constrained_bounded`). Terms never cross and very few rules die. Return is on par with the unconstrained model. It is not clearly higher: the 3-seed gain shrinks to +8.7 points at 10 seeds, with a 95% interval of -6.3 to +22.8. The paper adopts `constrained_bounded` with 3 terms on every reward state input ([details](#adopted-configuration-for-the-paper)).

### Stage 2: seven arms on Walker (grid 3,2,3,2, 3 seeds)

"Order violations" counts adjacent term pairs whose centers are swapped, summed over 12 models (72 pairs). A "dead" rule has mean firing below 0.001.

<!-- BEGIN generated: main_stage2 -->

| Arm | What differs | Params | Final IQM | Select IQM | Order violations | Dead rules (%) | Verdict |
|---|---|---|---|---|---|---|---|
| unconstrained | free centers and widths | 200 | 587.4 | 587.4 | 14 | 18.5 | baseline, terms cross and rules die |
| frozen MF | warm-start MFs, never searched | 180 | 584.0 | 584.5 | 0 | 0.0 | healthy, but slightly lower return |
| bounded centers | ordered centers inside data range | 200 | 608.5 | 608.5 | 0 | 0.5 | best 3-seed return, ordered |
| cumulative centers | ordered centers, free range | 200 | 599.7 | 605.7 | 0 | 0.0 | close second, ordered |
| bounded centers + bounded sigma | bounded centers, width not tied to spacing | 200 | 594.3 | 595.5 | 0 | 1.9 | ordered, wider overlap |
| cumulative + bounded sigma | cumulative, width not tied to spacing | 200 | 568.0 | 582.3 | 0 | 1.4 | lower return |
| cumulative, no MF init scale | no smaller MF step size | 200 | 552.2 | 552.2 | 0 | 11.6 | lowest return, more dead rules |

<!-- END generated: main_stage2 -->

### Stage 3: uniform rule grids on three domains (10 seeds)

All rows use bounded centers unless marked. Grid "3,2,3,2" lists terms per sensor. IQM is the interquartile mean over the four tasks of each domain at 800k steps (final) or at the best shared checkpoint (select). "Zero-shot" is the step 0 latent $z_r$ of the same runs.

<!-- BEGIN generated: main_stage3 -->

| Domain | Grid | Rules | Params | Final IQM | Select IQM | Seed std | Zero-shot IQM | Dead rules (%) | Effective rules (%) |
|---|---|---|---|---|---|---|---|---|---|
| Walker | 3,2,3,2 unconstrained | 36 | 200 | 586.5 | 586.5 | 16.0 | 325.3 | 23.4 | 50.5 |
| Walker | 2,2,2,2 | 16 | 96 | 585.0 | 586.8 | 26.2 | 325.3 | 0.0 | 89.4 |
| Walker | 3,2,3,2 | 36 | 200 | 595.2 | 600.0 | 20.6 | 325.3 | 1.5 | 79.7 |
| Walker | 3,3,3,3 | 81 | 429 | 588.5 | 594.9 | 43.2 | 325.3 | 9.1 | 67.8 |
| Walker | 3,3,3,3 zero-order | 81 | 105 | 574.2 | 580.7 | 16.4 | 325.3 | 53.5 | 29.3 |
| Quadruped | 2,2,2 | 8 | 44 | 759.0 | 780.4 | 34.8 | 745.7 | 0.0 | 97.5 |
| Quadruped | 3,3,3 | 27 | 126 | 774.6 | 781.0 | 17.5 | 745.7 | 1.5 | 75.9 |
| Point Mass Maze | 2,2 | 4 | 20 | 236.8 | 236.8 | 27.7 | 0.0 | 0.0 | 98.3 |
| Point Mass Maze | 3,3 | 9 | 39 | 336.3 | 356.2 | 73.5 | 0.0 | 0.0 | 91.4 |

<!-- END generated: main_stage3 -->

## Finding 1: constraints buy rule health at no measurable return cost

**Idea.** Unconstrained Gaussian centers and widths can drift anywhere during evolutionary search. Reparameterize them so order and width bounds hold for any parameter value.

**What happened.** At 3 seeds bounded centers (608.5) and cumulative centers (599.7) finish above the unconstrained baseline (587.4), and no constrained arm has a swapped pair. At 10 seeds the bounded arm and the baseline are level on return.

**Why, and the catch.** The smaller MF step (`mf_init_scale` = 0.2) matters: without it the cumulative arm loses 47 points of 3-seed final IQM and 11.6% of its rules die. Frozen warm-start MFs also reach 584.0, so learning the MFs adds little return on Walker. The case for learned constrained MFs rests on readability and rule health. Three seeds cannot rank the close arms.

![Stage 2 arms: return and rule health](figures/fig1_stage2_ablation_pareto.png)

*Figure 1. Left: Walker IQM per arm over 3 seeds. Bar is final IQM, diamond is select IQM, dots are seeds, stars are the 10-seed final IQM, and the dashed line is the unconstrained 3-seed baseline. The axis starts at 450. Right: final IQM against the share of dead rules. A cross marks an arm with swapped terms.*

## Finding 2: without constraints the terms lose their meaning

**Idea.** A rule such as "height is Low" only means something if the Low term stays below the Mid term.

**What happened.** Across 10 seeds and 4 tasks, the unconstrained model has 40 swapped pairs out of 240, in 29 of 40 models. The constrained model has none. Dead rules fall from 23.4% to 1.5%, and blown-up widths ($\sigma > 3$ in standardized units) from 12.3% to 2.0%.

**Why, and the catch.** Ordering is guaranteed by construction. Positions are not. Constrained centers still move between seeds, most for horizontal velocity and angular momentum, and a center can sit in the sparse tail of the data. The spread per term is in Appendix B.

![Walker membership functions before and after](figures/fig2_walker_mf_before_after.png)

*Figure 2. Walker walk, median-return seed of each model. Curves are the learned MFs in physical units, colored by stored term index. Grey bars are the histogram of 10,000 reference states, scaled to 1. Dashed lines are centers. $\Pi$ is the overlap of adjacent terms (Appendix A). Red titles flag swapped order or a collapsed or blown-up width.*

![All ten seeds overlaid](figures/fig3_walker_mf_10seed_consistency.png)

*Figure 3. Walker walk, all 10 seeds. Thin lines are single seeds. The thick line is the pointwise median per stored term, so a low or jagged thick line means the seeds disagree. Top row unconstrained, bottom row constrained.*

## Finding 3: small grids are enough on Walker and Quadruped, Maze needs three terms

**Idea.** Give each domain exactly the sensors its reward functions read, then compare 2 and 3 terms per sensor.

**What happened.** On Walker, 16, 36 and 81 rules finish within noise of each other. On Quadruped, 27 rules beat 8 rules by 15.6 points per seed (95% interval -4.2 to +38.4), also within noise. On Point Mass Maze, 9 rules beat 4 rules by 123.4 points per seed (interval +70.9 to +174.9, 9 of 10 seeds).

**Why, and the catch.** Larger grids cost rule health: 81 Walker rules leave 9.1% dead. On Quadruped the adapted model adds only 13 to 29 points over zero-shot, and jump does not improve at all with 2 terms (666.0 against 666.0). On Maze the two bottom tasks stay low at every grid. Maze IQM is the mean of the two middle tasks, which here are top-right and bottom-right.

**Zero-order consequents (post-hoc / descriptive).** Dropping the linear slopes in $f_k(x)$ on Walker 3,3,3,3 (`cmaes_walker_4d_t3_zero.yaml`, 10 seeds, 81 rules, 105 parameters) lowers final IQM from 588.5 to 574.2 (seed-paired -14.2, 95% CI -43.0 to +21.5, 3 of 10 seeds, seed std 16.4). Stand drops from 813.6 to 774.3 and flip from 500.5 to 469.5, while walk is flat at 679.0 against 676.5 and run rises from 230.0 to 242.0. The severe cost is membership health: dead rules jump from 9.1% to 53.5%, effective rules fall from 67.8% to 29.3%, collapsed $\sigma$ rises from 5.8% to 17.9%, and coverage p05 drops from 0.191 to 0.010. Without consequent slopes, the search pushes MF centers into the tails and narrows widths to synthesize local gradients. First-order 2,2,2,2 uses fewer parameters (96 against 105) with higher return (585.0) and 0.0% dead rules.

![Ten-seed overlay of three-term grids](figures/fig4_multidomain_mf_t3.png)

*Figure 4. Constrained 3-term MFs over 10 seeds for one task per domain (Walker walk, Quadruped roll, Maze reach_top_left). Line styles as in Figure 3.*

![Returns and rule health of each grid](figures/fig5_stage3_rule_grid_summary.png)

*Figure 5. Top: select and final IQM per grid with one dot per seed (number: final IQM). The y axis differs per domain. Bottom left: dead rules as a share of all rules $R$. Bottom right: effective number of rules (perplexity of mean firing) over $R$.*

![Maze rule regions and learned weight field](figures/fig6_maze_2d_rule_map.png)

*Figure 6. Point Mass Maze, grid 3,3, median-return seed. Left: the rule with the highest firing at each position, dotted lines at learned centers, star at the task target, grey cross for the inner walls. Right: the state weight the ANFIS assigns at each position (red positive, blue negative).*

**Read Figure 6 with care.** The learned weight is not a picture of the task reward. It need not peak at the target, and for reach_top_right it is negative there. Only the latent $z$, a weighted sum of backward embeddings, reaches the policy, so a weight field can steer well without looking like the reward.

## Finding 4: what the rules say

Each rule reads "IF the sensors match these terms THEN the state weight is $f_k(x)$". Coefficients are centred on the rule's own mean state, so the first number is the weight at the middle of the rule. $\Delta\theta_k$ is how far $z$ turns when the rule is removed. † marks a sensor whose stored terms are swapped. Symbols: $h$ height, $u$ upright, $v$ velocity, $L$ angular momentum.

**Unconstrained, Walker walk (top 4 of 36 by $\Delta\theta_k$).** Words are assigned by sorting centers afterwards, so the same stored rule reads differently from seed to seed.

<!-- BEGIN generated: main_rules_unconstrained -->

| Rule | IF | THEN $f_k$ | Share (%) | $\Delta\theta_k$ (deg) |
|---|---|---|---|---|
| 17 | $h$ Low †, $u$ Inverted/Tilted, $v$ Fast †, $L$ High | $-2.86 + 11.4\,(h - 0.552) - 0.41\,(u + 0.271) - 0.694\,(v - 0.592) - 0.0562\,(L - 9.51)$ | 7.9 | 18.8 |
| 16 | $h$ Low †, $u$ Inverted/Tilted, $v$ Fast †, $L$ Low | $-3.58 - 1.52\,(h - 0.546) + 3.28\,(u + 0.265) + 0.472\,(v - 0.398) - 0.0517\,(L - 4.55)$ | 7.2 | 13.7 |
| 25 | $h$ High †, $u$ Inverted/Tilted, $v$ Slow †, $L$ High | $4.47 + 0.184\,(h - 1.26) + 2.72\,(u - 0.396) + 0.67\,(v - 0.399) + 0.178\,(L - 12.1)$ | 1.7 | 5.5 |
| 0 | $h$ Mid †, $u$ Inverted/Tilted, $v$ Slow †, $L$ Low | $0.5 + 2.63\,(h - 0.716) + 3.74\,(u + 0.0699) + 1.5\,(v - 0.312) - 0.00864\,(L - 4.11)$ | 4.0 | 4.9 |

<!-- END generated: main_rules_unconstrained -->

**Constrained, Walker walk (top 4 of 36).** Term words follow stored order in every seed.

<!-- BEGIN generated: main_rules_constrained -->

| Rule | IF | THEN $f_k$ | Share (%) | $\Delta\theta_k$ (deg) |
|---|---|---|---|---|
| 0 | $h$ Low, $u$ Inverted/Tilted, $v$ Backward, $L$ Low | $-3.1 - 2.22\,(h - 0.469) + 2.02\,(u + 0.358) + 0.841\,(v + 1.03) + 0.013\,(L + 5.54)$ | 4.9 | 23.2 |
| 1 | $h$ Low, $u$ Inverted/Tilted, $v$ Backward, $L$ High | $4.95 - 0.059\,(h - 0.47) - 2.73\,(u + 0.358) - 1.67\,(v + 0.973) - 0.0695\,(L + 2.14)$ | 2.6 | 19.0 |
| 10 | $h$ Low, $u$ Upright, $v$ Fast, $L$ Low | $-4.11 - 1.63\,(h - 0.516) + 2.8\,(u + 0.19) - 0.985\,(v - 1.83) - 0.0865\,(L - 14.8)$ | 2.5 | 18.3 |
| 28 | $h$ High, $u$ Inverted/Tilted, $v$ Fast, $L$ Low | $5.14 + 8.53\,(h - 0.987) + 0.616\,(u - 0.171) + 1.22\,(v - 1.78) + 0.0248\,(L - 17.4)$ | 2.1 | 17.5 |

<!-- END generated: main_rules_constrained -->

**Maze 3,3, reach_top_left (top 4 of 9).**

<!-- BEGIN generated: main_rules_maze -->

| Rule | IF | THEN $f_k$ | Share (%) | $\Delta\theta_k$ (deg) |
|---|---|---|---|---|
| 7 | $x$ Right, $y$ Center | $2.46 + 2.72\,(x - 0.0112) + 18.9\,(y - 0.129)$ | 17.8 | 41.1 |
| 0 | $x$ Left, $y$ Bottom | $-5.34 + 12.3\,(x + 0.241) - 1.4\,(y + 0.000866)$ | 6.9 | 35.6 |
| 8 | $x$ Right, $y$ Top | $-3.9 - 0.977\,(x + 0.0016) - 23.1\,(y - 0.25)$ | 5.8 | 22.6 |
| 1 | $x$ Left, $y$ Center | $-2.57 + 17.9\,(x + 0.241) + 11.4\,(y - 0.12)$ | 8.4 | 20.5 |

<!-- END generated: main_rules_maze -->

Term words are rank names, so always read the center. For example, the lowest velocity term of constrained Walker walk has a median center of about +0.04 m/s across seeds, although it is named Backward. All rule tables are in Appendix C.

## Adopted configuration for the paper

This is the pick for the paper, made after seeing the results above (post-hoc / descriptive).

**MF parameterization (`constrained_bounded`).** Use it for every main run and as the reference row of every ablation.

- `constrained_gaussian` with `center_mode` = `bounded`, `center_bounds_from_data` = true, `center_margin` = 0.5 and `delta_min` = 0.25.
- `sigma_mode` = `spacing_coupled`, `alpha_min` = 0.35, `alpha_max` = 0.85, `init_alpha` = 0.6, `min_sigma` = 0.15, `max_sigma` = 4.0.
- `param_scope` = `all` and `mf_init_scale` = 0.2.

**Why.** None of its 320 models has a swapped pair. Dead rules on Walker 3,2,3,2 fall from 23.4% to 1.5%, and return is level with the unconstrained model. A width not tied to spacing gave more overlap and lower 3-seed return (594.3 against 608.5). Removing `mf_init_scale` was tested only on cumulative centers, where it cost 47 points.

**Main tables use 3 terms on every reward state input with `first_order` consequents.**

| Domain | Sensors | Grid | Rules / params | Config in `configs/anfis-mf-constraints/stage3/` | Role in paper |
|---|---|---|---|---|---|
| Walker | `torso_height`, `torso_upright`, `horizontal_velocity`, `angmomentum` | 3,3,3,3 | 81 / 429 | `cmaes_walker_4d_t3.yaml` | Main table (10 seeds, CUDA) |
| Quadruped | `torso_upright`, `com_height`, `torso_speed` | 3,3,3 | 27 / 126 | `cmaes_quadruped_3d_t3.yaml` | Main table (10 seeds, CUDA) |
| Point Mass Maze | `pos_x`, `pos_y` | 3,3 | 9 / 39 | `cmaes_maze_2d_t3.yaml` | Main table (10 seeds, CUDA) |

One rule for all domains avoids hand-tuned term counts such as 3,2,3,2, 2,3,3,2 or 3,3,2,2.

- **Maze:** 3 terms beat 2 by 123.4 points per seed (9 of 10 seeds). This is the only clear return gain.
- **Quadruped:** the seed std halves (17.5 against 34.8) and all four final task scores rise. The mean gain of 15.6 points is within noise.
- **Walker:** return is within noise of 2 terms and of 3,2,3,2. The catch is rule health. Dead rules reach 9.1% (0.0% at 16 rules, 1.5% at 36) and the seed std is 43.2.

**Ablation tables.**

1. **Rule resolution (run).** 2 against 3 terms on all three domains, plus Walker 3,2,3,2. It shows 16 Walker rules already match 81 with no dead rules, Quadruped varies less across seeds at 27 rules, and Maze gains from 3 terms.
2. **MF constraints (run, 3 seeds).** The seven Stage 2 arms on Walker 3,2,3,2: unconstrained, frozen MF, bounded or cumulative centers, coupled or untied width, and cumulative centers without `mf_init_scale`.
3. **Consequent order (run, 10 seeds, Walker 3,3,3,3).** Zero-order against first-order at 81 rules, showing lower return on stand and flip and 53.5% dead rules, so fewer rules with first-order consequents (2,2,2,2) dominate zero-order on both return and rule health.
4. **Sensor expansion (not yet run).** Add `torso_vel_x` on Quadruped, and `vel_x` and `vel_y` on Maze, as defined in `configs/anfis/`. Run them on CUDA with `constrained_bounded`, so every row shares the zero-shot latent $z_r$ from after the 2026-12-10 random-stream change.

## What this report does not prove

- **No comparison with legacy T6.5 on Quadruped or Maze.** A change on 2026-12-10 moved the random stream of the reference set, and these runs use CUDA where T6.5 used CPU. The zero-shot latent itself moved: Quadruped zero-shot IQM is 745.7 here and 538.8 in legacy T6.5, and Maze reach_top_left is 858.3 here and 929.7 there. Per-task values are in Appendix A.
- **Maze capacity is limited.** The model spans at most $R(D+1) = 12$ or $27$ directions of a latent with $d_z = 100$. The 4-sensor ablation with velocity has not been rerun on CUDA.
- **Clean environments only.** `constrained_gaussian` has not been tested under shifted dynamics.
- **The 7-arm sweep used 3 seeds.** Only the bounded arm and the unconstrained baseline have 10 seeds.
- **Readability is not causal explanation.** $\Delta\theta_k$ measures the latent, not the return. We did not remove rules and roll out the policy.

## Appendix A: specification

### Membership functions

Inputs are z-scored, $\tilde{x}_d = (x_d - m_d) / s_d$. Term $m$ of sensor $d$ is $\mu_{d,m}(x_d) = \exp(-\tfrac{1}{2} ((\tilde{x}_d - c_{d,m}) / \sigma_{d,m})^2)$.

`ConstrainedGaussianMembership` sets centers and widths from free parameters:

- Bounded mode: $c_{m} = c_{\text{low}} + (m - 1) \delta + S \sum_{j \le m} \text{softmax}(\ell)_j$ with slack $S = c_{\text{high}} - c_{\text{low}} - (M - 1)\delta$ and $\delta = 0.25$. The bounds are the data minimum and maximum with a margin of 0.5.
- Cumulative mode: the first center is free, later gaps are $\delta + \text{softplus}(r)$.
- Spacing-coupled width: $\sigma_m = \alpha_m \cdot \text{spacing}_m$ with $\alpha_m \in [0.35, 0.85]$, clipped to $[0.15, 4.0]$.
- Bounded width: $\sigma_m \in [0.15, 4.0]$, independent of the centers.

`mf_init_scale` = 0.2 multiplies the initial sep-CMA-ES step of MF coordinates only. Consequent coordinates keep scale 1. The base step is 0.5, population 16, 800k environment steps, with 20 evaluation episodes per task every 40k steps.

### Rules, firing and metrics

Rule $k$ picks one term per sensor. Firing is $\bar{w}_k(x) = \text{softmax}_k (\sum_d \log \mu_{d,k_d}(x_d) / \sqrt{D})$, so the effective width inside the firing is $D^{1/4}$ times the plotted $\sigma$. The output is $y(x) = \sum_k \bar{w}_k(x) f_k(x)$ and the latent is $z = \sqrt{d_z} \cdot \text{normalize}(\sum_n y(x_n) B(x_n))$. The zero-order ablation sets $f_k(x) = c_k$, one constant per rule (105 parameters on Walker 3,3,3,3).

- Printed rule: $f_k(x) = \bar{r}_k + \sum_d W_{kd} (x_d - \bar{x}_{kd})$ in physical units, where $\bar{x}_{kd}$ is the firing-weighted mean state of the rule.
- Active range: firing-weighted 10th and 90th percentile of each sensor.
- Share: mean of $\bar{w}_k$ over the reference states.
- $\Delta\theta_k$: angle between $z$ and the latent rebuilt without rule $k$, without renormalizing the other weights.
- Overlap: $\Pi_{m,m+1} = \exp(-(c_{m+1} - c_m)^2 / (2 (\sigma_m + \sigma_{m+1})^2))$.
- Collapsed and blown-up widths: $\sigma < 0.25$ and $\sigma > 3$ in standardized units.
- Dead, max firing: the rule stays below 0.001 on every state. Dead, mean firing: its average is below 0.001.
- Effective rules: $\exp(H)$ of the mean firing, divided by $R$.

### Reward sensors

| Domain | Sensors | What the rewards read |
|---|---|---|
| Walker | `torso_height`, `torso_upright`, `horizontal_velocity`, `angmomentum` | stand: height and upright. walk, run: plus velocity (1 and 8 m/s). flip: plus angular momentum |
| Quadruped | `torso_upright`, `com_height`, `torso_speed` | stand: upright. jump: plus CoM height. roll, roll_fast: plus speed (0.5 and 5 m/s) |
| Point Mass Maze | `pos_x`, `pos_y` | distance to the task target. The reward also penalizes control effort, which no state sensor covers |

### Reference states and representative models

Histograms, audits and rule tables use 10,000 real states per domain. Walker and Quadruped reuse the `posthoc-anfis-projection` reference files. Maze draws 10,000 dataset states with `numpy.random.default_rng(42)` and embeds them with the frozen FB backward network on CPU. The Walker latent rebuilt on these states matches the executed latent (0.0 degrees). Quadruped and Maze differ by 5 to 6 degrees because the states are not the run's own sample (column "Latent angle to run").

Rule tables and Figures 2 and 6 use the median-return seed: the lower median of the 10 final task scores, ties to the lowest seed. They use the `_final.pt` models.

Each rule table is checked against the saved model evaluated in float64: firing is recomputed from the printed physical centers and widths, and the maximum difference is printed above each table. The run-time float32 forward pass itself differs from the float64 value by up to about $10^{-4}$. Printed coefficients are rounded to 3 digits. Full precision is in `rule_tables.json` (Appendix D).

### Legacy T6.5 reference (not comparable)

Legacy rows are CPU runs on DiCOS before the 2026-12-10 random-stream change. They are listed for context. Compare their zero-shot rows with those in Appendix B before reading anything into the difference.

<!-- BEGIN generated: app_a_legacy_walker -->

| Arm | Seeds | Checkpoint | stand | walk | run | flip | All-task IQM | Per-seed final IQM, mean ± std |
|---|---|---|---|---|---|---|---|---|
| legacy T6.5, DiCOS CPU | 10 | final, 800k | 790.6 | 699.5 | 226.4 | 449.8 | 574.7 | 574.7 ± 17.6 |
| legacy T6.5, DiCOS CPU | 10 | select, 640k | 790.2 | 691.0 | 221.5 | 458.8 | 574.9 |  |
| legacy T6.5, DiCOS CPU | 10 | zero-shot, step 0 | 594.5 | 279.0 | 148.8 | 334.7 | 306.8 |  |

<!-- END generated: app_a_legacy_walker -->

<!-- BEGIN generated: app_a_legacy_quadruped -->

| Arm | Seeds | Checkpoint | stand | jump | roll | roll_fast | All-task IQM | Per-seed final IQM, mean ± std |
|---|---|---|---|---|---|---|---|---|
| legacy T6.5, DiCOS CPU | 10 | final, 800k | 887.5 | 623.7 | 816.2 | 512.1 | 719.9 | 713.9 ± 33.0 |
| legacy T6.5, DiCOS CPU | 10 | select, 760k | 887.1 | 635.5 | 863.7 | 514.8 | 749.6 |  |
| legacy T6.5, DiCOS CPU | 10 | zero-shot, step 0 | 667.1 | 485.7 | 591.9 | 381.7 | 538.8 |  |

<!-- END generated: app_a_legacy_quadruped -->

<!-- BEGIN generated: app_a_legacy_point_mass_maze -->

| Arm | Seeds | Checkpoint | reach_top_left | reach_top_right | reach_bottom_left | reach_bottom_right | All-task IQM | Per-seed final IQM, mean ± std |
|---|---|---|---|---|---|---|---|---|
| legacy T6.5, DiCOS CPU | 10 | final, 800k | 857.5 | 737.6 | 20.0 | 372.8 | 555.2 | 555.6 ± 139.3 |
| legacy T6.5, DiCOS CPU | 10 | select, 800k | 857.5 | 737.6 | 20.0 | 372.8 | 555.2 |  |
| legacy T6.5, DiCOS CPU | 10 | zero-shot, step 0 | 929.7 | 0.0 | 0.0 | 0.0 | 0.0 |  |

<!-- END generated: app_a_legacy_point_mass_maze -->

## Appendix B: stratified tables

All analyses here are (post-hoc / descriptive). No test was pre-registered.

### Stage 2 per task

<!-- BEGIN generated: app_b_pilot -->

<details markdown="1">
<summary>Stage 2, 3 seeds, per task</summary>

| Arm | Seeds | Checkpoint | stand | walk | run | flip | All-task IQM | Per-seed final IQM, mean ± std |
|---|---|---|---|---|---|---|---|---|
| unconstrained | 3 | final, 800k | 787.4 | 711.2 | 223.6 | 463.5 | 587.4 | 587.4 ± 16.5 |
| unconstrained | 3 | select, 800k | 787.4 | 711.2 | 223.6 | 463.5 | 587.4 |  |
| unconstrained | 3 | zero-shot, step 0 | 483.4 | 343.9 | 167.9 | 306.6 | 325.3 |  |
| frozen MF | 3 | final, 800k | 812.6 | 706.7 | 227.8 | 461.2 | 584.0 | 584.0 ± 2.3 |
| frozen MF | 3 | select, 720k | 805.7 | 699.5 | 225.9 | 469.5 | 584.5 |  |
| frozen MF | 3 | zero-shot, step 0 | 483.4 | 343.9 | 167.9 | 306.6 | 325.3 |  |
| bounded centers | 3 | final, 800k | 810.1 | 724.1 | 241.8 | 492.9 | 608.5 | 608.5 ± 2.1 |
| bounded centers | 3 | select, 800k | 810.1 | 724.1 | 241.8 | 492.9 | 608.5 |  |
| bounded centers | 3 | zero-shot, step 0 | 483.4 | 343.9 | 167.9 | 306.6 | 325.3 |  |
| cumulative centers | 3 | final, 800k | 815.3 | 706.4 | 225.2 | 493.0 | 599.7 | 599.7 ± 20.6 |
| cumulative centers | 3 | select, 600k | 800.6 | 713.5 | 225.1 | 498.0 | 605.7 |  |
| cumulative centers | 3 | zero-shot, step 0 | 483.4 | 343.9 | 167.9 | 306.6 | 325.3 |  |
| bounded centers + bounded sigma | 3 | final, 800k | 806.8 | 693.1 | 214.8 | 495.5 | 594.3 | 594.3 ± 15.1 |
| bounded centers + bounded sigma | 3 | select, 760k | 808.2 | 714.8 | 213.9 | 476.2 | 595.5 |  |
| bounded centers + bounded sigma | 3 | zero-shot, step 0 | 483.4 | 343.9 | 167.9 | 306.6 | 325.3 |  |
| cumulative + bounded sigma | 3 | final, 800k | 834.2 | 656.1 | 248.9 | 479.8 | 568.0 | 568.0 ± 44.5 |
| cumulative + bounded sigma | 3 | select, 640k | 819.5 | 660.7 | 241.5 | 503.9 | 582.3 |  |
| cumulative + bounded sigma | 3 | zero-shot, step 0 | 483.4 | 343.9 | 167.9 | 306.6 | 325.3 |  |
| cumulative, no MF init scale | 3 | final, 800k | 810.9 | 674.7 | 210.1 | 429.8 | 552.2 | 552.2 ± 70.8 |
| cumulative, no MF init scale | 3 | select, 800k | 810.9 | 674.7 | 210.1 | 429.8 | 552.2 |  |
| cumulative, no MF init scale | 3 | zero-shot, step 0 | 483.4 | 343.9 | 167.9 | 306.6 | 325.3 |  |

</details>

<!-- END generated: app_b_pilot -->

### Ten-seed baseline and bounded arm

<!-- BEGIN generated: app_b_ten_seed -->

| Arm | Seeds | Checkpoint | stand | walk | run | flip | All-task IQM | Per-seed final IQM, mean ± std |
|---|---|---|---|---|---|---|---|---|
| unconstrained | 10 | final, 800k | 799.8 | 707.2 | 224.9 | 465.9 | 586.5 | 586.5 ± 16.0 |
| unconstrained | 10 | select, 800k | 799.8 | 707.2 | 224.9 | 465.9 | 586.5 |  |
| unconstrained | 10 | zero-shot, step 0 | 483.4 | 343.9 | 167.9 | 306.6 | 325.3 |  |
| bounded centers | 10 | final, 800k | 808.2 | 701.9 | 220.4 | 488.5 | 595.2 | 595.2 ± 20.6 |
| bounded centers | 10 | select, 760k | 805.7 | 710.2 | 216.2 | 489.8 | 600.0 |  |
| bounded centers | 10 | zero-shot, step 0 | 483.4 | 343.9 | 167.9 | 306.6 | 325.3 |  |

<!-- END generated: app_b_ten_seed -->

### Stage 3 per task: Walker

<!-- BEGIN generated: app_b_walker -->

| Arm | Seeds | Checkpoint | stand | walk | run | flip | All-task IQM | Per-seed final IQM, mean ± std |
|---|---|---|---|---|---|---|---|---|
| 2,2,2,2 | 10 | final, 800k | 792.7 | 681.4 | 217.5 | 488.6 | 585.0 | 585.0 ± 26.2 |
| 2,2,2,2 | 10 | select, 720k | 797.9 | 680.7 | 215.1 | 493.0 | 586.8 |  |
| 2,2,2,2 | 10 | zero-shot, step 0 | 483.4 | 343.9 | 167.9 | 306.6 | 325.3 |  |
| 3,3,3,3 | 10 | final, 800k | 813.6 | 676.5 | 230.0 | 500.5 | 588.5 | 588.5 ± 43.2 |
| 3,3,3,3 | 10 | select, 760k | 816.8 | 691.1 | 230.4 | 498.8 | 594.9 |  |
| 3,3,3,3 | 10 | zero-shot, step 0 | 483.4 | 343.9 | 167.9 | 306.6 | 325.3 |  |
| 3,3,3,3 zero-order | 10 | final, 800k | 774.3 | 679.0 | 242.0 | 469.5 | 574.2 | 574.2 ± 16.4 |
| 3,3,3,3 zero-order | 10 | select, 680k | 758.5 | 700.6 | 241.8 | 460.9 | 580.7 |  |
| 3,3,3,3 zero-order | 10 | zero-shot, step 0 | 483.4 | 343.9 | 167.9 | 306.6 | 325.3 |  |

<!-- END generated: app_b_walker -->

### Stage 3 per task: Quadruped

<!-- BEGIN generated: app_b_quadruped -->

| Arm | Seeds | Checkpoint | stand | jump | roll | roll_fast | All-task IQM | Per-seed final IQM, mean ± std |
|---|---|---|---|---|---|---|---|---|
| 2,2,2 | 10 | final, 800k | 917.0 | 666.0 | 852.0 | 519.3 | 759.0 | 759.0 ± 34.8 |
| 2,2,2 | 10 | select, 560k | 911.7 | 692.4 | 868.3 | 537.5 | 780.4 |  |
| 2,2,2 | 10 | zero-shot, step 0 | 868.1 | 666.0 | 825.3 | 446.3 | 745.7 |  |
| 3,3,3 | 10 | final, 800k | 923.2 | 675.1 | 874.0 | 535.2 | 774.6 | 774.6 ± 17.5 |
| 3,3,3 | 10 | select, 680k | 926.7 | 678.7 | 883.2 | 533.6 | 781.0 |  |
| 3,3,3 | 10 | zero-shot, step 0 | 868.1 | 666.0 | 825.3 | 446.3 | 745.7 |  |

<!-- END generated: app_b_quadruped -->

### Stage 3 per task: Point Mass Maze

<!-- BEGIN generated: app_b_point_mass_maze -->

| Arm | Seeds | Checkpoint | reach_top_left | reach_top_right | reach_bottom_left | reach_bottom_right | All-task IQM | Per-seed final IQM, mean ± std |
|---|---|---|---|---|---|---|---|---|
| 2,2 | 10 | final, 800k | 807.6 | 438.5 | 17.4 | 35.1 | 236.8 | 239.8 ± 27.7 |
| 2,2 | 10 | select, 800k | 807.6 | 438.5 | 17.4 | 35.1 | 236.8 |  |
| 2,2 | 10 | zero-shot, step 0 | 858.3 | 0.0 | 0.0 | 0.0 | 0.0 |  |
| 3,3 | 10 | final, 800k | 927.1 | 529.6 | 64.7 | 143.1 | 336.3 | 363.2 ± 73.5 |
| 3,3 | 10 | select, 680k | 923.3 | 529.6 | 27.5 | 182.8 | 356.2 |  |
| 3,3 | 10 | zero-shot, step 0 | 858.3 | 0.0 | 0.0 | 0.0 | 0.0 |  |

<!-- END generated: app_b_point_mass_maze -->

### Seed-paired differences

Each seed's final IQM over tasks, then paired by seed, with a 95% bootstrap interval over seeds (10,000 resamples). This differs from the gap between headline IQMs, which average each task over seeds first. Intervals from 3 seeds are very rough.

<!-- BEGIN generated: app_b_paired -->

| Comparison (a minus b) | Seeds | Mean difference [95% CI] | Seeds where a wins |
|---|---|---|---|
| frozen MF - unconstrained, 3 seeds | 3 | -3.4 [-16.9, +15.8] | 1 |
| bounded centers - unconstrained, 3 seeds | 3 | +21.1 [+10.7, +41.7] | 3 |
| cumulative centers - unconstrained, 3 seeds | 3 | +12.3 [+2.8, +24.2] | 3 |
| bounded centers + bounded sigma - unconstrained, 3 seeds | 3 | +6.9 [-12.5, +20.4] | 2 |
| cumulative + bounded sigma - unconstrained, 3 seeds | 3 | -19.4 [-51.6, +23.7] | 1 |
| cumulative, no MF init scale - unconstrained, 3 seeds | 3 | -35.2 [-128.0, +25.1] | 1 |
| bounded centers - unconstrained, 10 seeds | 10 | +8.7 [-6.3, +22.8] | 7 |
| Walker 2,2,2,2 - 3,2,3,2 | 10 | -10.2 [-34.2, +9.4] | 5 |
| Walker 3,3,3,3 - 3,2,3,2 | 10 | -6.8 [-35.9, +19.8] | 4 |
| Walker 3,3,3,3 zero-order - first-order | 10 | -14.2 [-43.0, +21.5] | 3 |
| Walker 3,3,3,3 zero-order - 2,2,2,2 | 10 | -10.8 [-29.1, +8.5] | 3 |
| Quadruped 3,3,3 - 2,2,2 | 10 | +15.6 [-4.2, +38.4] | 6 |
| Maze 3,3 - 2,2 | 10 | +123.4 [+70.9, +174.9] | 9 |

<!-- END generated: app_b_paired -->

### Membership health, final models

<!-- BEGIN generated: app_b_health_final -->

<details markdown="1">
<summary>Membership health, pooled over seeds and tasks</summary>

| Arm | Seeds | Models | Order violations / pairs | Collapsed $\sigma$ (%) | Blown-up $\sigma$ (%) | Dead, max firing (%) | Dead, mean firing (%) | Effective rules (%) | Coverage p05 | Latent angle to run (deg) |
|---|---|---|---|---|---|---|---|---|---|---|
| unconstrained | 3 | 12 | 14 / 72 | 9.2 | 8.3 | 3.2 | 18.5 | 49.6 | 0.148 | 0.0 |
| frozen MF | 3 | 12 | 0 / 72 | 2.5 | 0.0 | 0.0 | 0.0 | 83.7 | 0.271 | 0.0 |
| bounded centers | 3 | 12 | 0 / 72 | 5.8 | 0.0 | 0.0 | 0.5 | 81.8 | 0.247 | 0.0 |
| cumulative centers | 3 | 12 | 0 / 72 | 3.3 | 1.7 | 0.0 | 0.0 | 84.8 | 0.313 | 0.0 |
| bounded centers + bounded sigma | 3 | 12 | 0 / 72 | 0.8 | 0.0 | 0.0 | 1.9 | 75.4 | 0.206 | 0.0 |
| cumulative + bounded sigma | 3 | 12 | 0 / 72 | 2.5 | 0.8 | 0.0 | 1.4 | 77.5 | 0.306 | 0.0 |
| cumulative, no MF init scale | 3 | 12 | 0 / 72 | 4.2 | 3.3 | 0.0 | 11.6 | 64.9 | 0.108 | 0.0 |
| unconstrained, 3,2,3,2 | 10 | 40 | 40 / 240 | 9.8 | 12.3 | 5.3 | 23.4 | 50.5 | 0.205 | 0.0 |
| Walker 2,2,2,2 | 10 | 40 | 0 / 160 | 6.6 | 5.6 | 0.0 | 0.0 | 89.4 | 0.154 | 0.0 |
| bounded centers, 3,2,3,2 | 10 | 40 | 0 / 240 | 5.5 | 2.0 | 0.0 | 1.5 | 79.7 | 0.216 | 0.0 |
| Walker 3,3,3,3 | 10 | 40 | 0 / 320 | 5.8 | 0.0 | 0.0 | 9.1 | 67.8 | 0.191 | 0.0 |
| Walker 3,3,3,3 zero-order | 10 | 40 | 0 / 320 | 17.9 | 1.0 | 10.6 | 53.5 | 29.3 | 0.010 | 0.0 |
| Quadruped 2,2,2 | 10 | 40 | 0 / 120 | 0.0 | 4.6 | 0.0 | 0.0 | 97.5 | 0.700 | 5.8 |
| Quadruped 3,3,3 | 10 | 40 | 0 / 240 | 1.4 | 0.0 | 0.0 | 1.5 | 75.9 | 0.617 | 6.1 |
| Point Mass Maze 2,2 | 10 | 40 | 0 / 80 | 0.0 | 0.6 | 0.0 | 0.0 | 98.3 | 0.746 | 5.2 |
| Point Mass Maze 3,3 | 10 | 40 | 0 / 160 | 0.0 | 0.0 | 0.0 | 0.0 | 91.4 | 0.717 | 5.6 |

</details>

<!-- END generated: app_b_health_final -->

### Membership health, best models

<!-- BEGIN generated: app_b_health_best -->

<details markdown="1">
<summary>Membership health, pooled over seeds and tasks</summary>

| Arm | Seeds | Models | Order violations / pairs | Collapsed $\sigma$ (%) | Blown-up $\sigma$ (%) | Dead, max firing (%) | Dead, mean firing (%) | Effective rules (%) | Coverage p05 | Latent angle to run (deg) |
|---|---|---|---|---|---|---|---|---|---|---|
| unconstrained | 3 | 12 | 8 / 72 | 8.3 | 8.3 | 0.9 | 14.4 | 55.5 | 0.235 | 0.0 |
| frozen MF | 3 | 12 | 0 / 72 | 2.5 | 0.0 | 0.0 | 0.0 | 83.7 | 0.271 | 0.0 |
| bounded centers | 3 | 12 | 0 / 72 | 5.8 | 0.0 | 0.0 | 0.2 | 83.9 | 0.243 | 0.0 |
| cumulative centers | 3 | 12 | 0 / 72 | 5.0 | 1.7 | 0.0 | 0.0 | 86.1 | 0.327 | 0.0 |
| bounded centers + bounded sigma | 3 | 12 | 0 / 72 | 0.8 | 0.0 | 0.0 | 0.7 | 77.6 | 0.194 | 0.0 |
| cumulative + bounded sigma | 3 | 12 | 0 / 72 | 2.5 | 0.8 | 0.0 | 0.9 | 78.2 | 0.301 | 0.0 |
| cumulative, no MF init scale | 3 | 12 | 0 / 72 | 2.5 | 5.0 | 0.0 | 7.6 | 66.6 | 0.132 | 0.0 |
| unconstrained, 3,2,3,2 | 10 | 40 | 29 / 240 | 9.0 | 8.8 | 4.0 | 18.4 | 54.9 | 0.222 | 0.0 |
| Walker 2,2,2,2 | 10 | 40 | 0 / 160 | 6.2 | 5.9 | 0.0 | 0.0 | 89.9 | 0.160 | 0.0 |
| bounded centers, 3,2,3,2 | 10 | 40 | 0 / 240 | 5.5 | 1.3 | 0.0 | 1.1 | 81.9 | 0.231 | 0.0 |
| Walker 3,3,3,3 | 10 | 40 | 0 / 320 | 5.4 | 0.0 | 0.0 | 8.9 | 67.9 | 0.190 | 0.0 |
| Walker 3,3,3,3 zero-order | 10 | 40 | 0 / 320 | 18.5 | 1.3 | 10.3 | 53.1 | 29.7 | 0.008 | 0.0 |
| Quadruped 2,2,2 | 10 | 40 | 0 / 120 | 0.0 | 5.4 | 0.0 | 0.0 | 97.4 | 0.707 | 5.7 |
| Quadruped 3,3,3 | 10 | 40 | 0 / 240 | 1.4 | 0.0 | 0.0 | 0.9 | 76.3 | 0.619 | 6.0 |
| Point Mass Maze 2,2 | 10 | 40 | 0 / 80 | 0.0 | 0.6 | 0.0 | 0.0 | 98.2 | 0.738 | 5.2 |
| Point Mass Maze 3,3 | 10 | 40 | 0 / 160 | 0.0 | 0.0 | 0.0 | 0.0 | 91.3 | 0.717 | 5.5 |

</details>

<!-- END generated: app_b_health_best -->

### Center spread across seeds, Walker walk

Centers are sorted within each seed, then compared across the 10 seeds, in physical units.

<!-- BEGIN generated: app_b_centers -->

| Sensor | Term (low to high) | Unconstrained median | Unconstrained std | Constrained median | Constrained std |
|---|---|---|---|---|---|
| `torso_height` | 1 | 0.222 | 0.241 | 0.506 | 0.101 |
| `torso_height` | 2 | 0.752 | 0.221 | 0.866 | 0.124 |
| `torso_height` | 3 | 1.53 | 0.462 | 1.45 | 0.0704 |
| `torso_upright` | 1 | -1.02 | 0.679 | -1.09 | 0.0742 |
| `torso_upright` | 2 | 1.7 | 0.684 | 1.07 | 0.0615 |
| `horizontal_velocity` | 1 | -2.57 | 1.23 | 0.0379 | 0.78 |
| `horizontal_velocity` | 2 | -0.8 | 1.68 | 1 | 0.668 |
| `horizontal_velocity` | 3 | 2.73 | 1.96 | 2.06 | 0.53 |
| `angmomentum` | 1 | -11.4 | 43.8 | -19.2 | 24.5 |
| `angmomentum` | 2 | 44.6 | 28.3 | 69.3 | 23.7 |

<!-- END generated: app_b_centers -->

## Appendix C: physical IF-THEN rule tables

Rules are ordered by $\Delta\theta_k$. The number in the first column is the stored rule index.

### C.1 Walker walk, unconstrained against constrained

<!-- BEGIN generated: app_c1 -->

**Unconstrained 3,2,3,2**, task walk, median seed 1080, top 8 of 36 rules. Maximum reconstruction error 4.4e-15.

<details markdown="1">
<summary>Show terms and rules</summary>

- $h$, torso height (m): Mid $c=0.742$ $\sigma=0.157$, Low $c=0.0704$ $\sigma=0.466$, High $c=2.25$ $\sigma=0.431$ † stored order inverted
- $u$, torso upright (cos): Inverted/Tilted $c=0.136$ $\sigma=0.856$, Upright $c=1.72$ $\sigma=1$
- $v$, horizontal velocity (m/s): Slow $c=-1.13$ $\sigma=2.46$, Backward $c=-1.95$ $\sigma=1.22$, Fast $c=-1.05$ $\sigma=3.19$ † stored order inverted
- $L$, angular momentum: Low $c=-71.6$ $\sigma=83.8$, High $c=51.4$ $\sigma=66.6$

| Rule | IF | THEN $f_k$ | Active range $[q_{10}, q_{90}]$ | Share (%) | $\Delta\theta_k$ (deg) |
|---|---|---|---|---|---|
| 17 | $h$ Low †, $u$ Inverted/Tilted, $v$ Fast †, $L$ High | $-2.86 + 11.4\,(h - 0.552) - 0.41\,(u + 0.271) - 0.694\,(v - 0.592) - 0.0562\,(L - 9.51)$ | $h$ [0.209, 1.09], $u$ [-0.963, 0.741], $v$ [-1.31, 2.54], $L$ [-17.9, 37] | 7.9 | 18.8 |
| 16 | $h$ Low †, $u$ Inverted/Tilted, $v$ Fast †, $L$ Low | $-3.58 - 1.52\,(h - 0.546) + 3.28\,(u + 0.265) + 0.472\,(v - 0.398) - 0.0517\,(L - 4.55)$ | $h$ [0.207, 1.08], $u$ [-0.96, 0.739], $v$ [-1.47, 2.28], $L$ [-21.5, 31.8] | 7.2 | 13.7 |
| 25 | $h$ High †, $u$ Inverted/Tilted, $v$ Slow †, $L$ High | $4.47 + 0.184\,(h - 1.26) + 2.72\,(u - 0.396) + 0.67\,(v - 0.399) + 0.178\,(L - 12.1)$ | $h$ [0.919, 1.58], $u$ [-0.62, 0.986], $v$ [-1.27, 2.1], $L$ [-13, 37.3] | 1.7 | 5.5 |
| 0 | $h$ Mid †, $u$ Inverted/Tilted, $v$ Slow †, $L$ Low | $0.5 + 2.63\,(h - 0.716) + 3.74\,(u + 0.0699) + 1.5\,(v - 0.312) - 0.00864\,(L - 4.11)$ | $h$ [0.386, 1.04], $u$ [-0.949, 0.898], $v$ [-1.56, 2.21], $L$ [-23.3, 32.4] | 4.0 | 4.9 |
| 15 | $h$ Low †, $u$ Inverted/Tilted, $v$ Backward †, $L$ High | $2.6 + 4.49\,(h - 0.544) + 0.366\,(u + 0.257) - 0.321\,(v + 0.465) - 0.0543\,(L - 1.24)$ | $h$ [0.204, 1.09], $u$ [-0.958, 0.752], $v$ [-1.94, 0.979], $L$ [-22.3, 25.4] | 3.4 | 4.8 |
| 13 | $h$ Low †, $u$ Inverted/Tilted, $v$ Slow †, $L$ High | $0.744 + 1.8\,(h - 0.551) + 2.13\,(u + 0.267) - 1.05\,(v - 0.435) + 0.0611\,(L - 8.08)$ | $h$ [0.207, 1.09], $u$ [-0.962, 0.743], $v$ [-1.38, 2.27], $L$ [-18.3, 34.9] | 7.3 | 4.8 |
| 24 | $h$ High †, $u$ Inverted/Tilted, $v$ Slow †, $L$ Low | $5.94 + 5.45\,(h - 1.26) + 1.2\,(u - 0.41) + 0.607\,(v - 0.271) - 0.0783\,(L - 7.74)$ | $h$ [0.908, 1.57], $u$ [-0.602, 0.986], $v$ [-1.39, 1.91], $L$ [-17, 32.3] | 1.5 | 4.4 |
| 5 | $h$ Mid †, $u$ Inverted/Tilted, $v$ Fast †, $L$ High | $0.945 - 2.73\,(h - 0.719) - 3.41\,(u + 0.0879) + 0.549\,(v - 0.662) - 0.0622\,(L - 10.8)$ | $h$ [0.389, 1.04], $u$ [-0.953, 0.893], $v$ [-1.32, 2.72], $L$ [-18.7, 39.6] | 4.9 | 4.2 |

</details>

**Constrained bounded 3,2,3,2**, task walk, median seed 1090, top 8 of 36 rules. Maximum reconstruction error 3.1e-15.

<details markdown="1">
<summary>Show terms and rules</summary>

- $h$, torso height (m): Low $c=0.564$ $\sigma=0.16$, Mid $c=0.849$ $\sigma=0.257$, High $c=1.43$ $\sigma=0.345$
- $u$, torso upright (cos): Inverted/Tilted $c=-1.02$ $\sigma=1.33$, Upright $c=1.04$ $\sigma=1.28$
- $v$, horizontal velocity (m/s): Backward $c=-0.552$ $\sigma=0.427$, Slow $c=0.496$ $\sigma=0.502$, Fast $c=1.56$ $\sigma=0.469$
- $L$, angular momentum: Low $c=6.78$ $\sigma=63.1$, High $c=98.6$ $\sigma=63.7$

| Rule | IF | THEN $f_k$ | Active range $[q_{10}, q_{90}]$ | Share (%) | $\Delta\theta_k$ (deg) |
|---|---|---|---|---|---|
| 0 | $h$ Low, $u$ Inverted/Tilted, $v$ Backward, $L$ Low | $-3.1 - 2.22\,(h - 0.469) + 2.02\,(u + 0.358) + 0.841\,(v + 1.03) + 0.013\,(L + 5.54)$ | $h$ [0.238, 0.768], $u$ [-0.973, 0.552], $v$ [-2.28, 0.0644], $L$ [-28.2, 17.3] | 4.9 | 23.2 |
| 1 | $h$ Low, $u$ Inverted/Tilted, $v$ Backward, $L$ High | $4.95 - 0.059\,(h - 0.47) - 2.73\,(u + 0.358) - 1.67\,(v + 0.973) - 0.0695\,(L + 2.14)$ | $h$ [0.239, 0.768], $u$ [-0.975, 0.559], $v$ [-2.19, 0.105], $L$ [-24.8, 20.8] | 2.6 | 19.0 |
| 10 | $h$ Low, $u$ Upright, $v$ Fast, $L$ Low | $-4.11 - 1.63\,(h - 0.516) + 2.8\,(u + 0.19) - 0.985\,(v - 1.83) - 0.0865\,(L - 14.8)$ | $h$ [0.245, 0.833], $u$ [-0.952, 0.787], $v$ [0.673, 3.14], $L$ [-11.7, 42.6] | 2.5 | 18.3 |
| 28 | $h$ High, $u$ Inverted/Tilted, $v$ Fast, $L$ Low | $5.14 + 8.53\,(h - 0.987) + 0.616\,(u - 0.171) + 1.22\,(v - 1.78) + 0.0248\,(L - 17.4)$ | $h$ [0.42, 1.43], $u$ [-0.865, 0.972], $v$ [0.652, 3.06], $L$ [-10.3, 45.2] | 2.1 | 17.5 |
| 24 | $h$ High, $u$ Inverted/Tilted, $v$ Backward, $L$ Low | $4.13 + 2.34\,(h - 1.01) + 0.257\,(u - 0.205) - 0.519\,(v + 0.946) - 0.0157\,(L + 1.74)$ | $h$ [0.397, 1.48], $u$ [-0.848, 0.974], $v$ [-2.13, 0.0941], $L$ [-24.4, 20.8] | 3.1 | 16.4 |
| 18 | $h$ Mid, $u$ Upright, $v$ Backward, $L$ Low | $1.16 - 0.925\,(h - 0.746) - 3.51\,(u - 0.162) - 0.0325\,(v + 0.999) - 0.0904\,(L + 4.6)$ | $h$ [0.291, 1.21], $u$ [-0.834, 0.966], $v$ [-2.22, 0.0712], $L$ [-27.1, 18.8] | 5.2 | 15.1 |
| 6 | $h$ Low, $u$ Upright, $v$ Backward, $L$ Low | $-1.81 + 0.989\,(h - 0.505) - 0.245\,(u + 0.142) - 0.581\,(v + 1.02) + 0.0712\,(L + 5.49)$ | $h$ [0.237, 0.815], $u$ [-0.933, 0.832], $v$ [-2.27, 0.0634], $L$ [-28.1, 17.5] | 4.1 | 11.1 |
| 12 | $h$ Mid, $u$ Inverted/Tilted, $v$ Backward, $L$ Low | $-1.1 + 3.83\,(h - 0.67) + 0.665\,(u + 0.104) - 0.524\,(v + 1) + 0.0216\,(L + 4.66)$ | $h$ [0.266, 1.14], $u$ [-0.944, 0.901], $v$ [-2.26, 0.0761], $L$ [-27.5, 18.7] | 5.2 | 10.9 |

</details>

<!-- END generated: app_c1 -->

### C.2 Walker, constrained

<!-- BEGIN generated: app_c2 -->

**Constrained bounded 3,2,3,2**, task stand, median seed 1070, top 5 of 36 rules. Maximum reconstruction error 1.9e-15.

<details markdown="1">
<summary>Show terms and rules</summary>

- $h$, torso height (m): Low $c=0.683$ $\sigma=0.205$, Mid $c=1.06$ $\sigma=0.245$, High $c=1.52$ $\sigma=0.202$
- $u$, torso upright (cos): Inverted/Tilted $c=-1.21$ $\sigma=1.57$, Upright $c=1.11$ $\sigma=1.62$
- $v$, horizontal velocity (m/s): Backward $c=-2.02$ $\sigma=0.89$, Slow $c=-0.451$ $\sigma=1.77$, Fast $c=3.09$ $\sigma=2.24$
- $L$, angular momentum: Low $c=-15.2$ $\sigma=59$, High $c=65.6$ $\sigma=48.7$

| Rule | IF | THEN $f_k$ | Active range $[q_{10}, q_{90}]$ | Share (%) | $\Delta\theta_k$ (deg) |
|---|---|---|---|---|---|
| 11 | $h$ Low, $u$ Upright, $v$ Fast, $L$ High | $-3.88 + 2.67\,(h - 0.56) - 0.205\,(u + 0.14) - 1.05\,(v - 1.1) - 0.0546\,(L - 14.3)$ | $h$ [0.237, 0.948], $u$ [-0.942, 0.851], $v$ [-0.725, 3], $L$ [-13.9, 43.1] | 4.2 | 22.3 |
| 9 | $h$ Low, $u$ Upright, $v$ Slow, $L$ High | $-2.07 + 5.52\,(h - 0.553) - 0.209\,(u + 0.118) + 0.176\,(v - 0.248) + 0.132\,(L - 7.37)$ | $h$ [0.226, 0.943], $u$ [-0.933, 0.865], $v$ [-1.38, 1.91], $L$ [-18.3, 33.5] | 4.8 | 14.8 |
| 20 | $h$ Mid, $u$ Upright, $v$ Slow, $L$ Low | $2.92 + 12.5\,(h - 0.874) - 0.481\,(u - 0.247) + 0.442\,(v - 0.0969) + 0.00176\,(L - 2.51)$ | $h$ [0.38, 1.31], $u$ [-0.799, 0.977], $v$ [-1.52, 1.72], $L$ [-22.6, 29.2] | 4.9 | 14.3 |
| 17 | $h$ Mid, $u$ Inverted/Tilted, $v$ Fast, $L$ High | $3.05 + 2.79\,(h - 0.827) - 3.23\,(u - 0.0167) + 0.517\,(v - 1.14) + 0.0946\,(L - 16.4)$ | $h$ [0.356, 1.28], $u$ [-0.926, 0.943], $v$ [-0.657, 3.04], $L$ [-12.5, 45.1] | 2.7 | 12.4 |
| 2 | $h$ Low, $u$ Inverted/Tilted, $v$ Slow, $L$ Low | $-0.563 - 1.95\,(h - 0.512) + 1.43\,(u + 0.284) + 0.0576\,(v - 0.0703) - 0.107\,(L - 1.38)$ | $h$ [0.223, 0.881], $u$ [-0.965, 0.698], $v$ [-1.57, 1.72], $L$ [-23.5, 27.4] | 7.5 | 11.9 |

</details>

**Constrained bounded 3,2,3,2**, task walk, median seed 1090, top 5 of 36 rules. Maximum reconstruction error 3.1e-15.

<details markdown="1">
<summary>Show terms and rules</summary>

- $h$, torso height (m): Low $c=0.564$ $\sigma=0.16$, Mid $c=0.849$ $\sigma=0.257$, High $c=1.43$ $\sigma=0.345$
- $u$, torso upright (cos): Inverted/Tilted $c=-1.02$ $\sigma=1.33$, Upright $c=1.04$ $\sigma=1.28$
- $v$, horizontal velocity (m/s): Backward $c=-0.552$ $\sigma=0.427$, Slow $c=0.496$ $\sigma=0.502$, Fast $c=1.56$ $\sigma=0.469$
- $L$, angular momentum: Low $c=6.78$ $\sigma=63.1$, High $c=98.6$ $\sigma=63.7$

| Rule | IF | THEN $f_k$ | Active range $[q_{10}, q_{90}]$ | Share (%) | $\Delta\theta_k$ (deg) |
|---|---|---|---|---|---|
| 0 | $h$ Low, $u$ Inverted/Tilted, $v$ Backward, $L$ Low | $-3.1 - 2.22\,(h - 0.469) + 2.02\,(u + 0.358) + 0.841\,(v + 1.03) + 0.013\,(L + 5.54)$ | $h$ [0.238, 0.768], $u$ [-0.973, 0.552], $v$ [-2.28, 0.0644], $L$ [-28.2, 17.3] | 4.9 | 23.2 |
| 1 | $h$ Low, $u$ Inverted/Tilted, $v$ Backward, $L$ High | $4.95 - 0.059\,(h - 0.47) - 2.73\,(u + 0.358) - 1.67\,(v + 0.973) - 0.0695\,(L + 2.14)$ | $h$ [0.239, 0.768], $u$ [-0.975, 0.559], $v$ [-2.19, 0.105], $L$ [-24.8, 20.8] | 2.6 | 19.0 |
| 10 | $h$ Low, $u$ Upright, $v$ Fast, $L$ Low | $-4.11 - 1.63\,(h - 0.516) + 2.8\,(u + 0.19) - 0.985\,(v - 1.83) - 0.0865\,(L - 14.8)$ | $h$ [0.245, 0.833], $u$ [-0.952, 0.787], $v$ [0.673, 3.14], $L$ [-11.7, 42.6] | 2.5 | 18.3 |
| 28 | $h$ High, $u$ Inverted/Tilted, $v$ Fast, $L$ Low | $5.14 + 8.53\,(h - 0.987) + 0.616\,(u - 0.171) + 1.22\,(v - 1.78) + 0.0248\,(L - 17.4)$ | $h$ [0.42, 1.43], $u$ [-0.865, 0.972], $v$ [0.652, 3.06], $L$ [-10.3, 45.2] | 2.1 | 17.5 |
| 24 | $h$ High, $u$ Inverted/Tilted, $v$ Backward, $L$ Low | $4.13 + 2.34\,(h - 1.01) + 0.257\,(u - 0.205) - 0.519\,(v + 0.946) - 0.0157\,(L + 1.74)$ | $h$ [0.397, 1.48], $u$ [-0.848, 0.974], $v$ [-2.13, 0.0941], $L$ [-24.4, 20.8] | 3.1 | 16.4 |

</details>

**Constrained bounded 3,2,3,2**, task run, median seed 1080, top 5 of 36 rules. Maximum reconstruction error 4.4e-15.

<details markdown="1">
<summary>Show terms and rules</summary>

- $h$, torso height (m): Low $c=0.217$ $\sigma=0.407$, Mid $c=0.891$ $\sigma=0.407$, High $c=1.47$ $\sigma=0.389$
- $u$, torso upright (cos): Inverted/Tilted $c=-1.27$ $\sigma=1.86$, Upright $c=1.18$ $\sigma=1.79$
- $v$, horizontal velocity (m/s): Backward $c=-2.95$ $\sigma=1.8$, Slow $c=0.0577$ $\sigma=2.13$, Fast $c=3.15$ $\sigma=1.93$
- $L$, angular momentum: Low $c=-38.5$ $\sigma=49.6$, High $c=40.5$ $\sigma=52.2$

| Rule | IF | THEN $f_k$ | Active range $[q_{10}, q_{90}]$ | Share (%) | $\Delta\theta_k$ (deg) |
|---|---|---|---|---|---|
| 17 | $h$ Mid, $u$ Inverted/Tilted, $v$ Fast, $L$ High | $3.5 - 3.7\,(h - 0.731) - 2.02\,(u + 0.0816) + 0.966\,(v - 1.16) + 0.107\,(L - 15.6)$ | $h$ [0.312, 1.24], $u$ [-0.95, 0.917], $v$ [-0.655, 3.07], $L$ [-13.4, 44.8] | 3.3 | 17.1 |
| 14 | $h$ Mid, $u$ Inverted/Tilted, $v$ Slow, $L$ Low | $2.97 - 1.9\,(h - 0.72) - 1.62\,(u + 0.0546) - 0.0671\,(v - 0.118) - 0.00715\,(L - 2.08)$ | $h$ [0.3, 1.24], $u$ [-0.938, 0.924], $v$ [-1.57, 1.84], $L$ [-23.2, 28.3] | 4.5 | 15.8 |
| 23 | $h$ Mid, $u$ Upright, $v$ Fast, $L$ High | $1.08 - 8.7\,(h - 0.781) - 1.67\,(u - 0.0888) + 0.367\,(v - 1.14) + 0.123\,(L - 15.2)$ | $h$ [0.328, 1.28], $u$ [-0.896, 0.959], $v$ [-0.668, 3.04], $L$ [-13.8, 44.7] | 3.4 | 13.4 |
| 21 | $h$ Mid, $u$ Upright, $v$ Slow, $L$ High | $0.781 + 8.41\,(h - 0.78) - 0.196\,(u - 0.106) + 0.468\,(v - 0.318) - 0.00553\,(L - 8.48)$ | $h$ [0.322, 1.29], $u$ [-0.885, 0.961], $v$ [-1.39, 2.09], $L$ [-18.2, 35.5] | 5.0 | 13.3 |
| 5 | $h$ Low, $u$ Inverted/Tilted, $v$ Fast, $L$ High | $3.06 - 6.24\,(h - 0.52) + 2.47\,(u + 0.303) - 0.902\,(v - 1.14) + 0.0234\,(L - 14.4)$ | $h$ [0.215, 0.93], $u$ [-0.97, 0.701], $v$ [-0.686, 3.03], $L$ [-13.9, 43.6] | 2.9 | 12.6 |

</details>

**Constrained bounded 3,2,3,2**, task flip, median seed 1030, top 5 of 36 rules. Maximum reconstruction error 2.8e-14.

<details markdown="1">
<summary>Show terms and rules</summary>

- $h$, torso height (m): Low $c=0.509$ $\sigma=0.25$, Mid $c=1.05$ $\sigma=0.345$, High $c=1.58$ $\sigma=0.215$
- $u$, torso upright (cos): Inverted/Tilted $c=-1.15$ $\sigma=1.33$, Upright $c=1.06$ $\sigma=1.38$
- $v$, horizontal velocity (m/s): Backward $c=-3.63$ $\sigma=0.951$, Slow $c=-1.89$ $\sigma=1.93$, Fast $c=3.01$ $\sigma=3.23$
- $L$, angular momentum: Low $c=-7.11$ $\sigma=3.54$, High $c=1.52$ $\sigma=3.4$

| Rule | IF | THEN $f_k$ | Active range $[q_{10}, q_{90}]$ | Share (%) | $\Delta\theta_k$ (deg) |
|---|---|---|---|---|---|
| 11 | $h$ Low, $u$ Upright, $v$ Fast, $L$ High | $-3.14 + 1.76\,(h - 0.551) - 1.24\,(u + 0.134) + 0.12\,(v - 1.06) - 0.133\,(L - 19.2)$ | $h$ [0.224, 0.938], $u$ [-0.94, 0.851], $v$ [-0.68, 2.92], $L$ [0.204, 41.6] | 7.8 | 22.1 |
| 21 | $h$ Mid, $u$ Upright, $v$ Slow, $L$ High | $4.49 + 6.68\,(h - 0.883) + 0.833\,(u - 0.226) - 0.375\,(v - 0.232) + 0.151\,(L - 15.7)$ | $h$ [0.368, 1.35], $u$ [-0.82, 0.976], $v$ [-1.28, 1.8], $L$ [-0.477, 35.1] | 5.8 | 19.4 |
| 5 | $h$ Low, $u$ Inverted/Tilted, $v$ Fast, $L$ High | $-2.47 + 2.55\,(h - 0.508) + 0.71\,(u + 0.356) + 0.913\,(v - 1.1) + 0.0344\,(L - 19.7)$ | $h$ [0.226, 0.869], $u$ [-0.977, 0.591], $v$ [-0.664, 2.96], $L$ [0.283, 42.7] | 8.6 | 16.1 |
| 4 | $h$ Low, $u$ Inverted/Tilted, $v$ Fast, $L$ Low | $-2.48 + 6.42\,(h - 0.494) + 3.74\,(u + 0.292) + 1.62\,(v + 0.0562) + 0.0327\,(L + 14.4)$ | $h$ [0.223, 0.85], $u$ [-0.959, 0.642], $v$ [-1.59, 1.51], $L$ [-29.4, -2.08] | 4.1 | 12.6 |
| 17 | $h$ Mid, $u$ Inverted/Tilted, $v$ Fast, $L$ High | $1.34 + 1.45\,(h - 0.798) + 1.25\,(u + 0.0669) + 0.898\,(v - 1.08) + 0.019\,(L - 20.7)$ | $h$ [0.337, 1.29], $u$ [-0.944, 0.917], $v$ [-0.663, 2.94], $L$ [0.541, 43.5] | 7.6 | 10.9 |

</details>

**Constrained bounded 2,2,2,2**, task walk, median seed 1060, all 16 rules. Maximum reconstruction error 1.1e-14.

<details markdown="1">
<summary>Show terms and rules</summary>

- $h$, torso height (m): Low $c=0.0431$ $\sigma=1.2$, High $c=1.66$ $\sigma=0.99$
- $u$, torso upright (cos): Inverted/Tilted $c=-1.06$ $\sigma=1.19$, Upright $c=1.05$ $\sigma=1.27$
- $v$, horizontal velocity (m/s): Low $c=-0.396$ $\sigma=0.27$, High $c=0.281$ $\sigma=0.271$
- $L$, angular momentum: Low $c=-10.4$ $\sigma=26.4$, High $c=37.1$ $\sigma=31.7$

| Rule | IF | THEN $f_k$ | Active range $[q_{10}, q_{90}]$ | Share (%) | $\Delta\theta_k$ (deg) |
|---|---|---|---|---|---|
| 14 | $h$ High, $u$ Upright, $v$ High, $L$ Low | $4.79 + 18.2\,(h - 0.832) - 4.86\,(u - 0.205) - 0.229\,(v - 1.05) - 0.0276\,(L - 6.23)$ | $h$ [0.322, 1.36], $u$ [-0.816, 0.974], $v$ [-0.00462, 2.36], $L$ [-18.1, 31.4] | 6.6 | 18.4 |
| 8 | $h$ High, $u$ Inverted/Tilted, $v$ Low, $L$ Low | $-2.73 + 5.64\,(h - 0.714) + 3.49\,(u + 0.0968) + 0.923\,(v + 1.06) + 0.0412\,(L + 6.16)$ | $h$ [0.287, 1.29], $u$ [-0.948, 0.908], $v$ [-2.24, -0.0775], $L$ [-28.2, 16.3] | 5.5 | 16.9 |
| 3 | $h$ Low, $u$ Inverted/Tilted, $v$ High, $L$ High | $-1.95 + 7.92\,(h - 0.648) + 0.942\,(u + 0.226) + 0.683\,(v - 1.37) - 0.00737\,(L - 18.8)$ | $h$ [0.259, 1.18], $u$ [-0.967, 0.817], $v$ [0.0931, 2.93], $L$ [-8.27, 45.5] | 8.0 | 12.3 |
| 15 | $h$ High, $u$ Upright, $v$ High, $L$ High | $1.82 + 1.64\,(h - 0.848) + 2.85\,(u - 0.187) + 1.18\,(v - 1.34) + 0.0126\,(L - 18.8)$ | $h$ [0.335, 1.37], $u$ [-0.848, 0.974], $v$ [0.0771, 2.87], $L$ [-8.83, 46.3] | 7.1 | 10.9 |
| 7 | $h$ Low, $u$ Upright, $v$ High, $L$ High | $-0.734 + 2.28\,(h - 0.745) + 0.75\,(u - 0.0811) - 0.753\,(v - 1.34) - 0.0772\,(L - 18.2)$ | $h$ [0.278, 1.29], $u$ [-0.885, 0.958], $v$ [0.0816, 2.87], $L$ [-8.91, 45.3] | 7.9 | 10.4 |
| 4 | $h$ Low, $u$ Upright, $v$ Low, $L$ Low | $1.21 - 3.02\,(h - 0.718) - 2.05\,(u - 0.111) + 0.0461\,(v + 1.06) - 0.0773\,(L + 6.47)$ | $h$ [0.269, 1.27], $u$ [-0.86, 0.96], $v$ [-2.22, -0.084], $L$ [-28.1, 15.7] | 6.8 | 9.2 |
| 9 | $h$ High, $u$ Inverted/Tilted, $v$ Low, $L$ High | $-1.13 + 6.39\,(h - 0.74) + 3.72\,(u + 0.0923) + 0.41\,(v + 0.952) + 0.0575\,(L - 1.33)$ | $h$ [0.292, 1.33], $u$ [-0.947, 0.911], $v$ [-2.09, -0.016], $L$ [-21.5, 23.2] | 4.0 | 8.6 |
| 1 | $h$ Low, $u$ Inverted/Tilted, $v$ Low, $L$ High | $1.9 + 4.31\,(h - 0.638) - 1.81\,(u + 0.187) - 0.948\,(v + 0.959) - 0.101\,(L - 0.681)$ | $h$ [0.256, 1.2], $u$ [-0.959, 0.85], $v$ [-2.1, -0.0198], $L$ [-21.9, 22.8] | 4.7 | 7.6 |
| 6 | $h$ Low, $u$ Upright, $v$ High, $L$ Low | $-0.56 + 2.61\,(h - 0.728) - 3.4\,(u - 0.0982) + 0.0732\,(v - 1.06) - 0.115\,(L - 5.99)$ | $h$ [0.264, 1.28], $u$ [-0.864, 0.958], $v$ [-0.00342, 2.37], $L$ [-18.3, 31.2] | 7.4 | 7.3 |
| 2 | $h$ Low, $u$ Inverted/Tilted, $v$ High, $L$ Low | $-0.37 + 3.02\,(h - 0.631) + 2.12\,(u + 0.201) - 1.32\,(v - 1.07) + 0.0537\,(L - 6.49)$ | $h$ [0.244, 1.17], $u$ [-0.956, 0.822], $v$ [-0.00342, 2.39], $L$ [-18.1, 31.3] | 7.4 | 5.9 |
| 12 | $h$ High, $u$ Upright, $v$ Low, $L$ Low | $1.36 + 4.56\,(h - 0.821) - 2.55\,(u - 0.218) + 0.891\,(v + 1.05) + 0.034\,(L + 5.91)$ | $h$ [0.322, 1.36], $u$ [-0.816, 0.976], $v$ [-2.21, -0.0799], $L$ [-27.5, 16.3] | 6.0 | 5.7 |
| 5 | $h$ Low, $u$ Upright, $v$ Low, $L$ High | $1.63 - 5.44\,(h - 0.737) + 1.52\,(u - 0.12) - 0.199\,(v + 0.954) + 0.04\,(L - 0.872)$ | $h$ [0.277, 1.3], $u$ [-0.861, 0.961], $v$ [-2.08, -0.0198], $L$ [-21.6, 23] | 4.8 | 5.7 |
| 11 | $h$ High, $u$ Inverted/Tilted, $v$ High, $L$ High | $0.625 + 6.34\,(h - 0.743) - 1.6\,(u + 0.133) + 0.145\,(v - 1.37) - 0.0094\,(L - 19.3)$ | $h$ [0.299, 1.29], $u$ [-0.957, 0.894], $v$ [0.0852, 2.92], $L$ [-8, 46.2] | 6.7 | 4.1 |
| 10 | $h$ High, $u$ Inverted/Tilted, $v$ High, $L$ Low | $-0.322 + 0.751\,(h - 0.726) + 2.34\,(u + 0.108) - 0.146\,(v - 1.07) + 0.0489\,(L - 6.81)$ | $h$ [0.284, 1.29], $u$ [-0.947, 0.902], $v$ [-0.0046, 2.39], $L$ [-17.9, 31.6] | 6.1 | 3.8 |
| 0 | $h$ Low, $u$ Inverted/Tilted, $v$ Low, $L$ Low | $-0.608 - 0.0961\,(h - 0.619) + 1.31\,(u + 0.192) - 0.793\,(v + 1.06) - 0.00109\,(L + 6.69)$ | $h$ [0.252, 1.14], $u$ [-0.959, 0.839], $v$ [-2.26, -0.0829], $L$ [-28.7, 15.6] | 6.7 | 3.7 |
| 13 | $h$ High, $u$ Upright, $v$ Low, $L$ High | $-0.202 + 0.12\,(h - 0.846) - 0.33\,(u - 0.225) - 0.295\,(v + 0.948) + 0.0921\,(L - 1.47)$ | $h$ [0.328, 1.4], $u$ [-0.814, 0.976], $v$ [-2.07, -0.0176], $L$ [-21.2, 23.5] | 4.3 | 2.9 |

</details>

<!-- END generated: app_c2 -->

### C.3 Quadruped, constrained

<!-- BEGIN generated: app_c3 -->

**Quadruped 2,2,2**, task stand, median seed 1020, all 8 rules. Maximum reconstruction error 2.7e-15.

<details markdown="1">
<summary>Show terms and rules</summary>

- $u$, torso upright (cos): Inverted/Tilted $c=-0.684$ $\sigma=0.907$, Upright $c=0.899$ $\sigma=1.13$
- $z$, CoM height (m): Low $c=0.262$ $\sigma=0.366$, High $c=0.921$ $\sigma=0.386$
- $s$, torso speed (m/s): Low $c=-0.00952$ $\sigma=2.1$, High $c=3.27$ $\sigma=1.86$

| Rule | IF | THEN $f_k$ | Active range $[q_{10}, q_{90}]$ | Share (%) | $\Delta\theta_k$ (deg) |
|---|---|---|---|---|---|
| 3 | $u$ Inverted/Tilted, $z$ High, $s$ High | $-1.9 + 4.26\,(u - 0.225) + 1.64\,(z - 0.801) + 0.0895\,(s - 2.13)$ | $u$ [-0.741, 0.967], $z$ [0.459, 1.12], $s$ [0.984, 3.34] | 12.8 | 11.1 |
| 7 | $u$ Upright, $z$ High, $s$ High | $1.5 + 0.793\,(u - 0.534) + 1.33\,(z - 0.818) - 0.523\,(s - 2.15)$ | $u$ [-0.276, 0.986], $z$ [0.525, 1.11], $s$ [1.04, 3.35] | 18.8 | 8.0 |
| 1 | $u$ Inverted/Tilted, $z$ Low, $s$ High | $-0.534 + 2.81\,(u - 0.083) + 3.72\,(z - 0.634) + 3.28\,(s - 2.05)$ | $u$ [-0.896, 0.966], $z$ [0.323, 0.943], $s$ [0.76, 3.35] | 8.8 | 7.6 |
| 6 | $u$ Upright, $z$ High, $s$ Low | $0.959 + 6.03\,(u - 0.526) - 7.58\,(z - 0.82) + 0.99\,(s - 1.81)$ | $u$ [-0.321, 0.986], $z$ [0.511, 1.12], $s$ [0.761, 2.93] | 16.9 | 6.8 |
| 2 | $u$ Inverted/Tilted, $z$ High, $s$ Low | $1.84 - 0.202\,(u - 0.196) + 0.577\,(z - 0.793) - 0.0704\,(s - 1.77)$ | $u$ [-0.807, 0.968], $z$ [0.411, 1.13], $s$ [0.701, 2.92] | 11.7 | 6.8 |
| 4 | $u$ Upright, $z$ Low, $s$ Low | $0.557 + 6.84\,(u - 0.428) - 2.87\,(z - 0.669) + 3.47\,(s - 1.77)$ | $u$ [-0.683, 0.987], $z$ [0.358, 0.962], $s$ [0.652, 2.95] | 10.8 | 4.7 |
| 5 | $u$ Upright, $z$ Low, $s$ High | $1.28 + 5.18\,(u - 0.471) - 1.22\,(z - 0.682) + 0.307\,(s - 2.15)$ | $u$ [-0.518, 0.987], $z$ [0.396, 0.958], $s$ [0.945, 3.38] | 11.8 | 3.0 |
| 0 | $u$ Inverted/Tilted, $z$ Low, $s$ Low | $0.164 - 0.641\,(u + 0.00193) + 3.24\,(z - 0.603) + 0.387\,(s - 1.64)$ | $u$ [-0.954, 0.964], $z$ [0.287, 0.941], $s$ [0.499, 2.87] | 8.5 | 1.2 |

</details>

**Quadruped 2,2,2**, task jump, median seed 1080, all 8 rules. Maximum reconstruction error 2.7e-15.

<details markdown="1">
<summary>Show terms and rules</summary>

- $u$, torso upright (cos): Inverted/Tilted $c=-1.06$ $\sigma=1.33$, Upright $c=1.06$ $\sigma=1.54$
- $z$, CoM height (m): Low $c=0.261$ $\sigma=0.517$, High $c=1.13$ $\sigma=0.566$
- $s$, torso speed (m/s): Low $c=-0.0244$ $\sigma=2.7$, High $c=4.02$ $\sigma=2.67$

| Rule | IF | THEN $f_k$ | Active range $[q_{10}, q_{90}]$ | Share (%) | $\Delta\theta_k$ (deg) |
|---|---|---|---|---|---|
| 7 | $u$ Upright, $z$ High, $s$ High | $1.59 - 1.41\,(u - 0.487) - 3.6\,(z - 0.805) + 0.0498\,(s - 2.11)$ | $u$ [-0.399, 0.985], $z$ [0.497, 1.11], $s$ [0.969, 3.31] | 15.1 | 15.9 |
| 5 | $u$ Upright, $z$ Low, $s$ High | $-1.62 + 3.1\,(u - 0.439) - 0.554\,(z - 0.709) - 1.35\,(s - 2.1)$ | $u$ [-0.574, 0.986], $z$ [0.402, 1], $s$ [0.901, 3.35] | 13.1 | 15.1 |
| 1 | $u$ Inverted/Tilted, $z$ Low, $s$ High | $-0.0569 + 1.5\,(u - 0.183) - 4.65\,(z - 0.678) + 3.47\,(s - 2.04)$ | $u$ [-0.861, 0.974], $z$ [0.343, 0.996], $s$ [0.784, 3.31] | 10.1 | 10.9 |
| 6 | $u$ Upright, $z$ High, $s$ Low | $0.881 - 0.134\,(u - 0.476) + 10.9\,(z - 0.805) - 1.89\,(s - 1.86)$ | $u$ [-0.448, 0.985], $z$ [0.481, 1.11], $s$ [0.784, 3] | 15.3 | 9.4 |
| 4 | $u$ Upright, $z$ Low, $s$ Low | $0.983 - 0.401\,(u - 0.412) + 3.4\,(z - 0.702) + 1.58\,(s - 1.83)$ | $u$ [-0.672, 0.986], $z$ [0.377, 1], $s$ [0.706, 3.03] | 13.3 | 6.9 |
| 2 | $u$ Inverted/Tilted, $z$ High, $s$ Low | $1.84 + 2.08\,(u - 0.247) + 7\,(z - 0.784) + 0.949\,(s - 1.83)$ | $u$ [-0.786, 0.974], $z$ [0.407, 1.12], $s$ [0.724, 2.99] | 11.4 | 5.7 |
| 0 | $u$ Inverted/Tilted, $z$ Low, $s$ Low | $0.182 + 0.0594\,(u - 0.137) + 3.39\,(z - 0.662) - 2.41\,(s - 1.76)$ | $u$ [-0.906, 0.974], $z$ [0.314, 0.997], $s$ [0.589, 2.99] | 10.5 | 5.4 |
| 3 | $u$ Inverted/Tilted, $z$ High, $s$ High | $0.638 + 1.88\,(u - 0.269) + 0.337\,(z - 0.789) - 1.36\,(s - 2.08)$ | $u$ [-0.736, 0.974], $z$ [0.44, 1.11], $s$ [0.917, 3.3] | 11.2 | 4.5 |

</details>

**Quadruped 2,2,2**, task roll, median seed 1090, all 8 rules. Maximum reconstruction error 2.7e-15.

<details markdown="1">
<summary>Show terms and rules</summary>

- $u$, torso upright (cos): Inverted/Tilted $c=-1.16$ $\sigma=1.53$, Upright $c=1.13$ $\sigma=1.65$
- $z$, CoM height (m): Low $c=0.149$ $\sigma=0.566$, High $c=1.02$ $\sigma=0.634$
- $s$, torso speed (m/s): Low $c=0.385$ $\sigma=1.74$, High $c=3.59$ $\sigma=2$

| Rule | IF | THEN $f_k$ | Active range $[q_{10}, q_{90}]$ | Share (%) | $\Delta\theta_k$ (deg) |
|---|---|---|---|---|---|
| 5 | $u$ Upright, $z$ Low, $s$ High | $4.37 + 1.26\,(u - 0.435) - 4.1\,(z - 0.714) + 1.94\,(s - 2.17)$ | $u$ [-0.564, 0.985], $z$ [0.41, 1], $s$ [0.969, 3.4] | 12.2 | 4.7 |
| 2 | $u$ Inverted/Tilted, $z$ High, $s$ Low | $2.07 - 1.85\,(u - 0.25) + 5.44\,(z - 0.771) + 0.3\,(s - 1.74)$ | $u$ [-0.806, 0.977], $z$ [0.386, 1.11], $s$ [0.677, 2.86] | 12.2 | 4.6 |
| 0 | $u$ Inverted/Tilted, $z$ Low, $s$ Low | $0.811 + 4.5\,(u - 0.152) + 1.43\,(z - 0.666) - 1\,(s - 1.68)$ | $u$ [-0.907, 0.976], $z$ [0.312, 1.01], $s$ [0.567, 2.84] | 9.6 | 4.0 |
| 6 | $u$ Upright, $z$ High, $s$ Low | $1.84 + 4.11\,(u - 0.455) - 1\,(z - 0.794) - 0.498\,(s - 1.77)$ | $u$ [-0.511, 0.985], $z$ [0.455, 1.11], $s$ [0.733, 2.87] | 15.3 | 3.8 |
| 7 | $u$ Upright, $z$ High, $s$ High | $4.65 + 5.15\,(u - 0.475) + 8.79\,(z - 0.795) - 0.622\,(s - 2.17)$ | $u$ [-0.428, 0.984], $z$ [0.489, 1.1], $s$ [1.02, 3.38] | 16.3 | 3.0 |
| 3 | $u$ Inverted/Tilted, $z$ High, $s$ High | $1.44 + 3.49\,(u - 0.287) - 4.56\,(z - 0.781) + 2.18\,(s - 2.15)$ | $u$ [-0.721, 0.975], $z$ [0.439, 1.1], $s$ [0.979, 3.37] | 12.8 | 2.4 |
| 1 | $u$ Inverted/Tilted, $z$ Low, $s$ High | $0.785 + 0.712\,(u - 0.221) + 5.24\,(z - 0.69) + 1.24\,(s - 2.12)$ | $u$ [-0.823, 0.976], $z$ [0.361, 1], $s$ [0.878, 3.39] | 9.9 | 1.8 |
| 4 | $u$ Upright, $z$ Low, $s$ Low | $1.63 - 0.0437\,(u - 0.393) + 0.942\,(z - 0.703) + 1.58\,(s - 1.74)$ | $u$ [-0.716, 0.986], $z$ [0.366, 1.01], $s$ [0.659, 2.88] | 11.6 | 1.4 |

</details>

**Quadruped 2,2,2**, task roll_fast, median seed 1090, all 8 rules. Maximum reconstruction error 2.2e-15.

<details markdown="1">
<summary>Show terms and rules</summary>

- $u$, torso upright (cos): Inverted/Tilted $c=-0.725$ $\sigma=0.88$, Upright $c=0.942$ $\sigma=1.02$
- $z$, CoM height (m): Low $c=0.24$ $\sigma=0.73$, High $c=1.31$ $\sigma=0.64$
- $s$, torso speed (m/s): Low $c=-0.127$ $\sigma=2.72$, High $c=4.31$ $\sigma=2.81$

| Rule | IF | THEN $f_k$ | Active range $[q_{10}, q_{90}]$ | Share (%) | $\Delta\theta_k$ (deg) |
|---|---|---|---|---|---|
| 7 | $u$ Upright, $z$ High, $s$ High | $2.79 + 1.43\,(u - 0.545) - 2.85\,(z - 0.804) - 0.744\,(s - 2.12)$ | $u$ [-0.255, 0.986], $z$ [0.505, 1.1], $s$ [0.981, 3.33] | 14.0 | 22.8 |
| 0 | $u$ Inverted/Tilted, $z$ Low, $s$ Low | $-0.373 + 2.27\,(u - 0.0389) - 0.361\,(z - 0.665) + 3.48\,(s - 1.74)$ | $u$ [-0.93, 0.961], $z$ [0.306, 1.02], $s$ [0.568, 2.96] | 11.3 | 20.0 |
| 5 | $u$ Upright, $z$ Low, $s$ High | $2.19 + 0.426\,(u - 0.516) + 5.37\,(z - 0.733) - 0.14\,(s - 2.12)$ | $u$ [-0.368, 0.987], $z$ [0.433, 1.02], $s$ [0.94, 3.35] | 14.9 | 17.1 |
| 4 | $u$ Upright, $z$ Low, $s$ Low | $-0.51 + 3.73\,(u - 0.498) + 5.74\,(z - 0.73) - 0.252\,(s - 1.85)$ | $u$ [-0.455, 0.988], $z$ [0.411, 1.03], $s$ [0.741, 3.02] | 15.3 | 15.4 |
| 6 | $u$ Upright, $z$ High, $s$ Low | $0.884 + 1.68\,(u - 0.537) - 2.03\,(z - 0.805) - 1.41\,(s - 1.86)$ | $u$ [-0.293, 0.987], $z$ [0.494, 1.11], $s$ [0.793, 3] | 14.3 | 8.5 |
| 3 | $u$ Inverted/Tilted, $z$ High, $s$ High | $-2.89 - 3.29\,(u - 0.166) - 3.14\,(z - 0.775) - 0.711\,(s - 2.07)$ | $u$ [-0.807, 0.963], $z$ [0.412, 1.11], $s$ [0.896, 3.3] | 9.5 | 7.9 |
| 2 | $u$ Inverted/Tilted, $z$ High, $s$ Low | $0.455 - 2.11\,(u - 0.139) + 1.2\,(z - 0.766) + 0.859\,(s - 1.81)$ | $u$ [-0.852, 0.963], $z$ [0.372, 1.12], $s$ [0.695, 2.98] | 9.9 | 5.6 |
| 1 | $u$ Inverted/Tilted, $z$ Low, $s$ High | $0.273 + 0.429\,(u - 0.0877) + 3.34\,(z - 0.683) + 1.07\,(s - 2.03)$ | $u$ [-0.887, 0.962], $z$ [0.336, 1.02], $s$ [0.76, 3.31] | 10.7 | 4.8 |

</details>

**Quadruped 3,3,3**, task stand, median seed 1000, top 5 of 27 rules. Maximum reconstruction error 7.1e-15.

<details markdown="1">
<summary>Show terms and rules</summary>

- $u$, torso upright (cos): Low $c=-0.978$ $\sigma=0.934$, Mid $c=0.451$ $\sigma=0.593$, High $c=0.992$ $\sigma=0.333$
- $z$, CoM height (m): Low $c=0.35$ $\sigma=0.501$, Mid $c=1.11$ $\sigma=0.309$, High $c=1.37$ $\sigma=0.17$
- $s$, torso speed (m/s): Low $c=0.144$ $\sigma=0.497$, Mid $c=1.1$ $\sigma=1.04$, High $c=3.84$ $\sigma=1.72$

| Rule | IF | THEN $f_k$ | Active range $[q_{10}, q_{90}]$ | Share (%) | $\Delta\theta_k$ (deg) |
|---|---|---|---|---|---|
| 1 | $u$ Low, $z$ Low, $s$ Mid | $-5.25 + 5.07\,(u + 0.191) + 5.89\,(z - 0.586) + 3.85\,(s - 1.61)$ | $u$ [-0.963, 0.918], $z$ [0.283, 0.937], $s$ [0.56, 2.67] | 9.0 | 36.3 |
| 10 | $u$ Mid, $z$ Low, $s$ Mid | $2.7 + 3.68\,(u - 0.372) - 7.73\,(z - 0.684) + 2.38\,(s - 1.78)$ | $u$ [-0.532, 0.982], $z$ [0.379, 0.976], $s$ [0.802, 2.78] | 9.6 | 12.2 |
| 11 | $u$ Mid, $z$ Low, $s$ High | $1.78 + 1.47\,(u - 0.407) - 3.1\,(z - 0.692) - 0.109\,(s - 2.38)$ | $u$ [-0.417, 0.981], $z$ [0.416, 0.962], $s$ [1.23, 3.56] | 10.1 | 7.8 |
| 2 | $u$ Low, $z$ Low, $s$ High | $-2.14 - 0.447\,(u + 0.0862) + 2.08\,(z - 0.628) - 1.04\,(s - 2.25)$ | $u$ [-0.914, 0.929], $z$ [0.33, 0.936], $s$ [0.986, 3.5] | 8.4 | 7.6 |
| 19 | $u$ High, $z$ Low, $s$ Mid | $1.03 + 1.29\,(u - 0.829) - 14.8\,(z - 0.725) - 0.476\,(s - 1.82)$ | $u$ [0.502, 0.993], $z$ [0.477, 0.972], $s$ [0.903, 2.79] | 6.0 | 4.9 |

</details>

**Quadruped 3,3,3**, task jump, median seed 1050, top 5 of 27 rules. Maximum reconstruction error 4.4e-15.

<details markdown="1">
<summary>Show terms and rules</summary>

- $u$, torso upright (cos): Low $c=-1.05$ $\sigma=1.14$, Mid $c=0.711$ $\sigma=0.759$, High $c=1.05$ $\sigma=0.215$
- $z$, CoM height (m): Low $c=0.245$ $\sigma=0.159$, Mid $c=0.541$ $\sigma=0.315$, High $c=1.21$ $\sigma=0.423$
- $s$, torso speed (m/s): Low $c=0.964$ $\sigma=1.1$, Mid $c=2.64$ $\sigma=1.07$, High $c=3.99$ $\sigma=0.826$

| Rule | IF | THEN $f_k$ | Active range $[q_{10}, q_{90}]$ | Share (%) | $\Delta\theta_k$ (deg) |
|---|---|---|---|---|---|
| 4 | $u$ Low, $z$ Mid, $s$ Mid | $-1.51 + 3.24\,(u - 0.0433) + 11.9\,(z - 0.688) - 1.4\,(s - 2.05)$ | $u$ [-0.866, 0.95], $z$ [0.368, 0.988], $s$ [0.918, 3.17] | 7.2 | 24.1 |
| 0 | $u$ Low, $z$ Low, $s$ Low | $-3.23 + 2.72\,(u + 0.49) - 2.22\,(z - 0.389) + 0.404\,(s - 1.14)$ | $u$ [-0.988, 0.515], $z$ [0.25, 0.581], $s$ [0.332, 2.2] | 2.9 | 21.0 |
| 1 | $u$ Low, $z$ Low, $s$ Mid | $5.21 - 4.47\,(u + 0.327) + 2.21\,(z - 0.433) + 1.17\,(s - 1.73)$ | $u$ [-0.976, 0.859], $z$ [0.269, 0.632], $s$ [0.532, 2.98] | 2.0 | 16.4 |
| 6 | $u$ Low, $z$ High, $s$ Low | $1.97 + 1.15\,(u - 0.104) + 4.92\,(z - 0.844) + 1.81\,(s - 1.58)$ | $u$ [-0.827, 0.946], $z$ [0.443, 1.19], $s$ [0.656, 2.56] | 6.6 | 13.2 |
| 13 | $u$ Mid, $z$ Mid, $s$ Mid | $1.39 + 3.98\,(u - 0.448) - 10.4\,(z - 0.735) + 1.45\,(s - 2.12)$ | $u$ [-0.364, 0.983], $z$ [0.462, 0.998], $s$ [1.06, 3.21] | 8.5 | 12.6 |

</details>

**Quadruped 3,3,3**, task roll, median seed 1010, top 5 of 27 rules. Maximum reconstruction error 5.3e-15.

<details markdown="1">
<summary>Show terms and rules</summary>

- $u$, torso upright (cos): Low $c=-0.764$ $\sigma=0.742$, Mid $c=0.475$ $\sigma=0.582$, High $c=0.971$ $\sigma=0.329$
- $z$, CoM height (m): Low $c=0.408$ $\sigma=0.394$, Mid $c=1$ $\sigma=0.267$, High $c=1.27$ $\sigma=0.126$
- $s$, torso speed (m/s): Low $c=0.957$ $\sigma=1.08$, Mid $c=2.86$ $\sigma=0.89$, High $c=3.78$ $\sigma=0.562$

| Rule | IF | THEN $f_k$ | Active range $[q_{10}, q_{90}]$ | Share (%) | $\Delta\theta_k$ (deg) |
|---|---|---|---|---|---|
| 0 | $u$ Low, $z$ Low, $s$ Low | $-1.82 + 2.84\,(u + 0.338) + 7.59\,(z - 0.529) + 0.324\,(s - 1.3)$ | $u$ [-0.98, 0.796], $z$ [0.262, 0.895], $s$ [0.389, 2.37] | 10.2 | 30.3 |
| 4 | $u$ Low, $z$ Mid, $s$ Mid | $4.2 - 1.34\,(u - 0.00745) - 2.59\,(z - 0.799) + 2.25\,(s - 2.21)$ | $u$ [-0.814, 0.91], $z$ [0.493, 1.08], $s$ [1.23, 3.21] | 4.8 | 11.1 |
| 1 | $u$ Low, $z$ Low, $s$ Mid | $-2.52 + 0.488\,(u + 0.162) + 0.781\,(z - 0.611) - 1.45\,(s - 2.1)$ | $u$ [-0.928, 0.884], $z$ [0.318, 0.926], $s$ [0.988, 3.18] | 6.5 | 8.9 |
| 21 | $u$ High, $z$ Mid, $s$ Low | $2.9 + 3.94\,(u - 0.816) - 0.898\,(z - 0.832) - 2.27\,(s - 1.59)$ | $u$ [0.484, 0.992], $z$ [0.589, 1.06], $s$ [0.721, 2.52] | 6.0 | 8.4 |
| 10 | $u$ Mid, $z$ Low, $s$ Mid | $1.46 - 1.2\,(u - 0.424) - 8.23\,(z - 0.687) + 1.42\,(s - 2.23)$ | $u$ [-0.396, 0.982], $z$ [0.41, 0.953], $s$ [1.22, 3.26] | 8.1 | 6.7 |

</details>

**Quadruped 3,3,3**, task roll_fast, median seed 1060, top 5 of 27 rules. Maximum reconstruction error 2.7e-15.

<details markdown="1">
<summary>Show terms and rules</summary>

- $u$, torso upright (cos): Low $c=-1.04$ $\sigma=1.34$, Mid $c=0.835$ $\sigma=0.813$, High $c=1.15$ $\sigma=0.22$
- $z$, CoM height (m): Low $c=0.202$ $\sigma=0.309$, Mid $c=0.625$ $\sigma=0.359$, High $c=1.33$ $\sigma=0.444$
- $s$, torso speed (m/s): Low $c=0.258$ $\sigma=1.07$, Mid $c=1.79$ $\sigma=1.3$, High $c=4.19$ $\sigma=1.56$

| Rule | IF | THEN $f_k$ | Active range $[q_{10}, q_{90}]$ | Share (%) | $\Delta\theta_k$ (deg) |
|---|---|---|---|---|---|
| 0 | $u$ Low, $z$ Low, $s$ Low | $-3.74 + 3.07\,(u + 0.241) + 10.1\,(z - 0.507) - 0.958\,(s - 1.25)$ | $u$ [-0.981, 0.931], $z$ [0.259, 0.841], $s$ [0.372, 2.29] | 3.0 | 19.9 |
| 16 | $u$ Mid, $z$ High, $s$ Mid | $2.37 - 2.91\,(u - 0.483) + 16.8\,(z - 0.884) + 1.91\,(s - 1.97)$ | $u$ [-0.261, 0.978], $z$ [0.58, 1.18], $s$ [0.955, 3.03] | 6.7 | 15.8 |
| 13 | $u$ Mid, $z$ Mid, $s$ Mid | $2.08 + 2.84\,(u - 0.457) - 7.02\,(z - 0.756) + 0.296\,(s - 1.98)$ | $u$ [-0.373, 0.983], $z$ [0.457, 1.04], $s$ [0.915, 3.09] | 8.7 | 11.9 |
| 11 | $u$ Mid, $z$ Low, $s$ High | $-4.19 + 0.135\,(u - 0.41) - 0.0174\,(z - 0.644) - 1.58\,(s - 2.45)$ | $u$ [-0.482, 0.982], $z$ [0.387, 0.9], $s$ [1.22, 3.65] | 2.7 | 7.0 |
| 15 | $u$ Mid, $z$ High, $s$ Low | $2.64 + 0.114\,(u - 0.478) + 3.8\,(z - 0.889) + 0.243\,(s - 1.53)$ | $u$ [-0.292, 0.981], $z$ [0.565, 1.19], $s$ [0.675, 2.46] | 3.6 | 6.4 |

</details>

<!-- END generated: app_c3 -->

### C.4 Point Mass Maze, constrained

<!-- BEGIN generated: app_c4 -->

**Maze 2,2**, task reach_top_left, median seed 1040, all 4 rules. Maximum reconstruction error 7.1e-15.

<details markdown="1">
<summary>Show terms and rules</summary>

- $x$, x position (m): Left $c=-0.0435$ $\sigma=0.212$, Right $c=0.316$ $\sigma=0.224$
- $y$, y position (m): Bottom $c=-0.328$ $\sigma=0.435$, Top $c=0.316$ $\sigma=0.435$

| Rule | IF | THEN $f_k$ | Active range $[q_{10}, q_{90}]$ | Share (%) | $\Delta\theta_k$ (deg) |
|---|---|---|---|---|---|
| 1 | $x$ Left, $y$ Top | $-1.93 + 75.4\,(x + 0.132) - 7.5\,(y - 0.123)$ | $x$ [-0.284, 0.0897], $y$ [-0.112, 0.283] | 40.6 | 20.0 |
| 0 | $x$ Left, $y$ Bottom | $-2.52 + 27.5\,(x + 0.133) + 3.07\,(y - 0.0559)$ | $x$ [-0.284, 0.0938], $y$ [-0.239, 0.274] | 32.2 | 10.7 |
| 2 | $x$ Right, $y$ Bottom | $4.65 - 9.76\,(x - 0.0223) + 0.391\,(y - 0.0504)$ | $x$ [-0.249, 0.27], $y$ [-0.245, 0.274] | 12.1 | 6.7 |
| 3 | $x$ Right, $y$ Top | $-1.9 + 11.4\,(x - 0.018) + 6.25\,(y - 0.12)$ | $x$ [-0.248, 0.268], $y$ [-0.129, 0.283] | 15.1 | 3.5 |

</details>

**Maze 2,2**, task reach_top_right, median seed 1050, all 4 rules. Maximum reconstruction error 2.9e-15.

<details markdown="1">
<summary>Show terms and rules</summary>

- $x$, x position (m): Left $c=-0.353$ $\sigma=0.434$, Right $c=0.306$ $\sigma=0.439$
- $y$, y position (m): Bottom $c=-0.322$ $\sigma=0.408$, Top $c=0.305$ $\sigma=0.339$

| Rule | IF | THEN $f_k$ | Active range $[q_{10}, q_{90}]$ | Share (%) | $\Delta\theta_k$ (deg) |
|---|---|---|---|---|---|
| 3 | $x$ Right, $y$ Top | $-2.15 - 14.9\,(x + 0.0539) + 3.53\,(y - 0.132)$ | $x$ [-0.276, 0.242], $y$ [-0.0911, 0.284] | 25.2 | 30.0 |
| 0 | $x$ Left, $y$ Bottom | $1.19 + 10.1\,(x + 0.124) - 12.9\,(y - 0.0452)$ | $x$ [-0.284, 0.131], $y$ [-0.245, 0.272] | 24.3 | 23.1 |
| 2 | $x$ Right, $y$ Bottom | $-1.38 - 13.2\,(x + 0.0507) - 1.77\,(y - 0.0427)$ | $x$ [-0.276, 0.247], $y$ [-0.248, 0.273] | 20.8 | 15.6 |
| 1 | $x$ Left, $y$ Top | $0.347 - 12.5\,(x + 0.124) - 5.58\,(y - 0.132)$ | $x$ [-0.284, 0.122], $y$ [-0.0841, 0.283] | 29.6 | 13.4 |

</details>

**Maze 3,3**, task reach_top_left, median seed 1090, all 9 rules. Maximum reconstruction error 2.0e-15.

<details markdown="1">
<summary>Show terms and rules</summary>

- $x$, x position (m): Left $c=-0.306$ $\sigma=0.0813$, Center $c=-0.182$ $\sigma=0.195$, Right $c=0.3$ $\sigma=0.332$
- $y$, y position (m): Bottom $c=-0.307$ $\sigma=0.315$, Center $c=0.199$ $\sigma=0.191$, Top $c=0.315$ $\sigma=0.0679$

| Rule | IF | THEN $f_k$ | Active range $[q_{10}, q_{90}]$ | Share (%) | $\Delta\theta_k$ (deg) |
|---|---|---|---|---|---|
| 7 | $x$ Right, $y$ Center | $2.46 + 2.72\,(x - 0.0112) + 18.9\,(y - 0.129)$ | $x$ [-0.25, 0.267], $y$ [-0.0521, 0.28] | 17.8 | 41.1 |
| 0 | $x$ Left, $y$ Bottom | $-5.34 + 12.3\,(x + 0.241) - 1.4\,(y + 0.000866)$ | $x$ [-0.289, -0.161], $y$ [-0.252, 0.217] | 6.9 | 35.6 |
| 8 | $x$ Right, $y$ Top | $-3.9 - 0.977\,(x + 0.0016) - 23.1\,(y - 0.25)$ | $x$ [-0.223, 0.246], $y$ [0.186, 0.289] | 5.8 | 22.6 |
| 1 | $x$ Left, $y$ Center | $-2.57 + 17.9\,(x + 0.241) + 11.4\,(y - 0.12)$ | $x$ [-0.289, -0.161], $y$ [-0.0465, 0.272] | 8.4 | 20.5 |
| 6 | $x$ Right, $y$ Bottom | $1.45 + 1.44\,(x - 0.0178) + 0.843\,(y + 0.0164)$ | $x$ [-0.248, 0.268], $y$ [-0.267, 0.233] | 15.1 | 18.7 |
| 5 | $x$ Center, $y$ Top | $-2.26 + 8.9\,(x + 0.111) - 1.39\,(y - 0.25)$ | $x$ [-0.274, 0.0673], $y$ [0.187, 0.289] | 6.7 | 14.7 |
| 4 | $x$ Center, $y$ Center | $-0.387 - 2.16\,(x + 0.125) - 6.58\,(y - 0.132)$ | $x$ [-0.282, 0.0725], $y$ [-0.048, 0.28] | 20.2 | 10.4 |
| 3 | $x$ Center, $y$ Bottom | $0.423 - 6.42\,(x + 0.123) + 4.92\,(y + 0.0112)$ | $x$ [-0.281, 0.0764], $y$ [-0.267, 0.237] | 16.8 | 9.9 |
| 2 | $x$ Left, $y$ Top | $-2.27 + 0.719\,(x + 0.23) - 7.96\,(y - 0.243)$ | $x$ [-0.289, -0.146], $y$ [0.176, 0.289] | 2.3 | 6.0 |

</details>

**Maze 3,3**, task reach_top_right, median seed 1050, all 9 rules. Maximum reconstruction error 3.1e-15.

<details markdown="1">
<summary>Show terms and rules</summary>

- $x$, x position (m): Left $c=-0.326$ $\sigma=0.143$, Center $c=-0.121$ $\sigma=0.212$, Right $c=0.282$ $\sigma=0.261$
- $y$, y position (m): Bottom $c=-0.311$ $\sigma=0.292$, Center $c=0.162$ $\sigma=0.197$, Top $c=0.31$ $\sigma=0.095$

| Rule | IF | THEN $f_k$ | Active range $[q_{10}, q_{90}]$ | Share (%) | $\Delta\theta_k$ (deg) |
|---|---|---|---|---|---|
| 3 | $x$ Center, $y$ Bottom | $2.68 + 3.55\,(x + 0.106) - 8.12\,(y + 0.0237)$ | $x$ [-0.28, 0.132], $y$ [-0.269, 0.23] | 14.9 | 27.7 |
| 7 | $x$ Right, $y$ Center | $-2.11 - 9.34\,(x - 0.0334) + 6.2\,(y - 0.116)$ | $x$ [-0.236, 0.272], $y$ [-0.0814, 0.279] | 13.5 | 21.1 |
| 6 | $x$ Right, $y$ Bottom | $-2.02 - 14.8\,(x - 0.0398) - 6.13\,(y + 0.029)$ | $x$ [-0.231, 0.272], $y$ [-0.269, 0.225] | 10.1 | 17.3 |
| 8 | $x$ Right, $y$ Top | $-1.3 - 16.1\,(x - 0.0202) - 4.24\,(y - 0.229)$ | $x$ [-0.217, 0.26], $y$ [0.138, 0.288] | 6.0 | 10.5 |
| 2 | $x$ Left, $y$ Top | $2.37 - 12.3\,(x + 0.197) + 8.68\,(y - 0.224)$ | $x$ [-0.287, -0.0684], $y$ [0.129, 0.288] | 5.1 | 9.7 |
| 0 | $x$ Left, $y$ Bottom | $-2.05 - 0.617\,(x + 0.208) - 3.92\,(y + 0.0156)$ | $x$ [-0.288, -0.0775], $y$ [-0.262, 0.218] | 8.7 | 9.0 |
| 1 | $x$ Left, $y$ Center | $0.891 - 2.16\,(x + 0.209) - 6.08\,(y - 0.113)$ | $x$ [-0.288, -0.0791], $y$ [-0.0675, 0.276] | 12.1 | 7.5 |
| 4 | $x$ Center, $y$ Center | $0.13 - 6.06\,(x + 0.109) + 3.12\,(y - 0.119)$ | $x$ [-0.281, 0.123], $y$ [-0.0735, 0.28] | 20.4 | 6.4 |
| 5 | $x$ Center, $y$ Top | $-0.546 - 1.86\,(x + 0.101) - 5.01\,(y - 0.23)$ | $x$ [-0.277, 0.107], $y$ [0.137, 0.288] | 9.2 | 3.6 |

</details>

<!-- END generated: app_c4 -->

## Appendix D: delivery, provenance and reproduction

### Delivery checklist

| Sub-task / delivery | Status | Where |
|---|---|---|
| Stage 2 seven-arm comparison | done | Summary, Finding 1, Appendix B |
| Stage 3 multi-domain grids | done | Summary, Finding 3, Appendix B |
| Consequent-order ablation (Walker 3,3,3,3 zero-order, 10 seeds) | done | Summary, Finding 3, Appendix B |
| D3: 10 seeds for bounded and unconstrained | done | Finding 2, Appendix B |
| MF figures: before and after, 10 seeds, multi-domain | done | Figures 2 to 4 and 6 |
| Physical IF-THEN tables | done | Finding 4, Appendix C |

### Run status

<!-- BEGIN generated: app_d_runs -->

| Arm | finished | running | missing | expected | Code commit |
|---|---|---|---|---|---|
| `unconstrained_gaussian` | 10 | 0 | 0 | 10 | `d9412c5` |
| `frozen_mf` | 3 | 0 | 0 | 3 | `d8162b3` |
| `constrained_bounded` | 10 | 0 | 0 | 10 | `d8162b3`, `d9412c5` |
| `constrained_cumulative` | 3 | 0 | 0 | 3 | `d8162b3` |
| `constrained_bounded_sigbound` | 3 | 0 | 0 | 3 | `8c44ef2` |
| `constrained_cumulative_sigbound` | 3 | 0 | 0 | 3 | `8c44ef2` |
| `constrained_cumulative_noscale` | 3 | 0 | 0 | 3 | `8c44ef2` |
| `walker_4d_t2` | 10 | 0 | 0 | 10 | `7858abc` |
| `walker_4d_t3` | 10 | 0 | 0 | 10 | `7858abc` |
| `walker_4d_t3_zero` | 10 | 0 | 0 | 10 | `c06561e` |
| `quadruped_3d_t2` | 10 | 0 | 0 | 10 | `7858abc` |
| `quadruped_3d_t3` | 10 | 0 | 0 | 10 | `7858abc` |
| `maze_2d_t2` | 10 | 0 | 0 | 10 | `7858abc` |
| `maze_2d_t3` | 10 | 0 | 0 | 10 | `7858abc` |
| total | 105 | 0 | 0 | 105 |  |

<!-- END generated: app_d_runs -->

### Checkpoints

<!-- BEGIN generated: app_d_checkpoints -->

| FB checkpoint | SHA256 |
|---|---|
| `artifacts/runs/fb/point_mass_maze-T6.5-zsrl-159/checkpoints/840000.pt` | `e008cbd9cef5df61d527c62b4395d837d7af5298cf165d5e7b657d2063c030a5` |
| `artifacts/runs/fb/quadruped-T6.5-zsrl-155/checkpoints/220000.pt` | `968d13de2c8920dd013cf4c8b02d6a99ceb19ff51a614ed46a21c40b39bddb6e` |
| `artifacts/runs/fb/walker-T4.1.3.1-zsrl-297/checkpoints/660000.pt` | `9b194f3546a8377ce8d918c1f4512571b1123166333d6dd3948b71cc48bc31a8` |

<!-- END generated: app_d_checkpoints -->

### Artifacts

- Runs: `artifacts/anfis-mf-constraints/stage2-walker-pilot/<arm>/ft<seed>/` and `artifacts/anfis-mf-constraints/stage3-multidomain/<condition>/ft<seed>/`.
- Regenerated data: `artifacts/anfis-mf-constraints/report_data/` (`returns.json`, `mf_health.json`, `rule_tables.json`, `runs.csv`, `sources.json` with input SHA256 values, table snippets).
- Analysis code: `zero_shot_rl/analysis/anfis_mf_constraints/`.

### Reproduce

From a checkout whose `artifacts/` and `datasets/` hold the runs above (CPU only, under a minute on `idlab1`):

```bash
CUDA_VISIBLE_DEVICES="" uv run python -m zero_shot_rl.analysis.anfis_mf_constraints.build_report \
  --artifacts-root artifacts --datasets-root datasets --docs-dir docs/anfis-mf-constraints
```

The command rewrites the figures, the data files and every generated table in this report.
