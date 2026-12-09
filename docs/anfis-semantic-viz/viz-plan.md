# Pre-Registration: Rule-Level Causal Attribution and Visualization for 4-Sensor ANFIS

Status: Plan only, revised 2026-12-09 (nothing launched; the run set in §4 needs user approval before any job starts). Written against `main` @ `9db7e18`. Previous version: 2026-12-08, `main` @ `5166a7f`.

### What changed in this revision

1. **Question reframed.** The main question is now causal: which of the 36 rules are needed for ANFIS's gain, and which are enough? Visualization is the supporting half.
2. **Old plots diagnosed from code.** The old 1D plots are M plots (§1). The plan no longer guesses why they look alike. It tests five named causes (H1–H5).
3. **New hypothesis H5.** The policy only sees the part of a reward that lies in the span of $B$. Part of the change ANFIS makes may be invisible to it.
4. **New Step 0 gate.** Cheap z-space checks run first. A task that fails them is reported and dropped from the later tests.
5. **Rule importance is now an angle in z space** (it was a vector norm). Support (how often a rule fires) is reported separately.
6. **Two kinds of switch-back test, two directions.** Rule-consequent revert and term revert; removal (necessity) and restoration (sufficiency); random-$K$ control.
7. **New yardstick for "gain".** Gain is now IQM(finetuned) − IQM(warm-start model), not ANFIS − $z_r$. This is a change from the old plan.
8. **More agreement metrics.** Top-5 overlap, rank agreement, Spearman, sign agreement, the range across seeds, and a check that rule indices line up across seeds.
9. **Decision criteria rewritten** with four pre-registered tests (Holm-corrected) and a three-level verdict. The 0.2 cross-task margin is new and needs your approval (§7).
10. **Budget, prerequisites, and a Not-doing list added.** The warm-start models are not saved by the T6.5 runs (§6).

## 1. Scope & Objective

**In plain words.** ANFIS is a small set of 36 fuzzy rules. It chooses the task vector $z$ that the frozen policy follows, and it beats the zero-shot baseline. We ask whether the 36 rules carry meaning that is specific to each task and that explains this gain. The other possibility is that ANFIS applies the same generic reshaping to every task. The main tool is to switch rules back to their starting values and see whether return falls. Plots support this.

**Question.** Do the learned rules of the 4-sensor Cartesian ANFIS (36 rules) explain its gain on clean Walker, and are they different for `stand`, `walk`, `run` and `flip`?

**Contribution.** A rule-level causal test (which rules are needed, which are enough) plus the plots that show what the rules do. The tests use only existing T6.5 checkpoints, with no new training.

### 1.1 What the old plots show

Read from the code, not assumed:

- **T6.2 `ref_binned_slices.png`** (`extract_ref_binned` in `tasks/T6.2-faster-update-algo/analyze/reward_figs.py`). For each sensor it makes 25 equal-width bins between the 1st and 99th percentile of that sensor on the 10,000 offline reference states. In each bin it averages the raw ANFIS output $\hat r_\phi(s)$ and the true reward, then takes the mean and standard deviation over 10 seeds. Bins with fewer than 20 states are dropped.
- **T6.3 `figures/z_reward/*.png`** (`tasks/T6.3-sensors/analyze/z_reward.py`). The curve is not $\hat r_\phi$. It is the implied reward $r_z(s)=B(s)^\top\Sigma_B^{-1}z$, the unique reward inside the span of $B$ that gives the same $z$. It is rescaled with one affine fit per task and averaged in 25 equal-width bins between the 1st and 99th percentile of each sensor.
- Both are **M plots**: the average of the model output over all dataset states that fall in one narrow bin of one sensor. Sensors move together (an upright torso is usually also high), so each bin also mixes in the effect of the other sensors.
- Both were made from T6.2 runs under shifted dynamics (friction and actuator "mild" conditions) with the 800k-step `final` checkpoints. This plan uses the T6.5 clean-environment `best` checkpoints.
- Neither plot subtracts the warm-start reward. The old plan called the warm-start reward $\hat r_{\text{init}}$ "the warm-start true reward". In the code it is the output of the warm-start ANFIS, which is fitted to the true reward (`warmstart_anfis`, 500 Adam steps) and is close to it (mse $2\times10^{-4}$, cosine $0.99999$ for `stand`, seed 1000).
- $\hat r_\phi$ is a function of the 4 sensors of one state only. It does not depend on the action.

### 1.2 Hypotheses and the test for each

| Hypothesis | In plain words | Test | Output |
|---|---|---|---|
| **H1** RND washout | The offline data are mostly falling and flailing states, so plots over them show only the shared "stay upright" pattern. | Repeat every reward-space comparison under two state sets: the offline RND states and the states visited by clean rollouts of $z_r$, the warm-start model and the finetuned model. Say whether any conclusion changes. | Side-by-side tables and plots |
| **H2** Baseline dominance | The raw reward hides what finetuning changed, because the warm-start reward is large and the change is small. | Use the change $\Delta r_\phi=\hat r_\phi-\hat r_{\text{init}}$, divided by its standard deviation, and compare tasks on it. | $\Delta r_\phi$ plots; cross-task correlation of $\Delta r_\phi$ |
| **H3** Interactions hidden | Averaging over the other sensors erases rules of the form "IF sensor A is low AND sensor B is high". | Compute Friedman's H-statistic for the 6 sensor pairs per task. Draw 2-D plots only for high-H pairs. Replace binned averages by ALE plots plus ICE curves. | H table; ALE and ICE plots; 2-D plots |
| **H4** No link to rollouts | Offline plots do not show which rules fire while the policy acts. | Rule-activation timeline on clean rollouts: top-3 firing rules, $\hat r_\phi$ against the true reward, high-return against low-return episodes. | Timelines |
| **H5** Policy cannot see part of the reward | The policy only receives $z_R=Br$ (FB; Touati & Ollivier), and `weighted_z` in `zero_shot_rl/latent/anfis.py` rescales $z$ to a fixed length, so only its direction counts. A change in $\hat r_\phi$ that is outside the span of $B(s)$ (the rewards that are a weighted sum of the 50 numbers of $B(s)$) changes nothing for the policy. | Step 0: the angle between the finetuned and warm-start $z$, and the visible fraction of $\Delta r_\phi$. | Step 0 table per task and seed |

## Plain-language glossary

| Term | What it means here | Why it matters | Reference |
|---|---|---|---|
| ANFIS | A small rule set: each rule says "IF the four sensors look like this THEN add this value". Here there are 36 rules. | It is the object we analyze. | — |
| Sensor, term, membership function | A sensor is one of 4 numbers read from the state (`torso_height`, `torso_upright`, `horizontal_velocity`, `angmomentum`). A term is a fuzzy label on one sensor (like "low" or "high"). Its membership function says how strongly a value belongs to the term. | Terms are shared by many rules, so changing one term changes many rules. | — |
| Cartesian rules | One rule for every combination of one term per sensor. With 3, 2, 3 and 2 terms we get $3\cdot2\cdot3\cdot2=36$ rules. | Gives each rule a fixed grid index that can be compared across seeds. | — |
| Consequent | The "THEN" part of a rule: $f_k(x)=W_kx+b_k$ (4 slopes and 1 constant) on the standardized sensors. | It is what a rule adds to the output. | — |
| $\hat r_\phi(s)$ | The ANFIS output for state $s$: $\sum_k\bar w_k(x)f_k(x)$, where $\bar w_k$ is how strongly rule $k$ fires (weights sum to 1). | It acts as a learned reward weight on each state. | — |
| $B(s)$, $z$, $z_R=Br$ | $B(s)$ is a 50-number summary of state $s$ from the frozen FB model. The task vector is $z\propto\frac1N\sum_i\hat r_\phi(s_i)B(s_i)$, then rescaled to a fixed length. | The policy sees the reward only through $z$. | [FB](https://arxiv.org/abs/2103.07945) |
| Angle in z space | The angle between two $z$ vectors. | $z$ has fixed length, so only direction matters. A vector norm would not be meaningful. | [FB](https://arxiv.org/abs/2103.07945) |
| sep-CMA-ES | A search method that tries random parameter sets and keeps the better ones. "sep" means one step size per parameter. | It trained all 200 ANFIS parameters, memberships and consequents together. | — |
| Warm-start model (reference run) | The ANFIS before search starts: first fitted to the true task reward. One per task and seed. | It is the "starting values" that rules are switched back to. | — |
| Finetuned model | The ANFIS after the search, saved as `<task>_best.pt`. | It is the model whose gain we explain. | — |
| Reference states | 10,000 states from the offline RND dataset (reference seed 42) used to compute $z$ during training. | $z$ is defined on these states. All z-space numbers use them. | — |
| Coverage distribution | The set of states over which two rewards are compared. | Two rewards can look equal on one state set and different on another. We use two sets (H1). | [EPIC](https://arxiv.org/abs/2006.13900) |
| $\Delta r_\phi$ | $\hat r_\phi-\hat r_{\text{init}}$: what finetuning changed. Divided by its standard deviation for plots. | It removes the shared baseline (H2). | — |
| Visible fraction | The share of $\Delta r_\phi$ that can be written as a weighted sum of the 50 numbers of $B(s)$ ("lies in the span of $B$"): $\lVert\Pi\Delta r\rVert^2/\lVert\Delta r\rVert^2$, where $\Pi$ projects onto that span. | Only this part can change $z$ (H5). | [FB](https://arxiv.org/abs/2103.07945) |
| M plot | The average of the output over all states inside one bin of one sensor. | Mixes in the effect of correlated sensors. This is what the old plots are. | [Apley & Zhu](https://arxiv.org/abs/1612.08468) |
| ALE plot | For each narrow bin of one sensor, the average change of the output when that sensor moves across the bin. The changes are added up from bin to bin. | It does not mix in the effect of other sensors the way an M plot does. | [Apley & Zhu](https://arxiv.org/abs/1612.08468) |
| ICE curve | One curve per state: the output as one sensor is varied and the others stay fixed at that state's values. | Shows whether states respond differently. A flat average can hide opposite curves. | [Goldstein et al.](https://arxiv.org/abs/1309.6392) |
| H-statistic | A number in $[0,1]$ for a pair of sensors: the share of their joint effect that is not the sum of the two single-sensor effects. | Tells us which sensor pairs need 2-D plots (H3). | [Molnar, Interpretable ML, Interaction](https://christophm.github.io/interpretable-ml-book/interaction.html) |
| Rule importance $c_k$ and support | Importance: the angle in z space caused by switching rule $k$'s consequent back to its starting values. Support: $\mathbb E[\bar w_k]$, how much rule $k$ fires on the reference states. | A rule that rarely fires can still matter in some states, so we rank by both, separately. | [RuleFit](https://arxiv.org/abs/0811.1679) |
| Consequent revert | Set one rule's 5 consequent numbers back to their warm-start values. | Changes exactly one rule. | — |
| Term revert | Set the center and width of one term back to their warm-start values. | Changes every rule that uses that term (12 or 18 of the 36). | — |
| Removal test (necessity) | Start from the finetuned model, switch the top-$K$ rules back, and measure the return lost. | If return falls, those rules were needed. | [Heimersheim & Nanda](https://arxiv.org/abs/2404.15255); [ERASER](https://arxiv.org/abs/1911.03429) (comprehensiveness) |
| Restoration test (sufficiency) | Start from the warm-start model, copy in only the top-$K$ finetuned rules, and measure the return that comes back. | If return comes back, those rules were enough. | [Heimersheim & Nanda](https://arxiv.org/abs/2404.15255); [ERASER](https://arxiv.org/abs/1911.03429) (sufficiency) |
| Random-$K$ control | Repeat the test with $K$ rules chosen at random. | The ranking only counts if it beats random sets. | [ROAR](https://arxiv.org/abs/1806.10758) |
| Gain | IQM(finetuned) − IQM(warm-start model), on the same test seeds. | Reverting everything lands on the warm-start model, so this is the size of what rules can explain. | — |
| IQM | Interquartile mean: the mean of the middle half of the episode returns. | A return summary that outliers affect little. | — |
| Top-5 overlap (Jaccard) | Shared rules between two top-5 lists, divided by the number of rules in either list. 1 means same list. | Measures whether two seeds or two tasks pick the same rules. | [Disagreement Problem](https://arxiv.org/abs/2202.01602) |
| Spearman rank correlation | Agreement between two full rankings of the 36 rules. | Looks past the top 5. | [Disagreement Problem](https://arxiv.org/abs/2202.01602) |
| Rashomon set | The set of models that are about equally good. We treat the 10 seeds as such a set. | One seed's ranking may be one of many valid answers, so we report the range over seeds. | [Fisher et al.](https://arxiv.org/abs/1801.01489) |
| Wilcoxon signed-rank test, Holm correction | A paired test of whether one number is systematically larger than another across seeds. Holm adjusts the p-values when several tests are run. | Used for the four primary tests. | — |

## 2. Primary Comparison

**In plain words.** Old: 1D averages of the raw output and no causal test. New: a cheap check that the question can be answered (Step 0), a rule ranking, switch-back tests on that ranking, agreement across seeds and tasks, and plots that explain the result.

All analyses use the existing **clean-environment 4-sensor Cartesian ANFIS checkpoints** (`sep-CMA-ES`, 36 rules, 10 seeds `1000..1090`, T6.5 `be46979`).

| Dimension | Baseline / Reference | Proposed |
|---|---|---|
| **Reward view** | 1D M plots of raw $\hat r_\phi$ over RND states | $\Delta r_\phi$ and its visible part; ALE plus ICE; 2-D plots only for high-H pairs; each under two coverage distributions |
| **Can the question be answered?** | Not checked | Step 0: z-space angle, visible fraction, and gain per task |
| **Rule importance** | None (norm of $\mathbb E[\bar w_k\Delta f_kB]$ in the old plan) | Angle $c_k$ in z space, and support, ranked separately |
| **Causal verification** | Descriptive plots only | Removal and restoration tests with consequent revert and term revert; random-$K$ control |
| **Agreement** | Top-5 Jaccard only | Jaccard, top-5 position match, Spearman, sign agreement; range over seeds; grid-alignment check |
| **Sensor → behavior link** | Static offline bins | Rule-activation timeline on clean rollouts |

### Step 0. Gate: can the later analysis mean anything?

**In plain words.** If finetuning barely moved $z$, or moved it only in a direction the policy cannot see, then there are no task-specific rules to find. We check this first, with no environment runs for (a) and (b).

Notation: $N=10{,}000$ reference states, $d=50$, $B\in\mathbb R^{N\times d}$ the matrix of $B(s_i)$, $\Delta r\in\mathbb R^N$ the values of $\Delta r_\phi$ on those states.

- **(a) Angle.** For each task and seed, the angle between the finetuned $z$ and the warm-start $z$.
- **(b) Visible fraction.** $V=\lVert\Pi\Delta r\rVert^2/\lVert\Delta r\rVert^2$, where $\Pi=B(B^\top B)^{-1}B^\top$ projects onto the column space of $B$. This is the same projection T6.3 uses for $r_z$. Reference values: a random vector has $V\approx d/N=0.005$; the true task reward $r$ gives $V(r)$, the visible share of the reward the policy is meant to follow.
- **(c) Gain exists.** The gain (finetuned minus warm-start, IQM over 20 test episodes) is positive. This needs environment runs (the two latents of Tier 1 in §4).
- **Gate.** A task passes if the median over seeds of (a) is at least 10°, the median of (b) is at least $5\,d/N=0.025$, and the gain is positive in at least 8 of 10 seeds. A task that fails is reported as "not analyzable" with the numbers, and is dropped from the primary tests. The Holm correction then runs over the tasks that passed.
- **Task comparison, in two spaces.** In z space: the cosine between the changes $\Delta z=z_{\text{ft}}-z_{\text{ws}}$ of two tasks, compared with the same cosine between two seeds of one task. In reward space: the Pearson correlation of $\Delta r_\phi$ between tasks, over each coverage distribution. Pearson correlation ignores scale. EPIC defines such comparisons for rewards $R(s,a,s')$ and also removes shaping terms first. That removal may only partly apply to a state-only $\hat r_\phi(s)$, so we use the correlation and state that limit.
- z-space numbers always use the 10,000 offline reference states, because those define $z$. The coverage distribution only changes reward-space comparisons and plots.

### Step 1. Rule importance and support

**In plain words.** Each rule adds one piece to the vector $z$ is built from. We remove one rule's change at a time and measure how far $z$ turns.

The sum over states splits by rule: $U=\frac1N\sum_i\hat r_\phi(s_i)B_i=\sum_k u_k$ with $u_k=\frac1N\sum_i\bar w_k(x_i)f_k(x_i)B_i$ (the importance-plus-support view of RuleFit). Let $\tilde u_k$ be the same sum with $f_k$ replaced by its warm-start version $f_k^{0}$. Then:

- $z_{-k}$ is $z$ recomputed from $U-u_k+\tilde u_k$. This is exact and needs no environment.
- **Importance** $c_k=\angle(z_{\text{full}},z_{-k})$ (in degrees). Not a vector norm: $z$ is rescaled to a fixed length, so length carries no information.
- **Support** $=\frac1N\sum_i\bar w_k(x_i)$, and the rule's consequent coefficients (the change from warm-start, 5 numbers).
- Rank the 36 rules by $c_k$ and by support separately. Report the rank correlation between the two rankings. The top-$K$ sets used in the tests of Step 2 are ranked by $c_k$ only, and are computed on the offline reference states without any test-seed return.

### Step 2. Switch-back tests

**In plain words.** We switch rules back to their starting values and measure whether return drops (needed), and we copy only a few finetuned rules into the starting model and measure whether return returns (enough). Both are compared with random rule sets.

The search changed all parameters (`param_scope: all`, the T6.5 walker `cmaes_anfis` config), so memberships and consequents both changed. Each term is shared by many rules: the 3 `torso_height` terms and the 3 `horizontal_velocity` terms by 12 rules each, the 2 `torso_upright` terms and the 2 `angmomentum` terms by 18 rules each. So there are two different interventions, reported separately:

| Intervention | What is reset | Removal test starts from | Restoration test starts from |
|---|---|---|---|
| (i) **Consequent revert** (clean, one rule at a time) | the 5 consequent numbers of rule $k$ | finetuned model (finetuned terms kept) | warm-start model (warm-start terms kept) |
| (ii) **Term revert** (changes every rule sharing the term) | center and width of one term | finetuned model | warm-start model |

- **Removal test (necessity).** Reset the top-$K$ rules and measure the return lost.
- **Restoration test (sufficiency).** Copy the finetuned values of only the top-$K$ rules into the warm-start model and measure the return recovered.
- $K\in\{1,3,5,10\}$ in the environment. The full curve $K=1..36$ is computed in z space only (angle to $z_{\text{full}}$, no environment), with 1,000 random sets per $K$. Ranking by $c_k$ and then measuring an angle is partly circular, so the z-space curve only describes. Evidence comes from returns.
- **Random control.** For each task, seed and $K$, draw $R=10$ random $K$-rule sets from all 36 rules (`numpy.random.default_rng(0)`; the same sets are used in both directions). A ranking counts only if its top-$K$ beats the random sets, as in ROAR.
- **Term revert** is run one term at a time: 10 terms, both directions, in the environment (descriptive).
- **Reference points.** Two extra models per task and seed show how much each parameter group carries: finetuned terms with all 36 warm-start consequents, and warm-start terms with all 36 finetuned consequents. Reverting only consequents does not land on the warm-start model, because the terms stay finetuned, so these two models are reported next to the gain.
- **Interaction test (secondary).** In the finetuned top-5 rules, keep for each rule the one slope with the largest absolute value (slopes act on standardized sensors, so they are comparable) and the constant, and set the other three slopes to 0. Report the return lost, and the z-space angle against random-5.
- **Gain** $g=$ IQM(finetuned) − IQM(warm-start model), on the same test seeds. This replaces "ANFIS − $z_r$" as the primary yardstick, since the interventions move between these two models. The old "ANFIS − $z_r$" gap is kept as a descriptive number.
- **Limit.** Unlike ROAR, we do not retrain after resetting rules, so the remaining rules cannot compensate. A rule that looks needed here may be replaceable if the model were retrained. We do not test that.

### Step 3. Agreement across seeds and tasks

**In plain words.** If the 10 seeds disagree on which rules matter, a rule table from one seed is one of many valid answers.

- **Within one task, across seeds** (45 seed pairs per task) and **across tasks** (different seeds, all 6 task pairs). Metrics: (1) top-5 overlap (Jaccard); (2) top-5 position match, the share of the 5 positions that hold the same rule; (3) Spearman correlation over all 36 rules; (4) sign agreement: the share of the 5 consequent changes (from warm-start) of a rule that have the same sign in both models, averaged over rules.
- **Range over seeds.** For every rule, report the minimum and maximum of $c_k$ over the 10 seeds, next to the mean (the Rashomon view).
- **Alignment check.** The grid index lines rules up across seeds only if the term centers stay near where they started. For each term, report how far its center moved from the warm-start center, in units of the spacing between neighboring warm-start centers. Also report whether the order of the terms on each sensor is kept. The alignment is treated as valid for a term if its center moved by less than half the spacing and the order is kept. In the one checkpoint opened while writing this plan (`stand`, seed 1000), the three `horizontal_velocity` centers ended at $0.05,\ 1.26,\ 0.76$ (standardized units). Their order is not the one a "low, mid, high" label expects, so the check is needed.

### Step 4. Plots and the rule table

**In plain words.** These show what the rules do. They explain the Step 2 result and are not evidence on their own.

- $\Delta r_\phi$ and its visible part, for each task, under both coverage distributions (H1, H2, H5). Colored bands show the range over seeds.
- ALE plots and ICE curves for each sensor (ICE curves colored by `torso_upright` regime: above 0.7, between, below 0; the `torso_upright` panel is colored by `torso_height` tercile). H-statistics for the 6 sensor pairs, for $\hat r_\phi$ and for $\Delta r_\phi$. Draw 2-D plots for the two largest-H pairs per task if $H\ge0.1$ (H3).
- Structured `IF…THEN…` rule table: terms translated to physical units (center × stored `x_std` + `x_mean`), ranked by $c_k$, with support and consequent coefficients. Plus a 36-rule × 4-task heatmap of $c_k$.
- Rule-activation timeline on clean rollouts (H4): per-step sensors, top-3 firing rules, $\hat r_\phi$ against the true reward, for `z_r`, the warm-start model and the finetuned model; high-return against low-return episodes. The rollouts come from the Step 0 gain evaluation, with sensors logged at every step. They also give the rollout coverage distribution for H1.

## 3. Frozen Protocol

**In plain words.** These are the fixed choices. Nothing here changes after results are seen.

| Factor | Value |
|---|---|
| Host & GPU | `idlab1` GPU0 (environment evaluations only; z-space analysis runs on CPU) |
| Primary Domain & Tasks | `walker / clean` (`stand, walk, run, flip`), 4 sensors (`torso_height, torso_upright, horizontal_velocity, angmomentum`), 36 Cartesian rules (terms 3, 2, 3, 2), T6.5 `cmaes_anfis` checkpoints (10 seeds `1000..1090`; test IQM `808.6 / 706.3 / 230.4 / 475.3` vs `z_r` `592.5 / 326.6 / 148.2 / 347.6`) |
| Checkpoints analyzed | `<task>_best.pt` in `artifacts/T6.5-more-env/dicos-zsrl-t65/runs/cmaes_anfis_walker_clean_ft<seed>/out/*/models/` (all 40 present). Same files the T6.5 test numbers use. FB checkpoint `660000.pt` on `idlab1` has the SHA-256 recorded in the run provenance (`9b194f35…`) |
| Reference states | 10,000 RND states (reference seed 42), $d=50$ |
| Reference run | Per task and seed, the warm-start model, regenerated (§6) |
| Coverage distributions | (1) the 10,000 offline RND reference states; (2) states visited by clean rollouts of `z_r`, the warm-start model and the finetuned model, every 10th step |
| Secondary Validation Domains (Stage B) | `quadruped / clean` and `point_mass_maze / clean` (each 4-sensor, 36 rules from T6.5), run only if the Walker pipeline gives a clearly verified result |
| Evaluation Split | Held-out clean test env seeds `25..44` ($E=20$ episodes per latent) × 10 finetune seeds × 4 tasks. No test return is used to rank rules |
| Interventions | (i) consequent revert, (ii) term revert; each in removal and restoration directions; $K\in\{1,3,5,10\}$; $R=10$ random sets per task, seed and $K$ (draw seed 0); secondary slope-zeroing; two reference models |
| Gain | $g$ = IQM(finetuned) − IQM(warm-start model), same test seeds, per task and seed |
| Primary tests | (IQM = interquartile mean over the 20 test episodes of one task and seed.) Removal test, consequent revert, $K=5$, top-5 against mean of the 10 random-5 sets; one test per task (4 tests); paired over 10 seeds; Wilcoxon signed-rank, one-sided; Holm correction over the tasks that passed Step 0. Everything else is `(post-hoc / descriptive)` |
| Compute Budget | Zero training. Environment evaluations only, about 90,480 episodes (§4) |
| Agreement metrics | Jaccard, top-5 position match, Spearman, sign agreement; within task across seeds, and across tasks; range over seeds; alignment check |

## 4. Budget and Approval

**In plain words.** The run set is large enough that it needs your approval. It is split into two tiers, so Tier 1 can run first.

One episode is 1,000 environment steps. Per (task, seed) pair, with $R=10$ and 20 test episodes per latent:

| Tier | Latents per pair | What | Episodes (×40 pairs ×20) |
|---|---|---|---|
| 1 | 2 | warm-start model, finetuned model (Step 0 gain; also the rollouts) | 1,600 |
| 1 | 2 | two reference models (finetuned terms + warm-start consequents; warm-start terms + finetuned consequents) | 1,600 |
| 1 | 11 | primary test: removal, consequent revert, $K=5$: 1 top + 10 random | 8,800 |
| 1 | — | `z_r` rollouts, 4 tasks × 20 | 80 |
| **Tier 1 total** | **15** | | **12,080** |
| 2 | 33 | removal, $K\in\{1,3,10\}$: $3\times(1+10)$ | 26,400 |
| 2 | 44 | restoration, $K\in\{1,3,5,10\}$: $4\times(1+10)$ | 35,200 |
| 2 | 20 | term revert, 10 terms × 2 directions | 16,000 |
| 2 | 1 | slope-zeroing on top-5 | 800 |
| **Tier 2 total** | **98** | | **78,400** |
| **All** | **113** | $40\times113\times20+80$ | **90,480** |

- Step 0 (a), (b), Step 1, Step 3 and the z-space curves need no environment.
- Wall time (an estimate, not a measurement). A T6.5 `flip` log shows 800k training steps plus 20 evaluations of 20 episodes (about 1.2M steps) in 463 s on DiCOS, so about 2.6k steps/s for one process. That gives about 1.3 h for Tier 1 and 8.4 h for Tier 2, or about 10 h in total for one process. Throughput on `idlab1` GPU0 must be measured before launch.
- Tasks that fail Step 0 are skipped, so these are upper bounds.
- **No job runs until you approve the run set.** Tier 2 only starts after Tier 1 is reviewed.

## 5. Decision Criteria

**In plain words.** First, can the question be answered (Step 0)? Then, do the rules matter (removal against random)? Then, are they specific to each task (overlap within a task against overlap across tasks)? Each verdict is per task.

**Primary tests (pre-registered).** Four tests, one per task. For each task and seed, the loss is $L=$ IQM(finetuned) − IQM(model with rules reset). Test whether $L$ is larger for the top-5 set than for the mean of the 10 random-5 sets, paired over the 10 seeds (Wilcoxon signed-rank, one-sided), with Holm correction over the tasks that passed Step 0. With 10 seeds the smallest one-sided p-value is $1/1024\approx0.001$, so the Holm cutoffs ($0.0125$ for the first test, up to $0.05$ for the last) can be reached only if nearly all seeds agree.

Let $F_{\text{top}}=\text{mean}_s L_{\text{top}}/\text{mean}_s g$ (share of the gain removed) and $R_{\text{top}}$ the same ratio for restoration with top-5 (return recovered over $g$).

**Verdict for a task** (first row that matches):

| Verdict | Condition (all must hold) |
|---|---|
| **Rules matter and are task-specific** | Step 0 passes; same-task cross-seed top-5 overlap ≥ 0.6 **and** at least 0.2 above the cross-task overlap; primary test significant; $F_{\text{top}}\ge0.5$ |
| **Rules matter but are shared across tasks** | Step 0 passes; same-task overlap ≥ 0.6, margin over cross-task overlap < 0.2; primary test significant; $F_{\text{top}}\ge0.5$ |
| **Stable but not causal** | Same-task overlap ≥ 0.6; primary test not significant (removal is no worse than random-5) |
| **Not analyzable** | Step 0 fails (numbers reported) |
| **Inconclusive** | Anything else; reported as is |

**Sub-verdicts** for the first two rows, from restoration: **needed and enough** if $R_{\text{top}}\ge0.5$; **needed but not enough alone** (rules work together) if $R_{\text{top}}<0.5$.

**Generic reshaping (the claim is falsified)** applies to all tasks together: it holds if the cross-task top-5 overlap is at least 0.6, the sign agreement of the consequent changes across tasks is at least 0.8, and the primary test is not significant in any task that passed Step 0. In words: the same few rules top all four tasks with near-identical consequents, and removing them is no worse than removing random rules.

- Everything outside the four primary tests is `(post-hoc / descriptive)`: $K\ne5$, restoration, term revert, slope-zeroing, plots, coverage comparisons.
- Stage B (`quadruped`, `point_mass_maze`) runs only if Walker gives a clearly verified result (some task with a significant primary test and a stable overlap), as before.
- No overall single verdict is pre-registered. The report states how many of the four tasks fall in each row.

## 6. Prerequisite: the warm-start models are not saved

**In plain words.** The tests need each seed's starting model, and the earlier runs did not save it. We rebuild it and check the rebuild against what was saved.

The T6.5 runs save only `<task>_final.pt` and `<task>_best.pt`. The warm-start model (`warmstart_anfis`, 500 Adam steps from a seeded random start) is not stored. Only its mse and cosine are in `meta["warmstart"]`. The plan therefore starts with a reproduction step (no environment):

1. For each seed and task, set `torch.manual_seed(ft_seed + 100 × task_index)` (task order `stand, walk, run, flip`), build the ANFIS from `configs/anfis/walker.yaml`, run `init_from_data` and `warmstart_anfis` on the reference states, as `train_task` does on CPU (`--device cpu`).
2. Check against the checkpoint: the reproduced warm-start mse and cosine match `meta["warmstart"]` (cosine within 1e-4, mse within 1%), the recomputed $z_r$ matches `meta["z_r"]`, and the recomputed $z$ of the finetuned model matches `meta["z"]`. The T6.5 runs ran on DiCOS and the current `main` has changed `anfis.py` and `anfis_z.py` since `be46979`, so these checks are needed.
3. If any check fails, stop and report. Do not substitute another warm-start.

## 7. Items needing your approval

**In plain words.** These numbers and definitions are new. They are not final until you approve them.

New thresholds and definitions in this revision:

- Step 0 gate: median angle ≥ 10°, median visible fraction ≥ 5× chance ($0.025$), gain positive in ≥ 8 of 10 seeds.
- Gain yardstick changed to IQM(finetuned) − IQM(warm-start model).
- Same-task overlap must exceed cross-task overlap by at least **0.2** (new margin), with the 0.6 level kept from the old plan.
- $F_{\text{top}}\ge0.5$ and $R_{\text{top}}\ge0.5$ as ratios of means over seeds.
- Primary tests: one-sided Wilcoxon with Holm correction (the old plan used $p<0.01$ paired).
- Generic-reshaping rule: cross-task overlap ≥ 0.6 and sign agreement ≥ 0.8.
- $R=10$ random sets per task, seed and $K$ (compromise: it cuts the noise of the random baseline by about 3× against one draw, and cost grows linearly with $R$).
- Restoration starts from the warm-start model with warm-start terms, as written. Consequents were tuned together with the finetuned terms, so restoration may understate sufficiency; the two reference models show this.
- Descriptive only: alignment rule (center moved less than half the spacing), 2-D plot cutoff $H\ge0.1$, reproduction tolerances (1e-4, 1%).

## 8. Not doing

- No retraining after resetting rules (see the limit in Step 2).
- No new finetuning runs.
- No new tasks or environments in Stage A.
- No use of test-seed returns to rank or select rules.
