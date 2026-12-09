# Pre-Registration: Semantic Visualization of the 36 Rules of the 4-Sensor ANFIS

Status: Plan only, revised 2026-12-09 (nothing launched; the rollout set in §3 needs user approval). `main` @ `4192a85`. Earlier versions: 2026-12-08 @ `5166a7f`; first 2026-12-09 revision @ `4192a85`.

**In plain words.** We already have trained ANFIS models (36 fuzzy rules each) for four Walker tasks. The old plots of them look almost the same for every task. We do not know if that is because the tasks really are alike, or because the plots hide the differences. This plan only draws and measures the existing models in new ways: it shows what each rule means, how the models differ from their starting point, and which rules fire while the robot moves. Then it says whether the new views tell `stand`, `walk`, `run` and `flip` apart. It trains nothing, compares no returns, and does not test whether the rules cause the performance (that was done in earlier experiments).

### What changed in this revision

1. The first 2026-12-09 revision gave too much weight to causal attribution (switch-back tests, significance tests). It is removed. This version returns to the 2026-12-08 goal: visualization.
2. Removed: ablation, restoration, random-rule controls, the Step 0 gate, IQM gain, Wilcoxon/Holm, the 90k-episode budget.
3. Kept: the diagnosis of the old plots from code, hypotheses H1–H4 plus new H5, the `IF…THEN…` rule table with z-space rule importance and support, agreement across seeds and tasks, the warm-start rebuild.
4. New: all numbers are descriptive. The only environment use is a small rollout set (§3), inference only.

## 1. Scope & Objective

**Question.** Which views of the trained 4-sensor Cartesian ANFIS (36 rules) show distinct, readable `IF…THEN…` meaning for `stand`, `walk`, `run`, `flip`, and do the tasks look alike under all of them?

### 1.1 What the old plots show (read from the code)

- **T6.2 `ref_binned_slices.png`** (`extract_ref_binned`, `tasks/T6.2-faster-update-algo/analyze/reward_figs.py`): raw ANFIS output $\hat r_\phi(s)$ averaged in 25 equal-width bins (1st–99th percentile) of one sensor over the 10,000 offline reference states; mean and std over 10 seeds.
- **T6.3 `figures/z_reward/*.png`** (`tasks/T6.3-sensors/analyze/z_reward.py`): not $\hat r_\phi$ but the implied reward $r_z(s)=B(s)^\top\Sigma_B^{-1}z$, rescaled by one affine fit per task, averaged in 25 equal-width bins between the 1st and 99th percentile of each sensor.
- Both are **M plots**: an average over all states in one bin of one sensor. Sensors move together (an upright torso is usually also high), so each bin also mixes in the other sensors' effect.
- Both come from T6.2 runs under shifted dynamics (friction and actuator "mild") with the 800k-step `final` checkpoints, not from clean-environment T6.5 `best` checkpoints.
- Neither subtracts the warm-start reward. That reward $\hat r_{\text{init}}$ is the output of the warm-start ANFIS, fitted to the true reward (`warmstart_anfis`; mse $2\times10^{-4}$, cosine $0.99999$ for `stand`, seed 1000).
- $\hat r_\phi$ depends on the 4 sensors of one state only, not on the action.

### 1.2 Hypotheses and the offline analysis for each

| Hypothesis | In plain words | Analysis |
|---|---|---|
| **H1** RND washout | The offline data are mostly falling and flailing states, so plots over them show the shared "stay upright" pattern. | Draw every reward-space figure under two state sets: the offline RND reference states, and states visited by clean rollouts (§3). |
| **H2** Baseline dominance | The raw reward is large and the change finetuning made is small, so the change is hidden. | Draw $\Delta r_\phi=\hat r_\phi-\hat r_{\text{init}}$, divided by its standard deviation. |
| **H3** Interactions hidden | Averaging over other sensors erases rules like "IF A is low AND B is high". | Compute the H-statistic for the 6 sensor pairs per task first. Then ALE plus ICE plots. Draw 2-D plots only for high-H pairs. |
| **H4** No link to rollouts | Offline plots do not show which rules fire while the robot moves. | Rule-activation timeline on clean rollouts (§3). |
| **H5** Policy cannot see part of the reward | The policy only sees $z$, and $z$ depends on the reward only through $B(s)$; $z$ is also rescaled to a fixed length, so only its direction counts. A part of $\Delta r_\phi$ outside the span of $B(s)$ (the rewards that are a weighted sum of its 50 numbers) cannot change the policy. | Report two numbers (§2.4). No pass/fail. They tell the reader how much of what is drawn can matter to the policy. |

## Plain-language glossary

| Term | What it means here | Reference |
|---|---|---|
| ANFIS, rule, term, consequent | The model is 36 rules. A rule says "IF the four sensors look like this THEN add this value". A term is a fuzzy label on one sensor (like "low"). The consequent is the "THEN" value $f_k(x)=W_kx+b_k$. There is one rule per combination of terms ($3\cdot2\cdot3\cdot2=36$), so rule $k$ has a fixed grid index. | — |
| Warm-start model | The same ANFIS right before the search began, fitted to the true task reward. One per task and seed. | — |
| $\hat r_\phi$, $\Delta r_\phi$ | $\hat r_\phi(s)=\sum_k\bar w_k(x)f_k(x)$ is the ANFIS output (the rule strengths $\bar w_k$ sum to 1). $\Delta r_\phi$ is the change from the warm-start model. | — |
| $B(s)$, $z$ | $B(s)$ is a 50-number summary of state $s$ from the frozen FB model. $z\propto\frac1N\sum_i\hat r_\phi(s_i)B(s_i)$ over the reference states, rescaled to a fixed length. | [FB](https://arxiv.org/abs/2103.07945) |
| Angle in z space, visible fraction | The angle between two $z$ vectors. The visible fraction of $\Delta r$ is $\lVert\Pi\Delta r\rVert^2/\lVert\Delta r\rVert^2$, where $\Pi$ projects onto the span of $B$ (the share of $\Delta r$ that can change $z$). | [FB](https://arxiv.org/abs/2103.07945) |
| Coverage distribution | The set of states over which rewards are compared. | [EPIC](https://arxiv.org/abs/2006.13900) |
| M plot | The average of the output over all states in one bin of one sensor. This is the old plot. | [Apley & Zhu](https://arxiv.org/abs/1612.08468) |
| ALE plot | Average change of the output as one sensor crosses a narrow bin, added up bin by bin. Other sensors' effect is not mixed in. | [Apley & Zhu](https://arxiv.org/abs/1612.08468) |
| ICE curve | One curve per state: the output as one sensor varies and the rest stay at that state's values. | [Goldstein et al.](https://arxiv.org/abs/1309.6392) |
| H-statistic | In $[0,1]$ for a sensor pair: the share of their joint effect that is not the sum of their single effects. | [Molnar](https://christophm.github.io/interpretable-ml-book/interaction.html) |
| Rule importance, support | Importance: the angle in z space when rule $k$'s consequent is set back to its warm-start values (computed from numbers, no environment). Support: how much rule $k$ fires on the reference states. | [RuleFit](https://arxiv.org/abs/0811.1679) |
| Top-5 overlap (Jaccard), Spearman | Shared rules in two top-5 lists divided by rules in either list; and rank agreement over all 36 rules. | [Disagreement Problem](https://arxiv.org/abs/2202.01602) |

## 2. Primary Comparison

**In plain words.** Old: 1D averages of the raw output. New: views of the change from the warm-start model, of the rules themselves, and of the rules in action. All of §2 runs on CPU from saved checkpoints.

| Dimension | Baseline | Proposed |
|---|---|---|
| Reward view | 1D M plots of raw $\hat r_\phi$ | $\Delta r_\phi$ (and its visible part), ALE + ICE, 2-D plots for high-H pairs, each under two state sets |
| Rule semantics | Rules not inspected | `IF…THEN…` table with importance and support; 36-rule × 4-task heatmap |
| Sensor → behavior | Static offline bins | Rule-activation timeline on clean rollouts |
| Task difference | Eyeballed | Cross-task vs cross-seed distances and overlaps (§2.3) |

### 2.1 Reward-space views (H1–H3)

Per task and seed, draw $\hat r_\phi$ and $\Delta r_\phi$ ($\div$ std) against each sensor as ALE curves, with ICE curves (200 sampled states) colored by `torso_upright` regime (above 0.7, between, below 0; the `torso_upright` panel is colored by `torso_height` tercile). Show the range over the 10 seeds as a band. Compute the H-statistic for the 6 sensor pairs of $\hat r_\phi$ and of $\Delta r_\phi$. Draw 2-D plots for the two largest-H pairs per task. Every figure is drawn for both state sets (H1).

### 2.2 Rule table and heatmap

Rule importance and support, per task and seed. Let $u_k=\frac1N\sum_i\bar w_k(x_i)f_k(x_i)B_i$, so the unnormalized $z$ is $\sum_ku_k$. Let $\tilde u_k$ be $u_k$ with $f_k$ replaced by its warm-start version. Then $c_k=\angle(z_{\text{full}},z_{-k})$ with $z_{-k}$ from $\sum_ju_j-u_k+\tilde u_k$. No environment is used. Support is $\frac1N\sum_i\bar w_k(x_i)$. The two are ranked separately. The `IF…THEN…` table lists, for each task, the 36 rules with their terms in physical units (center × stored `x_std` + `x_mean`), consequent coefficients and their change from warm-start, importance, support. A 36 × 4 heatmap of $c_k$ shows tasks side by side, with the range over seeds.

### 2.3 Agreement across seeds and tasks

- **Rules.** Top-5 overlap (Jaccard) and Spearman over all 36 rules: within a task across seeds (45 pairs per task) against across tasks (different seeds, all task pairs), for importance and for support.
- **Rewards.** Distance $=1-$ Pearson correlation of the reward values over the reference states, for the normalized $\Delta r_\phi$ view and for the raw $\hat r_\phi$ view: cross-task against cross-seed within a task. This answers whether the Δ view separates tasks better than the raw view.
- **Alignment check.** The grid index aligns rules across seeds only if term centers stay near their start. For each term, report how far its center moved from the warm-start center, in units of the gap between neighboring warm-start centers, and whether the order of terms on each sensor is kept. Reported only, with no cutoff. In the one checkpoint opened while writing this plan (`stand`, seed 1000), the three `horizontal_velocity` centers are $0.05,\ 1.26,\ 0.76$ (standardized), so the order can change.

### 2.4 H5 numbers (descriptive)

Per task and seed: (a) the angle between the finetuned $z$ and the warm-start $z$; (b) the visible fraction of $\Delta r_\phi$, next to the value for a random vector ($d/N=50/10000=0.005$) and for the true reward. They are reported, and nothing is excluded because of them.

## 3. Rollout set (inference only; needs user approval)

**In plain words.** The timeline and the "states the robot actually visits" views need the robot to move once with the existing models. This only logs sensors and rule strengths. No returns are used for any claim.

| Item | Value |
|---|---|
| Latents | `z_r` (per task) and the finetuned `<task>_best.pt` $z$ of seeds `1000, 1030, 1060` |
| Episodes | `z_r`: 4 tasks × 10 = 40. Finetuned: 4 tasks × 3 seeds × 10 = 120. Env seeds `25..34` |
| **Total** | **160 episodes** (160,000 steps; about a minute at the roughly 2.6k steps/s seen in a T6.5 training log; an estimate) |
| Logged per step | the 4 sensors, rule strengths $\bar w_k$, observation, true reward |
| Use | timeline of top-3 firing rules vs $\hat r_\phi$ and true reward; high-return and low-return episodes are picked by logged return only to show contrast; the visited states (every 10th step, about 16,000) are the second state set for H1 |

z-space numbers always use the 10,000 offline reference states, since they define $z$. The second state set only changes reward-space figures.

## 4. Frozen Protocol

| Factor | Value |
|---|---|
| Host & GPU | `idlab1` GPU0 (rollouts only); everything else CPU |
| Primary Domain & Tasks | `walker / clean` (`stand, walk, run, flip`), 4 sensors (`torso_height, torso_upright, horizontal_velocity, angmomentum`), 36 Cartesian rules (terms 3, 2, 3, 2), T6.5 `cmaes_anfis` checkpoints (10 seeds `1000..1090`, `sep-CMA-ES`, `be46979`) |
| Checkpoints | `<task>_best.pt` under `artifacts/T6.5-more-env/dicos-zsrl-t65/runs/cmaes_anfis_walker_clean_ft<seed>/` (all 40 present) |
| Reference states | 10,000 RND states, reference seed 42 |
| Secondary Validation Domains (Stage B) | `quadruped / clean` and `point_mass_maze / clean` (4-sensor, 36 rules from T6.5), only if Walker gives a clear result |
| Compute Budget | Zero training. CPU analysis plus 160 inference episodes |

## 5. Prerequisite: rebuild the warm-start models

The T6.5 runs did not save them (only `meta["warmstart"]`: mse and cosine). For each seed and task: `torch.manual_seed(ft_seed + 100 × task_index)` (order `stand, walk, run, flip`), build the ANFIS from `configs/anfis/walker.yaml`, run `init_from_data` and `warmstart_anfis` on the reference states, on CPU, as `train_task` does. Check the rebuild against `meta["warmstart"]`, `meta["z_r"]` and `meta["z"]` (recomputed from the finetuned model). `main` has changed `anfis.py` and `anfis_z.py` since `be46979`, and T6.5 ran on DiCOS, so the check is needed. If it does not match, stop and report.

**Fallback.** If the rebuild cannot be matched, use the true task reward as the reference in reward-space plots (the warm-start fit is close to it). The rule table then shows learned consequents and support, with no "change from start" column and no importance angle.

## 6. Decision Criteria

**In plain words.** We compare how far apart the tasks are with how far apart two seeds of one task are. No separation rule is fixed in advance. All numbers are computed and reported, and the user judges by eye, after seeing the results, whether the new views separate the tasks. Nothing is a significance test.

- **Reported numbers.** Cross-task and cross-seed overlaps (top-5 Jaccard, Spearman) and distances (1 − Pearson r), for the $\Delta r_\phi$ view and for the raw $\hat r_\phi$ view, side by side. No cutoff is pre-registered.
- **What to look for (a description, not a threshold).** If the new views separate the tasks, the cross-task distance is visibly larger than the cross-seed distance within a task, the same task keeps similar top rules across seeds, and the gap is larger for $\Delta r_\phi$ than for raw $\hat r_\phi$. Then the old plots hid real differences. If the tasks really are nearly the same, even $\Delta r_\phi$, the conditional (ALE/ICE/2-D) views and the rule-level views look as alike across tasks as two seeds of one task, and the same few rules top every task.
- Anything between is reported as it is, with the numbers.
- This plan does not test whether the rules cause the performance. That was done in earlier experiments and is out of scope.
- Stage B runs only if Walker gives a clear result, as judged by the user.

**Needs your approval:** the rollout set (160 episodes: `z_r` 4 tasks × 10, and finetuned seeds `1000, 1030, 1060` 4 tasks × 3 seeds × 10, env seeds `25..34`).

**Accepted 2026-12-09:** the `torso_upright` regime cutoffs (0.7, 0) and the "two largest-H pairs" rule for 2-D plots. The earlier request to approve a separation definition ("cross-task < cross-seed", 0.6 overlap, "Δ-view gap > raw-view gap") is withdrawn: the user decided not to define one up front.

## 7. Not doing

- No training and no new finetuning.
- No return or performance comparison.
- No ablation, switch-back, restoration or significance tests.
- No new tasks or environments in Stage A.
