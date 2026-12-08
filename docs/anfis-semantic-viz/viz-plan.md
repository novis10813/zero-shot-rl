# Pre-Registration: Semantic Visualization & Causal `IF...THEN...` Rule Analysis for 4-Sensor ANFIS

Status: Plan only (nothing launched). 2026-12-08 · `main` @ `5166a7f`.

## 1. Scope & Objective

**Contribution:** Replace 1D marginal binned plots with a task-contrastive, rule-level visualization and causal ablation suite for 4-sensor Cartesian ANFIS (36 rules) on clean environments, directly testing whether ANFIS learns distinct, performance-critical `IF...THEN...` semantics across tasks or collapses to a nearly task-invariant shaping function.

**Gap:** Prior visualizations (T6.2 `ref_binned_slices.png`, T6.3 `figures/z_reward/*.png`) plot 1D marginal averages of $r_\phi(s)$ over the offline RND dataset. Visually, these curves look almost identical across tasks (`stand`, `walk`, `run`, `flip`), failing to show how sensor readings drive task-specific behavior or whether ANFIS exhibits genuine `IF...THEN...` structure. Four concrete hypotheses explain why 1D marginal plots obscure differences:

1. **RND distribution washout:** Random offline states are dominated by falling/flailing; 1D marginals over RND are dominated by the shared "stay upright" contrast.
2. **Scale/affine baseline dominance:** Because $z \propto \mathbb{E}_\rho[r_\phi(s) B(s)]$, plotting raw $r_\phi(s)$ hides the **finetuning delta** $\Delta r_\phi(s) = \hat{r}_\phi(s) - \hat{r}_{\text{init}}(s)$ relative to the warm-start true reward.
3. **Marginalization destroys interactions:** Averaging over other sensors erases conditional `IF A AND B THEN ...` rule structure.
4. **No link to on-policy rollouts:** Offline RND plots do not show which rules actually fire during clean rollouts or connect rule activation to episode return.

## 2. Primary Comparison

All analyses operate on existing **clean-environment 4-sensor Cartesian ANFIS checkpoints** (`sep-CMA-ES`, 36 rules, 10 seeds `1000..1090`, T6.5 `be46979`).

| Dimension | Baseline / Reference | Proposed Semantic Analysis |
|---|---|---|
| **Reward function view** | Raw 1D marginal binned average over RND | **Normalized delta** $\Delta r_\phi(s) = \hat{r}_\phi(s) - \hat{r}_{\text{init}}(s)$ (zero-mean, unit-std on $\rho$) + **conditional 2D surfaces** (sliced by dominant regime, e.g., `upright > 0.7` vs `upright < 0`) with learned membership boundaries and clean rollout visitation overlays (`z_r` vs `ANFIS-z`) |
| **Rule semantics (`IF...THEN...`)** | None (rules not inspected individually) | **Structured `IF...THEN...` rule table** translating learned Gaussian memberships into physical thresholds (`Low/Mid/High` + physical units), ranked by **$\Delta z$-attribution** $c_k = \|\mathbb{E}_\rho[\bar{w}_k(s)\,\Delta r_k(s)\,B(s)]\|$, plus a **36-rule × 4-task heatmap** and **10-seed rule-consistency index** |
| **Sensor → behavior link** | Static offline bins only | **Rollout rule-activation timeline** on clean episodes: per-step sensors, top-3 firing rules $\bar{w}_k(s_t)$, $r_\phi(s_t)$ vs $r_{\text{true}}(s_t)$, and instantaneous true reward (`z_r` vs `ANFIS-z`, high- vs low-return episodes) |
| **Causal verification** | Descriptive plots only | **Causal rule ablation** on clean test seeds `25..44`: revert top-$K$ rules ($K \in \{1, 3, 5, 10\}$ by $c_k$) to warm-start vs reverting $K$ random rules; also ablate cross-sensor consequent slopes ($W_{k,j} \to 0$ for $j \neq$ rule-relevant sensors) to test interaction necessity |

## 3. Frozen Protocol

| Factor | Value |
|---|---|
| Host & GPU | `idlab1` GPU0 |
| Primary Domain & Tasks | `walker / clean` (`stand, walk, run, flip`), 4 sensors (`torso_height, torso_upright, horizontal_velocity, angmomentum`), 36 Cartesian rules, T6.5 `cmaes_anfis` checkpoints (10 seeds `1000..1090`; test IQM `808.6 / 706.3 / 230.4 / 475.3` vs `z_r` `592.5 / 326.6 / 148.2 / 347.6`) |
| Secondary Validation Domains (Stage B) | `quadruped / clean` and `point_mass_maze / clean` (each 4-sensor, 36 rules from T6.5), run only if the Walker pipeline produces clear, causally verified rule tables |
| Evaluation Split (Causal Ablation) | Held-out clean test env seeds `25..44` ($E = 20$ episodes/seed × 10 finetune seeds) |
| Compute Budget | Zero training; analysis + eval-only causal ablations (minute-scale on `idlab1` GPU0) |
| Quantitative Differentiability Metrics | (1) Cross-task cosine distance of normalized $\Delta r_\phi$ across the 4 tasks (vs raw $r_\phi$); (2) Cross-task Jaccard overlap of top-5 rules (low overlap = task-specific rules; high overlap = shared shaping); (3) Cross-seed Jaccard overlap of top-5 rules within the same task (high overlap = stable semantics); (4) Causal ablation drop $\Delta\text{IQM}_{\text{top-}K}$ vs $\Delta\text{IQM}_{\text{random-}K}$ |

## 4. Decision Criteria

- **Confirms visualization bottleneck + genuine `IF...THEN...` semantics:** (a) $\Delta r_\phi$ and conditional 2D/rule-attribution views clearly separate `stand / walk / run / flip` (task-specific top-5 rules with cross-seed consistency ≥ 0.6), **and** (b) reverting the top-5 rules to warm-start causes ≥ 50% of the clean-env gain (`ANFIS - z_r`) to vanish and significantly exceeds random-5 rule ablation ($p < 0.01$ paired across seeds).
- **Falsifies task-specific `IF...THEN...` semantics (confirms "they really are nearly the same"):** Even under $\Delta r_\phi$, conditional 2D slices, and $\Delta z$-attribution, the same few rules dominate all 4 tasks with nearly identical consequent signs, and ablating top-$K$ rules produces no larger drop than random-$K$ rules (implying ANFIS acts mainly as a generic low-dimensional projector rather than a task-specific fuzzy rule base).
