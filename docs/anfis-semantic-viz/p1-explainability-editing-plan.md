# Pre-Registration: Multi-Seed IF-THEN Explainability and Rule-Based Runtime Editing (Priority 1)

- **Author:** Chih-Chung, Chang
- **Date:** 2026-12-22
- **Status:** Plan only (nothing launched). 2026-12-22 · `main` @ `60c15cf`.
- **Parent work:** [report.md](report.md) (v2 + O1), [viz-plan.md](viz-plan.md), [o1-rule-switching-plan.md](o1-rule-switching-plan.md), [archive-v1/report-v1.md](archive-v1/report-v1.md) (all frozen, not edited).
- **Target branch:** `feat/p1-anfis-explainability-editing` (shared analysis code), `main` (docs and plan).

## 1. Task Brief & Delivery Map

Verbatim task brief (Priority 1: Explainability & Rule-Based Editing):

> Controllability sits under explainability. Readable `IF-THEN` rules must be established first so runtime editing directly maps to rule semantics.
>
> - **Task 1.1: Multi-seed & Cross-domain `IF-THEN` Rule Tables** *(inference only)*: Extract clean, publication-ready `IF ... THEN ...` rule tables from existing T6.5 ANFIS checkpoints using rollout states (no RND fallback). Cover Clean Walker (all 10 seeds, with cross-seed consistency of top rules) and at least one second domain (`quadruped` or `point_mass_maze`).
> - **Task 1.2: Align Concrete `IF-THEN` Rules with Runtime Editing** *(analysis only)*: Map the exact rules masked by O1 `rule_zero` back to their linguistic `IF ... THEN ...` statements and parameters so readers see *which rule* produces *which behavioral change*.
> - **Task 1.3: Multi-seed Editing Validation & Second Domain Check** *(inference only)*: Extend Walker `channel_zero` / `rule_zero` / `rule_neg` from 1 best seed to all 10 ANFIS seeds, adding a matched-count `random_rule_mask` control. Run the same rule/channel zeroing check on a second domain (`point_mass_maze` or `quadruped`), skipping the falsified Free-Q calibration.
> - **Task 1.4: `channel_zero` vs. `rule_zero` Selection Criterion** *(analysis only)*: Verify across 10 seeds whether membership-function (MF) coverage / cross-sensor coupling predicts when channel-level zeroing vs. rule-level zeroing is required (e.g., Walker `run` broad velocity MF).

| Sub-task / delivery | RQ | Method | Planned output |
|---|---|---|---|
| Task 1.1: Multi-seed & cross-domain `IF-THEN` tables | RQ-1.1 | Rollout-state firing-weighted IF intervals with domain-fixed physical labels + centered exact linear THEN across 10 seeds (`walker`, `point_mass_maze`) | Main tables (representative seed + 10-seed consistency summary), full 10-seed CSV/Appendix under `artifacts/anfis-semantic-viz/p1/tables/` |
| Task 1.2: Align O1 masked rules with `IF-THEN` | RQ-1.2 | CPU analysis mapping existing O1 `rule_zero` masks to physical `IF-THEN` statements and post-switch sensor changes | Dedicated compact alignment table (Task 1.2) + full masked-rule dump in Appendix |
| Task 1.3: Multi-seed editing + `point_mass_maze` | RQ-1.3 | Mid-episode ($t=250$) switching across 5 arms (`full`, `channel_zero`, `rule_zero`, `rule_neg`, `random_rule_mask`) on 10 seeds per domain | Per-domain multi-seed tables, figures, and CSVs under `artifacts/anfis-semantic-viz/p1/editing/` |
| Task 1.4: Channel vs. rule selection criterion | RQ-1.4 | Pre-registered correlation and stratified check of MF coverage and cross-sensor coupling against $\Delta_{\text{edit}}$ across 40 Walker task-seed pairs | Predictor table, scatter figure, and pooled vs. within-task statistics |

## 2. Scope & Objective

Establish readable, mathematically exact `IF-THEN` rule tables across 10 seeds and two domains (`walker`, `point_mass_maze`), then connect those exact rules to multi-seed runtime editing (`channel_zero` vs. `rule_zero`) and a quantitative criterion for choosing between the two levers.

Concrete gaps in prior reports:

- **Unreadable v1 `IF-THEN` output ([archive-v1/report-v1.md](archive-v1/report-v1.md)).** v1 printed raw unconstrained CMA-ES Gaussian parameters ($\mu \pm \sigma$) that drifted outside physical bounds (for example `flip` `angmomentum` at $78.4 \pm 9.93$ while visited states lie in $[-7.3, 13.8]$), named terms by relative center rank, printed uncentered THEN formulas with mixed sensor scales, and relied on hand-written prose (`rule_meanings.py`) for seed 1000 only.
- **Single-seed, single-domain editing ([report.md](report.md)).** v2 + O1 evaluated only 1 best seed per Walker task, lacked a matched-count random-rule control, left `point_mass_maze` untested, and offered only a post-hoc reading of why `run` favored `channel_zero`.

## 3. Primary Comparisons & Exact `IF-THEN` Representation

### New `IF-THEN` representation (Tasks 1.1 and 1.2)

For each active rule $k$ ($\sum_n \bar{w}_k(x_n) > 10^{-3}$) on a task's rollout states (zero RND data read):

1. **IF (firing-weighted physical interval + domain-fixed label).** Compute the $\bar{w}_k$-weighted 10th and 90th percentiles $[q_{10,kd}, q_{90,kd}]$ and firing center $\bar{x}_{kd}$ for each sensor $d$. Attach a fixed physical semantic label determined solely by $\bar{x}_{kd}$ and domain constants (Appendix A), never by per-seed $\mu$ rank. Omit sensor $d$ from the IF clause when $[q_{10,kd}, q_{90,kd}]$ spans at least 80% of the task rollout 5th-to-95th percentile range.
2. **THEN (exact centered linear consequent).** Rewrite $f_k(x) = \sum_d W_{kd} x_d + b_k$ identically around $\bar{x}_k$:

$$f_k(x) = \bar{r}_k + \sum_{d=1}^{D} W_{kd}\,(x_d - \bar{x}_{kd}), \qquad \bar{r}_k = f_k(\bar{x}_k)$$

Main tables show $\bar{r}_k$ plus exact slopes $W_{kd}$ for sensors whose local effect $|W_{kd}|(q_{90,kd} - q_{10,kd}) \ge 0.1$. Full raw parameters and exact reconstruction checks ($< 10^{-5}$) are saved to CSV and Appendix.
3. **Presentation split.** Task 1.1 main tables show the top 3 to 5 rules by rollout importance for 1 representative seed (median-IQM seed per task) plus a cross-10-seed consistency table (fraction of seeds matching each physical firing region and primary-sensor slope sign). Task 1.2 uses a separate compact table listing the top O1 `rule_zero`-masked rules per task alongside their post-switch behavioral deltas. All 10 seeds $\times$ 36 rules go to Appendix and CSV.

### Runtime editing arms (Task 1.3)

All five arms share identical frozen FB weights, ANFIS checkpoints, env seeds, switch step ($t=250$), and jitter protocol:

| Arm | Definition at $t = 250$ | Role |
|---|---|---|
| `full` | Unedited $z_{\text{full}}$ | Baseline reference |
| `channel_zero` | Zero target sensor column(s) in $\mathbf{Z}_{\text{dict}}$ | Channel-level editing |
| `rule_zero` | Set $m_k = 0$ for active rules meeting physical predicate in $\mathbf{Z}_{\text{rule}}$ | Rule-level editing |
| `rule_neg` | Set $m_k = -1$ for the same rules | Sign-inversion safety boundary |
| `random_rule_mask` | Set $m_k = 0$ for 5 random subsets of active rules matching $\lvert S_{\text{mask}}\rvert$ (seed base 2000 + `ft_seed`) | Matched-count null control |

## 4. Frozen Experiment Protocol

| Factor | Value |
|---|---|
| Host and GPU | `idlab1` GPU0 (inference only), CPU analysis |
| Domains and tasks | Clean `walker` (`stand`, `walk`, `run`, `flip`) and clean `point_mass_maze` (`reach_top_left`, `reach_top_right`, `reach_bottom_right`, excluding unsolved `reach_bottom_left` with `best_iqm` 21.20) |
| ANFIS checkpoints | All 10 T6.5 `cmaes_anfis` clean seeds (`ft1000` to `ft1090`, `<task>_best.pt`) per domain |
| FB checkpoints | `walker`: `walker-T4.1.3.1-zsrl-297/checkpoints/660000.pt` (sha256 `9b194f35…`). `point_mass_maze`: `point_mass_maze-T6.5-zsrl-159/checkpoints/840000.pt` (sha256 `e008cbd9…`) |
| Rollout states (Task 1.1) | 10 env seeds (25 to 34), 1000 steps per episode under each checkpoint's `z_ft`, no RND fallback |
| Reference set (Task 1.3) | 10k seed-42 RND transitions matching T6.5 (`datasets/walker/rnd/dataset.npz` for `walker`, and 10k seed-42 subset extracted from DiCOS `point_mass_maze/rnd/dataset.npz` and staged to `idlab1`) |
| Editing eval (Task 1.3) | 10 env seeds (25 to 34), 500 steps, switch at $t = 250$, 5 jitter draws (relative $10^{-6}$, seed base 1000), Free-Q calibration skipped |
| Execution stages | Stage 0: Task 1.2 CPU alignment on existing O1 outputs (zero GPU). Stage 1: Walker 10 seeds (Tasks 1.1, 1.3, 1.4). Stage 2: `point_mass_maze` 10 seeds (Tasks 1.1, 1.3) |

## 5. Decision Criteria

- **Task 1.1 (exactness and cross-seed consistency).** Centered `IF-THEN` formulas must reproduce ANFIS outputs within $10^{-5}$ max error across all 70 `(task, seed)` checkpoints (40 Walker + 30 Maze). Cross-seed consistency is reported descriptively as the fraction of seeds (out of 10) sharing the dominant physical firing region and primary-sensor slope sign.
- **Task 1.2 (rule-to-edit alignment).** Every O1 `rule_zero` behavioral change on Walker must trace to explicit masked rules whose physical firing centers and THEN slopes match the suppressed sensor.
- **Task 1.3 (multi-seed editing vs. random mask).** `rule_zero` is confirmed on a task when its 10-seed median post-switch primary-sensor suppression strictly exceeds `random_rule_mask` on at least 7 of 10 seeds while preserving upright posture on Walker (`torso_height` $\ge 0.85$ m, `torso_upright` $\ge 0.50$ on `walk`/`run`). On `point_mass_maze`, suppression is measured by increase in post-switch target distance $d_{\text{target}}$ and drop in task return over steps 300 to 500.
- **Task 1.4 (selection criterion).** Across all 40 Walker `(task, seed)` pairs, define $\Delta_{\text{edit}} = \text{supp}_{\text{channel\_zero}} - \text{supp}_{\text{rule\_zero}}$, primary-sensor max MF coverage $C_{\max}$ (rollout win share of the broadest active term on the primary sensor), and cross-sensor firing coupling $H_{\text{cross}}$ (off-target sensor share of masked-rule firing-weighted reward variance). The criterion is supported if Spearman $\rho(C_{\max}, \Delta_{\text{edit}}) \ge 0.50$ (or $\rho(H_{\text{cross}}, -\Delta_{\text{edit}}) \ge 0.50$) and the sign holds within tasks, not only across pooled tasks. Otherwise report the negative result honestly.

## Appendix A: Frozen Domain Physical Labels and O1 Predicates

### Domain-fixed physical semantic labels

| Domain | Sensor | Fixed physical bins and labels |
|---|---|---|
| `walker` | `torso_height` | `fallen` ($< 0.5$ m), `crouched` ($[0.5, 1.0)$ m), `standing` ($\ge 1.0$ m) |
| `walker` | `torso_upright` | `inverted` ($< 0.0$), `tilted` ($[0.0, 0.7)$), `upright` ($\ge 0.7$) |
| `walker` | `horizontal_velocity` | `backward` ($< -0.2$ m/s), `slow` ($[-0.2, 0.5)$ m/s), `walk` ($[0.5, 2.0)$ m/s), `fast` ($\ge 2.0$ m/s) |
| `walker` | `angmomentum` | `back_spin` ($< -3.0$), `neutral` ($[-3.0, 3.0]$), `fwd_spin` ($> 3.0$) |
| `point_mass_maze` | `pos_x` | `left` ($< -0.05$), `center` ($[-0.05, 0.05]$), `right` ($> 0.05$) |
| `point_mass_maze` | `pos_y` | `bottom` ($< -0.05$), `middle` ($[-0.05, 0.05]$), `top` ($> 0.05$) |
| `point_mass_maze` | `vel_x`, `vel_y` | `neg` ($< -0.05$), `still` ($[-0.05, 0.05]$), `pos` ($> 0.05$) |

### Frozen channel and rule-mask predicates (Task 1.3)

| Domain | Task | `channel_zero` sensor(s) | `rule_zero` / `rule_neg` predicate on active firing center $\bar{x}_k$ | Primary eval metric (steps 300 to 500) |
|---|---|---|---|---|
| `walker` | `stand` | `torso_height` | $\bar{h}_k > 0.8$ m | `torso_height` |
| `walker` | `walk` | `horizontal_velocity` | $\bar{v}_k > 0.5$ m/s | `horizontal_velocity` |
| `walker` | `run` | `horizontal_velocity` | $\bar{v}_k > 0.5$ m/s | `horizontal_velocity` |
| `walker` | `flip` | `torso_upright`, `angmomentum` | $\overline{\text{am}}_k > 5.0$ | `angmomentum` |
| `point_mass_maze` | `reach_top_left` | `pos_x`, `pos_y` | $\bar{x}_{k,\text{pos\_x}} < 0$ and $\bar{x}_{k,\text{pos\_y}} > 0$ | $d_{\text{target}}$, return |
| `point_mass_maze` | `reach_top_right` | `pos_x` | $\bar{x}_{k,\text{pos\_x}} > 0$ | $d_{\text{target}}$, return |
| `point_mass_maze` | `reach_bottom_right` | `pos_x`, `pos_y` | $\bar{x}_{k,\text{pos\_x}} > 0$ and $\bar{x}_{k,\text{pos\_y}} < 0$ (fallback $\bar{x}_{k,\text{pos\_y}} < 0$ if empty, logged) | $d_{\text{target}}$, return |
