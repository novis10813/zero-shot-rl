# Results: second-domain post-hoc ANFIS projection and physical gradients (Task 2.1, Quadruped)

- **Author:** Chih-Chung, Chang
- **Date:** 2026-12-23
- **Plan:** [task-2-1-plan.md](task-2-1-plan.md)
- **Parent work:** [stage-a-report.md](stage-a-report.md) (Walker Stage A, frozen)
- **Commit:** `408f884` on `feat/posthoc-anfis-projection` (`git_dirty = false`)
- **Scope:** Clean `quadruped` (`stand`, `jump`, `roll`, `roll_fast`), 8 valid methods in main figures (9 evaluated in raw CSVs, with `ReLA (z)` excluded from main figures because 35 of 40 T6.5 checkpoints fell back to step-0 `z_r` after online divergence), 10 latent seeds per method, zero baseline retraining, 12,800 inference episodes on `idlab1` GPU0. RQ2B rule transplant and View A return grids are skipped by design.
- **Provenance and reproducibility:** see [Appendix D](#appendix-d-delivery-checklist-provenance-and-reproducibility) for checkpoint hashes, artifact paths, and exact commands.

## Summary

**Core question.** Do the Walker Stage A structural findings generalize to Clean `quadruped`, namely that offline baselines and `ANFIS (sep-CMA-ES)` project inside a bounded-norm 4-sensor ANFIS basis while stronger direct-$z$ optimizers fail projection due to `basis_norm_limit`?

**Verdict.** **Yes on the core RQ1 and RQ2A structural claim, with one important View B caveat.** All four offline and ANFIS baselines (`Frozen FB (z_r)`, `BLS`, `Soft FB (z_r)`, and `ANFIS (sep-CMA-ES)`) beat the random-$z$ null on 4 of 4 quadruped tasks at $\rho_{\text{task}}$ (cosine 0.987 to 0.999, $r^2$ above null 95th percentile on all 4 tasks). By contrast, both empirically stronger direct-$z$ optimizers (`LoLA (z)` and `CMA-ES (z)`) confirm RQ1 on 0 of 4 tasks and fall below the random-$z$ $r^2$ 95th percentile on 4 of 4 tasks (cosine 0.747 to 0.836, oracle $r^2$ 0.242 to 0.284). In RQ2A, **8 of 8 (100%) significant return gaps over online `ANFIS (sep-CMA-ES)` classify as `basis_norm_limit`** even inside each seed's own learned membership basis. `ReLA (z)` is excluded from the Quadruped main figures because its T6.5 runs diverged by 40k steps and 35 of 40 stored `best.pt` checkpoints (produced on pre-`22d9b3d` commit `601c1e0`) fell back to step-0 `z_r`. All other 8 quadruped methods have 0 of 40 step-0 fallbacks (see [Appendix A.3](#a3-quadruped-rela-z-divergence-and-step-0-fallback-audit)). View B physical gradients align with task rewards for in-basis methods, but out-of-basis `LoLA (z)` and `CMA-ES (z)` scatter into negative `com_height` gradients while holding the highest returns.

| Method | Backbone | Beats null (cos & $r^2$) | RQ1 confirmed (of 4) | Median $\cos$ at $\rho_{\text{task}}$ | Return retention at $\rho_{\text{task}}$ | Oracle $r^2$ range | Bottom line |
|---|---|---|---|---|---|---|---|
| `Frozen FB (z_r)` | Standard FB | 4 / 4 | 4 / 4 | 0.999 | 1.024 to 1.120 | 0.436 to 0.443 | Inside bounded ANFIS, denoised 4/4 |
| `BLS` | Standard FB | 4 / 4 | 4 / 4 | 0.987 to 0.994 | 0.937 to 0.981 | 0.536 to 0.574 | Confirmed on all 4 tasks |
| `ANFIS (sep-CMA-ES)` | Standard FB | 4 / 4 | 4 / 4 | 0.998 | 0.975 to 1.023 | 0.673 to 0.810 | Self-consistent in fixed basis |
| `Soft FB (z_r)` | Soft FB S2 | 4 / 4 | 0 / 4 | 0.998 | 0.867 to 1.046 | 0.520 to 0.530 | Beats null 4/4, wide CIs (`roll` 0.867) |
| `OpTI-BFM (TS)` | Standard FB | 0 / 4 | 0 / 4 | 0.991 to 0.994 | 0.944 to 1.000 | 0.446 to 0.461 | High cosine, $r^2$ below null p95 |
| `OpTI-BFM (UCB)` | Standard FB | 0 / 4 | 0 / 4 | 0.989 to 0.994 | 0.904 to 0.965 | 0.446 to 0.456 | High cosine, $r^2$ below null p95 |
| `LoLA (z)` | Standard FB | 0 / 4 | 0 / 4 | 0.747 to 0.808 | 0.847 to 0.933 | 0.242 to 0.270 | Fails $r^2$ null 4/4, inconclusive 4/4 |
| `CMA-ES (z)` | Standard FB | 0 / 4 | 0 / 4 | 0.763 to 0.836 | 0.738 to 0.871 | 0.254 to 0.284 | Fails $r^2$ null 4/4, falsified on `jump` |

*`ReLA (z)` is omitted from the summary table and main figures because 35 of 40 quadruped checkpoints are step-0 `z_r` fallbacks after online divergence. Its raw rows remain in Appendix B and C for auditability.*

All metrics use the pre-registered trust-region Ridge solver at $\rho_{\text{task}}$ (median scale-fixed norm of online ANFIS: 105.95 `stand`, 89.25 `jump`, 97.69 `roll`, 107.71 `roll_fast`) evaluated on paired env seeds 25 to 34.

## Finding walkthrough

### RQ1: Offline baselines and ANFIS stay inside bounded ANFIS, stronger direct-$z$ methods fail

**Idea.** On quadruped, $M = \frac{1}{N} B^\top \Phi \in \mathbb{R}^{50 \times 180}$ again has full rank 50 with high condition number (2,687.3 for standard FB and 2,083.3 for Soft FB S2). We project all 9 methods at the shared online ANFIS norm budget $\rho_{\text{task}}$ against 100 random-$z$ null vectors per task. `[pre-registered]`

**What happened.**

- `Frozen FB (z_r)`, `BLS`, and `ANFIS (sep-CMA-ES)` are confirmed on 4 of 4 tasks, beating both the cosine and Pearson $r^2$ 95th percentile of the random-$z$ null on every task. Projection lifts `Frozen FB (z_r)` return on all 4 tasks (retention 1.024 to 1.120).
- `Soft FB (z_r)` clears both cosine (0.998 vs. null 0.524 to 0.577) and $r^2$ (0.179 to 0.200 vs. null 0.082 to 0.124) on 4 of 4 tasks via $B_{\text{soft}}$. It lands in `inconclusive` on all 4 tasks at $\rho_{\text{task}}$ because high env-seed variance pushes paired bootstrap CI lower bounds below the 0.85 cutoff on all 4 tasks (0.707 to 0.844), and `roll` also falls below the 0.90 point-retention cutoff (0.867, vs. 0.917 to 1.046 on the other 3 tasks). At $2\rho_{\text{task}}$, `Soft FB (z_r)` becomes confirmed on 3 of 4 tasks (`stand` 1.001, `jump` 1.019, `roll` 1.036).
- `LoLA (z)` and `CMA-ES (z)` confirm on 0 of 4 tasks and beat the random-$z$ null on 0 of 4 tasks because their Pearson $r^2$ (0.065 to 0.104) falls below the null 95th percentile (0.096 to 0.108) on all 8 cells. `CMA-ES (z)` is falsified on `jump` (retention 0.738), while the other 7 cells land in `inconclusive` rather than `falsified` because quadruped's upright baseline keeps retention between 0.845 and 0.933 even after the direct-$z$ return advantage vanishes.
- `OpTI-BFM (TS)` and `OpTI-BFM (UCB)` retain high cosine (0.989 to 0.994) and return (0.904 to 1.000), yet sit just below the null $r^2$ 95th percentile (0.068 to 0.095 vs. 0.096 to 0.108) at $\rho_{\text{task}}$ before reaching 4 of 4 confirmation at $\alpha = 10^{-5}$ (norm 346 to 437).

**Why / catch.** Two mechanisms explain the shape of the Pareto curves. First, the oracle OLS $r^2$ ceiling onto the 4-sensor basis drops from 0.436 to 0.810 for offline methods and ANFIS down to 0.242 to 0.284 for `LoLA (z)` and `CMA-ES (z)`, confirming that most direct-$z$ reward signal lies outside the 4 physical sensors before regularization acts. Second, increasing $\|\tilde{\theta}\|_2$ improves cosine in 50D $z$-space while driving reward-space $r^2$ toward zero (0.008 to 0.011 at $\alpha = 10^{-5}$), because weak singular directions inflate nullspace reward variance in the 130-dimensional kernel of $M$. `(post-hoc / descriptive)`

![Quadruped RQ1 fidelity-norm Pareto curves vs random-z null](figures/quadruped_rq1_pareto.png)

*Each column is one quadruped task (`stand`, `jump`, `roll`, `roll_fast`). Top row plots median cosine to $z_{\text{base}}$ and bottom row plots median reward-space Pearson $r^2$ against log scale-fixed parameter norm $\|\tilde{\theta}\|_2$ for the 8 valid methods (`ReLA (z)` excluded due to step-0 fallback after divergence). Shaded bands mark the 5th to 95th percentile of 100 random-$z$ null vectors (grey standard FB, orange Soft FB), and vertical dotted lines mark $\rho_{\text{task}}$ and $2\rho_{\text{task}}$. Offline baselines, `ANFIS`, and `OpTI-BFM` stay near $\cos = 1.0$ at low norm, whereas `LoLA (z)` and `CMA-ES (z)` stay far below 0.9 until norms exceed 1,000 and never rise above the random-$z$ $r^2$ band.*

### RQ2A: All 8 significant direct-$z$ gaps over ANFIS are `basis_norm_limit`

**Idea.** Project `LoLA (z)`, `ReLA (z)`, and `CMA-ES (z)` at budget $\rho_{\text{task}}$ into both the fixed quantile basis $\Phi_{\text{quant}}$ and each online ANFIS seed's own learned membership basis $\Phi_{\text{learned}}$, then evaluate paired rollouts on env seeds 25 to 34. Separately compare 50D $z$-cosine against rollout 4-sensor 1D Wasserstein distance across the 10 seeds of `LoLA (z)` and `CMA-ES (z)`. `[pre-registered]`

**What happened.**

- Across the 8 valid `(task, target)` pairs (`LoLA (z)` and `CMA-ES (z)` across all 4 tasks, baseline gaps $+49.5$ to $+106.9$), **all 8 of 8 (100%) significant positive gaps classify as `basis_norm_limit`** in both fixed-quantile and learned-MF bases. (`ReLA (z)` has `no_significant_gap` on all 4 tasks because 35 of 40 checkpoints reverted to step-0 `z_r`.)
- Inside each seed's own learned MF basis at $\rho_{\text{task}}$, projected `CMA-ES (z)` scores below online `ANFIS` on all 4 tasks (recovery $-118.4\%$ to $-53.9\%$). Projected `LoLA (z)` recovers at most $+27.4\%$ on `stand` and $+14.4\%$ on `jump`, and falls below `ANFIS` on `roll` ($-64.8\%$) and `roll_fast` ($-0.5\%$).
- Even at $\alpha = 10^{-5}$ (norm 1,582 to 2,139, 15 to 24 times $\rho_{\text{task}}$), projected `LoLA (z)` and `CMA-ES (z)` still lose 35 to 192 return points relative to unprojected baselines.
- Seed dispersion replicates Walker verbatim. Cross-seed 50D cosine is low (0.509 to 0.636), Spearman correlation between 50D cosine and 4-sensor Wasserstein distance is weak ($-0.380$ to $+0.138$), and matched-return seed pairs stay closer in physical sensors than unmatched pairs on 8 of 8 `(task, method)` cells (for example, `jump` `LoLA (z)` 0.084 vs. 0.120, `roll_fast` `CMA-ES (z)` 0.121 vs. 0.167).

**Why / catch.** Quadruped has 70 DMC physics sensors (`egocentric_state`, IMU, force-torque) against 4 ANFIS sensors. Online `ANFIS (sep-CMA-ES)` is already near optimal inside its bounded-norm 4-sensor subspace, whereas `LoLA (z)` and `CMA-ES (z)` gain 50 to 107 points from proprioceptive directions outside those 4 sensors. `(post-hoc / descriptive)`

### View B: Physical gradients separate in-basis methods but break down on out-of-basis direct-$z$

**Idea.** Standardize $r_{\tilde{\theta}}(s)$ at $\rho_{\text{task}}$ to unit variance on the 10k reference set and plot the 8 valid methods (including `Soft FB (z_r)`, excluding diverged `ReLA (z)`) on each task's two primary DMC reward axes colored by measured $J(z_{\text{base}})$. `[pre-registered]`

**What happened.**

- The 4 offline and ANFIS baselines (`Frozen FB (z_r)`, `BLS`, `ANFIS (sep-CMA-ES)`, `Soft FB (z_r)`), together with high-cosine `OpTI-BFM`, cluster in positive `torso_upright` ($+0.708$ to $+1.177$) and track task physics: on `jump`, `ANFIS` ($+1.301$), `BLS` ($+1.597$), `OpTI-BFM` ($+1.461$ to $+1.514$), and `Soft FB` ($+1.064$) put strong positive weight on `com_height`, and on `roll_fast`, `BLS` ($+0.736$) and `OpTI-BFM` ($+0.722$ to $+0.735$) shift strongly positive on `torso_speed`.
- However, the pre-registered View B alignment check fails across the 8 valid methods pooled ($n = 80$ latents per task). Out-of-basis `LoLA (z)` and `CMA-ES (z)` scatter into negative `com_height` ($-1.740$ to $-0.042$) and lower `torso_upright` ($+0.459$ to $+0.850$) while holding the highest $J(z_{\text{base}})$, producing negative pooled seed-level Spearman correlations with $J(z_{\text{base}})$ on `jump` (`com_height` $-0.183$, `torso_upright` $-0.393$), `roll` (`torso_speed` $-0.186$, `torso_upright` $-0.456$), and `roll_fast` (`torso_speed` $-0.232$, `torso_upright` $-0.347$). Restricting to the 4 null-beating offline and ANFIS baselines (`Frozen FB (z_r)`, `BLS`, `ANFIS (sep-CMA-ES)`, `Soft FB (z_r)`, $n = 40$ per task) flips `jump` `com_height` positive ($+0.343$), while `roll` and `roll_fast` stay flat ($-0.004$, $+0.049$) because `Soft FB (z_r)` carries positive `torso_speed` gradients on a weaker backbone. `(post-hoc / descriptive)`

**Why / catch.** View B gradients are computed from the $\rho_{\text{task}}$-projected reward $r_{\tilde{\theta}}(s)$. When a method fails RQ1 ($r^2$ below random-$z$ null), its projected 4-sensor gradient is a poor proxy for its true policy reward and should not be read as a physical explanation of its return advantage. `(post-hoc / descriptive)`

![Quadruped View B shared physical gradient plane](figures/quadruped_view_b.png)

*Each panel is one quadruped task (`stand` and `jump` plot `com_height` against `torso_upright`, and `roll` and `roll_fast` plot `torso_speed` against `torso_upright`). Axes show unit-variance expected physical gradients $\bar{g}_d(\tilde{\theta})$ at $\rho_{\text{task}}$, and color encodes measured $J(z_{\text{base}})$. In-basis methods cluster in the positive reward quadrant, while high-return `LoLA (z)` diamonds and `CMA-ES (z)` inverted triangles scatter into negative `com_height` and low `torso_upright` because their latents sit outside the 4-sensor basis.*

## Concrete examples

| Case | Measured numbers | What it shows |
|---|---|---|
| `Frozen FB (z_r)` across all 4 tasks | $\cos = 0.999$, retention 1.024 to 1.120 (`roll` 668.3 to 748.8) | Bounded 4-sensor projection confirms and denoises zero-shot FB latents |
| `ReLA (z)` divergence (excluded from main figures) | 35 of 40 T6.5 checkpoints at `selected_step = 0` ($\cos(z, z_r) = 1.000$), and scratch-critic pilot on `jump` collapses 648.7 to 285.1 while predicted $Q$ stays $+18.3$ | Off-policy TD3 gradient into $z$ exploits critic blind spots in 12D quadruped, so stored `best.pt` reverted to step-0 `z_r` |
| `CMA-ES (z)` on `jump` | $\cos = 0.763$, $r^2 = 0.104 < \text{null } 0.107$, $J: 687.9 \to 507.8$ (learned MF 503.2) | Direct-$z$ jump gain (+105.5 over ANFIS) disappears completely inside bounded-norm 4-sensor ANFIS |
| `LoLA (z)` View B on `jump` | $J_{\text{base}} = 689.3$ (highest), projected $\bar{g}_{\text{com\_height}} = -1.296$ | Out-of-basis latents produce unfaithful View B gradients when forced through a 4-sensor projection |

## What this report does not prove

- **Expanded sensor bases or rollout-state distillation.** Task 2.1 proves that the **4-sensor** bounded-norm ANFIS basis (`torso_upright`, `com_height`, `torso_vel_x`, `torso_speed`) cannot represent direct-$z$ gains on quadruped (just as on Walker). It does not test whether adding joint, IMU, or contact sensors closes the gap.
- **Discrete or navigation domains (`point_mass_maze`) and OOD dynamics.** Only clean continuous-control locomotion domains (`walker` in Stage A, `quadruped` here) are covered.
- **Causal rule transplant and View A return surfaces.** RQ2B (falsified 0/4 on Walker) and View A geodesic grids were skipped by pre-registration.

---

## Appendix A: Setup, implementation details, and disclosed deviations

### A.1 Physical tasks, mapping matrices, and scale-fixed budgets

All 9 methods share one fixed-membership first-order Takagi-Sugeno ANFIS basis $\Phi_{\text{quant}}(s) \in \mathbb{R}^{180}$ over the 4 quadruped sensors (`torso_upright`, `com_height`, `torso_vel_x`, `torso_speed`) with `term_counts = (2, 3, 3, 2)` ($K = 36$ rules, 5 terms per rule, `t_norm = product`, `temperature = 2.0`, `normalize_inputs = True`). Gaussian memberships are quantile-initialized on 10,000 RND transitions sampled from `/home/sam/zsrl-datasets/quadruped/rnd/dataset.npz` (`dataset_transitions = 100000`, `seed = 42`, `discount = 0.98`). Reference integrity checks passed (`n_states = 10000`, all finite, `backward_min_row_norm = 7.0711`, `backward_soft_min_row_norm = 7.0711`).

Mapping matrix $M = \frac{1}{N} B^\top \Phi_{\text{quant}} \in \mathbb{R}^{50 \times 180}$ spectra:
- Standard FB: rank 50, $\sigma_{\max} = 0.2979$, $\sigma_{50} = 1.11 \times 10^{-4}$, condition number 2,687.3, $\|\mathbb{E}[B]\|_2 = 1.369$.
- Soft FB S2: rank 50, $\sigma_{\max} = 0.2505$, $\sigma_{50} = 1.20 \times 10^{-4}$, condition number 2,083.3, $\|\mathbb{E}[B_{\text{soft}}]\|_2 = 1.148$.

Scale-fixed online ANFIS norm budgets $\rho_{\text{task}}$ (median across 10 T6.5 checkpoints per task):

| Task | Median $\rho_{\text{task}}$ | Min norm | Max norm | Median stored-latent $\cos$ |
|---|---:|---:|---:|---:|
| `stand` | 105.95 | 73.97 | 176.17 | 0.9950 |
| `jump` | 89.25 | 70.08 | 162.64 | 0.9969 |
| `roll` | 97.69 | 58.19 | 145.03 | 0.9967 |
| `roll_fast` | 107.71 | 82.77 | 147.73 | 0.9959 |

### A.2 Disclosed deviations from `task-2-1-plan.md`

1. **Retention statistic (inherited from Stage A):** Paired return retention is computed as the ratio of paired env-seed means with 10,000-draw bootstrap over the 10 env seeds (`25..34`), averaging the 10 latent seeds per env seed first, matching `stage-a-report.md` verbatim.
2. **RQ1 inconclusive vs. falsified threshold (inherited from Stage A):** Under `solvers.rq1_verdict`, a cell is `falsified` only when median cosine is at or below null p95 or median retention is below 0.75. Cells whose cosine exceeds null p95 and retention exceeds 0.75, but whose Pearson $r^2$ falls below null p95 (all 4 `LoLA (z)` tasks and 3 `CMA-ES (z)` tasks), are labeled `inconclusive` in `rq1_summary.csv` and fail `beats_null` (0/4) in `verdicts.json`.
3. **Baseline return means on env seeds 25 to 34 vs. Appendix A of plan:** Plan Appendix A quoted 20-seed means (`25..44`) from `stability_per_task.csv`. All Task 2.1 paired metrics use the pre-registered 10 paired env seeds (`25..34`), matching Stage A.
4. **Exclusion of `ReLA (z)` from main figures:** `quadruped_rq1_pareto.png` and `quadruped_view_b.png` were regenerated with `--exclude-plot-methods "ReLA (z)"` (commit `093a11b` on `feat/plot-exclude-methods`) so step-0 `z_r` fallbacks are not plotted as online-adapted policies. All 9 methods remain intact in raw CSV/JSON artifacts and Appendix B/C tables.

### A.3 Quadruped `ReLA (z)` divergence and step-0 fallback audit

An audit of `configs/latent-z-stability/manifests/` confirmed that all 5 remaining online quadruped methods (`ANFIS (sep-CMA-ES)`, `LoLA (z)`, `CMA-ES (z)`, `OpTI-BFM (TS)`, `OpTI-BFM (UCB)`) have **0 of 40** `selected_step = 0` checkpoints. By contrast, Quadruped `ReLA (z)` ran on DiCOS commit `601c1e0` (before commit `22d9b3d` excluded step 0 from `<task>_best.pt` selection) and collapsed by 40k steps (`ft1020` `table6.csv`: step 0 returns `874.9 / 610.1 / 782.5 / 534.6` dropped to `485.0 / 260.2 / 285.4 / 260.4` at 40k), causing **35 of 40** `best.pt` checkpoints (`stand` 10/10, `jump` 9/10, `roll` 7/10, `roll_fast` 9/10) to store step-0 `z_r` (`cos(z, z_r) = 1.000000`, `||z - z_r|| = 2.13e-7`). A 1-seed (`ft1000`, 120k env steps) diagnostic pilot on `quadruped/jump` (step-0 IQM 642.0) confirmed that collapse persists across all three remedies: residual critic with `utd = 1` and 20k actor warmup (`633.9 -> 517.4 -> 295.1`), residual critic with `utd = 4` and `actor_lr = 3e-5` (`462.8 -> 241.7 -> 266.8`), and a 1024-wide scratch critic removing frozen `q_base` entirely (`648.7 -> 381.0 -> 285.1`, while critic-predicted $Q$ remained $+18.1$ to $+18.3$). This points to off-policy TD3 critic exploitation in 78D-state / 12D-action quadruped rather than a frozen-critic offset.

## Appendix B: Pre-registered diagnostic tables

### B.1 RQ1 full table at shared norm budget $\rho_{\text{task}}$ `[pre-registered]`

Null 95th percentile thresholds at $\rho_{\text{task}}$ (100 random vectors per task):
- `stand`: standard $\cos = 0.536$, $r^2 = 0.101$; soft $\cos = 0.524$, $r^2 = 0.082$.
- `jump`: standard $\cos = 0.519$, $r^2 = 0.107$; soft $\cos = 0.544$, $r^2 = 0.124$.
- `roll`: standard $\cos = 0.555$, $r^2 = 0.108$; soft $\cos = 0.540$, $r^2 = 0.091$.
- `roll_fast`: standard $\cos = 0.528$, $r^2 = 0.096$; soft $\cos = 0.577$, $r^2 = 0.114$.

<details markdown="1">
<summary>Full 36-row RQ1 table at $\rho_{\text{task}}$ (4 tasks times 9 methods)</summary>

| Task | Method | Median $\cos$ | Median $r^2$ | Oracle $r^2$ | $J_{\text{base}}$ | $J_{\text{proj}}$ | Retention [95% CI] | Verdict |
|---|---|---:|---:|---:|---:|---:|---|---|
| `stand` | `Frozen FB (z_r)` | 0.999 | 0.158 | 0.436 | 701.8 | 771.2 | 1.099 [0.996, 1.219] | confirmed |
| `stand` | `BLS` | 0.994 | 0.118 | 0.536 | 814.8 | 791.2 | 0.971 [0.915, 1.031] | confirmed |
| `stand` | `LoLA (z)` | 0.808 | 0.083 | 0.270 | 884.7 | 825.4 | 0.933 [0.892, 0.969] | inconclusive |
| `stand` | `ReLA (z)` | 0.999 | 0.172 | 0.448 | 790.4 | 734.3 | 0.929 [0.738, 1.101] | inconclusive |
| `stand` | `CMA-ES (z)` | 0.792 | 0.073 | 0.254 | 863.9 | 730.0 | 0.845 [0.789, 0.909] | inconclusive |
| `stand` | `OpTI-BFM (TS)` | 0.991 | 0.091 | 0.446 | 799.4 | 799.7 | 1.000 [0.950, 1.057] | inconclusive |
| `stand` | `OpTI-BFM (UCB)` | 0.991 | 0.093 | 0.446 | 851.2 | 816.3 | 0.959 [0.931, 0.989] | inconclusive |
| `stand` | `ANFIS (sep-CMA-ES)` | 0.998 | 0.540 | 0.810 | 813.5 | 822.0 | 1.010 [0.964, 1.065] | confirmed |
| `stand` | `Soft FB (z_r)` | 0.998 | 0.188 | 0.520 | 611.8 | 561.3 | 0.917 [0.788, 1.048] | inconclusive |
| `jump` | `Frozen FB (z_r)` | 0.999 | 0.167 | 0.443 | 527.0 | 570.6 | 1.083 [1.021, 1.156] | confirmed |
| `jump` | `BLS` | 0.987 | 0.133 | 0.574 | 648.9 | 607.9 | 0.937 [0.886, 0.993] | confirmed |
| `jump` | `LoLA (z)` | 0.747 | 0.086 | 0.250 | 689.3 | 583.6 | 0.847 [0.810, 0.884] | inconclusive |
| `jump` | `ReLA (z)` | 0.999 | 0.195 | 0.454 | 589.5 | 547.4 | 0.929 [0.772, 1.099] | inconclusive |
| `jump` | `CMA-ES (z)` | 0.763 | 0.104 | 0.279 | 687.9 | 507.8 | 0.738 [0.694, 0.785] | falsified |
| `jump` | `OpTI-BFM (TS)` | 0.991 | 0.094 | 0.461 | 566.9 | 564.9 | 0.997 [0.945, 1.049] | inconclusive |
| `jump` | `OpTI-BFM (UCB)` | 0.989 | 0.095 | 0.456 | 599.0 | 572.4 | 0.956 [0.895, 1.015] | inconclusive |
| `jump` | `ANFIS (sep-CMA-ES)` | 0.998 | 0.377 | 0.673 | 582.4 | 591.9 | 1.016 [0.966, 1.070] | confirmed |
| `jump` | `Soft FB (z_r)` | 0.998 | 0.198 | 0.530 | 415.5 | 434.6 | 1.046 [0.844, 1.327] | inconclusive |
| `roll` | `Frozen FB (z_r)` | 0.999 | 0.168 | 0.437 | 668.3 | 748.8 | 1.120 [1.029, 1.267] | confirmed |
| `roll` | `BLS` | 0.994 | 0.127 | 0.536 | 792.0 | 774.8 | 0.978 [0.938, 1.016] | confirmed |
| `roll` | `LoLA (z)` | 0.749 | 0.076 | 0.242 | 885.5 | 756.9 | 0.855 [0.779, 0.925] | inconclusive |
| `roll` | `ReLA (z)` | 0.999 | 0.186 | 0.449 | 660.6 | 761.9 | 1.153 [1.001, 1.402] | confirmed |
| `roll` | `CMA-ES (z)` | 0.818 | 0.065 | 0.284 | 856.7 | 739.2 | 0.863 [0.795, 0.926] | inconclusive |
| `roll` | `OpTI-BFM (TS)` | 0.993 | 0.085 | 0.452 | 733.6 | 733.8 | 1.000 [0.953, 1.049] | inconclusive |
| `roll` | `OpTI-BFM (UCB)` | 0.992 | 0.086 | 0.453 | 784.2 | 756.7 | 0.965 [0.931, 1.011] | inconclusive |
| `roll` | `ANFIS (sep-CMA-ES)` | 0.998 | 0.571 | 0.787 | 793.0 | 773.6 | 0.975 [0.926, 1.024] | confirmed |
| `roll` | `Soft FB (z_r)` | 0.998 | 0.200 | 0.522 | 568.4 | 492.9 | 0.867 [0.707, 1.012] | inconclusive |
| `roll_fast` | `Frozen FB (z_r)` | 0.999 | 0.152 | 0.441 | 412.5 | 422.2 | 1.024 [0.952, 1.102] | confirmed |
| `roll_fast` | `BLS` | 0.991 | 0.123 | 0.546 | 472.0 | 463.0 | 0.981 [0.903, 1.053] | confirmed |
| `roll_fast` | `LoLA (z)` | 0.758 | 0.069 | 0.242 | 532.4 | 470.6 | 0.884 [0.831, 0.937] | inconclusive |
| `roll_fast` | `ReLA (z)` | 0.999 | 0.163 | 0.451 | 418.8 | 443.3 | 1.058 [0.917, 1.216] | confirmed |
| `roll_fast` | `CMA-ES (z)` | 0.836 | 0.069 | 0.277 | 543.3 | 473.2 | 0.871 [0.838, 0.910] | inconclusive |
| `roll_fast` | `OpTI-BFM (TS)` | 0.994 | 0.068 | 0.450 | 439.0 | 414.3 | 0.944 [0.889, 0.996] | inconclusive |
| `roll_fast` | `OpTI-BFM (UCB)` | 0.994 | 0.068 | 0.449 | 453.6 | 410.2 | 0.904 [0.869, 0.945] | inconclusive |
| `roll_fast` | `ANFIS (sep-CMA-ES)` | 0.998 | 0.579 | 0.794 | 482.9 | 494.2 | 1.023 [0.987, 1.064] | confirmed |
| `roll_fast` | `Soft FB (z_r)` | 0.998 | 0.179 | 0.525 | 322.6 | 297.3 | 0.921 [0.775, 1.040] | inconclusive |

</details>

### B.2 Relaxed budgets ($2\rho_{\text{task}}$ and $\alpha = 10^{-5}$) for direct-$z$ and Soft FB `[pre-registered]`

| Task | Method | $2\rho_{\text{task}}$ $\cos$ / $r^2$ / Ret. | $\alpha = 10^{-5}$ norm / $\cos$ / $r^2$ / Ret. |
|---|---|---|---|
| `stand` | `LoLA (z)` | 0.835 / 0.053 / 0.935 | 1,767 / 0.943 / 0.010 / 0.848 |
| `stand` | `CMA-ES (z)` | 0.816 / 0.045 / 0.904 | 2,001 / 0.936 / 0.008 / 0.823 |
| `stand` | `Soft FB (z_r)` | 0.999 / 0.103 / 1.001 (confirmed) | 262 / 0.999 / 0.077 / 0.916 |
| `jump` | `LoLA (z)` | 0.769 / 0.047 / 0.865 | 2,139 / 0.922 / 0.008 / 0.887 |
| `jump` | `CMA-ES (z)` | 0.794 / 0.056 / 0.820 | 1,946 / 0.921 / 0.011 / 0.871 |
| `jump` | `Soft FB (z_r)` | 0.999 / 0.116 / 1.019 (confirmed) | 267 / 0.999 / 0.074 / 1.094 (confirmed) |
| `roll` | `LoLA (z)` | 0.775 / 0.042 / 0.870 | 2,064 / 0.914 / 0.009 / 0.783 |
| `roll` | `CMA-ES (z)` | 0.841 / 0.039 / 0.880 | 1,582 / 0.946 / 0.008 / 0.837 |
| `roll` | `Soft FB (z_r)` | 0.999 / 0.113 / 1.036 (confirmed) | 260 / 0.999 / 0.079 / 0.983 (confirmed) |
| `roll_fast` | `LoLA (z)` | 0.787 / 0.039 / 0.883 | 2,017 / 0.929 / 0.009 / 0.935 |
| `roll_fast` | `CMA-ES (z)` | 0.853 / 0.038 / 0.879 | 1,668 / 0.932 / 0.010 / 0.869 |
| `roll_fast` | `Soft FB (z_r)` | 0.999 / 0.101 / 0.998 | 260 / 0.999 / 0.082 / 1.002 (confirmed) |

### B.3 RQ2A reachability in fixed quantile and learned-MF bases `[pre-registered]`

| Task | Target | $J_{\text{ANFIS}}$ | $J_{\text{target}}$ | Gap [95% CI] | $J_{\text{proj}}$ (fixed) | $J_{\text{proj}}$ (learned MF) | Learned-MF recovery | Verdict |
|---|---|---:|---:|---|---:|---:|---:|---|
| `stand` | `LoLA (z)` | 813.5 | 884.7 | +71.1 [+19.5, +127.6] | 825.4 | 833.1 | +27.4% | `basis_norm_limit` |
| `stand` | `CMA-ES (z)` | 813.5 | 863.9 | +50.4 [+10.6, +89.0] | 730.0 | 753.9 | $-118.4\%$ | `basis_norm_limit` |
| `stand` | `ReLA (z)` | 813.5 | 790.4 | $-23.1$ [$-93.9$, +47.6] | 734.3 | 751.0 | n/a | `no_significant_gap` |
| `jump` | `LoLA (z)` | 582.4 | 689.3 | +106.9 [+76.6, +137.3] | 583.6 | 597.8 | +14.4% | `basis_norm_limit` |
| `jump` | `CMA-ES (z)` | 582.4 | 687.9 | +105.5 [+68.9, +144.5] | 507.8 | 503.2 | $-75.1\%$ | `basis_norm_limit` |
| `jump` | `ReLA (z)` | 582.4 | 589.5 | +7.1 [$-49.7$, +65.7] | 547.4 | 586.5 | n/a | `no_significant_gap` |
| `roll` | `LoLA (z)` | 793.0 | 885.5 | +92.6 [+59.5, +129.3] | 756.9 | 733.0 | $-64.8\%$ | `basis_norm_limit` |
| `roll` | `CMA-ES (z)` | 793.0 | 856.7 | +63.8 [+8.2, +111.2] | 739.2 | 752.0 | $-64.3\%$ | `basis_norm_limit` |
| `roll` | `ReLA (z)` | 793.0 | 660.6 | $-132.4$ [$-253.7$, $-18.0$] | 761.9 | 646.8 | n/a | `no_significant_gap` |
| `roll_fast` | `LoLA (z)` | 482.9 | 532.4 | +49.5 [+25.9, +74.1] | 470.6 | 482.7 | $-0.5\%$ | `basis_norm_limit` |
| `roll_fast` | `CMA-ES (z)` | 482.9 | 543.3 | +60.3 [+38.9, +82.3] | 473.2 | 450.4 | $-53.9\%$ | `basis_norm_limit` |
| `roll_fast` | `ReLA (z)` | 482.9 | 418.8 | $-64.1$ [$-129.9$, +5.0] | 443.3 | 421.6 | n/a | `no_significant_gap` |

## Appendix C: Seed dispersion and View B gradient tables

### C.1 RQ2A seed dispersion (50D cosine vs. rollout 4-sensor 1D Wasserstein distance) `[pre-registered]`

| Task | Method | Mean $\cos$ | Spearman ($\cos$ vs. W1) | W1 (matched return) | W1 (unmatched return) |
|---|---|---:|---:|---:|---:|
| `stand` | `LoLA (z)` | 0.549 | $-0.248$ | 0.087 | 0.122 |
| `stand` | `CMA-ES (z)` | 0.596 | +0.047 | 0.129 | 0.148 |
| `jump` | `LoLA (z)` | 0.509 | +0.111 | 0.084 | 0.120 |
| `jump` | `CMA-ES (z)` | 0.530 | $-0.048$ | 0.114 | 0.156 |
| `roll` | `LoLA (z)` | 0.540 | +0.138 | 0.082 | 0.104 |
| `roll` | `CMA-ES (z)` | 0.636 | $-0.177$ | 0.136 | 0.159 |
| `roll_fast` | `LoLA (z)` | 0.523 | $-0.216$ | 0.120 | 0.132 |
| `roll_fast` | `CMA-ES (z)` | 0.619 | $-0.380$ | 0.121 | 0.167 |

`Frozen FB (z_r)` has mean cross-seed cosine 0.997 across all 4 tasks (`sigma_z > 0` across reference seeds, rollout dispersion not measured by protocol).

### C.2 View B mean standardized physical gradients `(post-hoc / descriptive)`

<details markdown="1">
<summary>Full 36-row View B mean gradient table (4 tasks times 9 methods)</summary>

| Task | Method | $\bar{g}_{\text{torso\_upright}}$ | $\bar{g}_{\text{com\_height}}$ | $\bar{g}_{\text{torso\_vel\_x}}$ | $\bar{g}_{\text{torso\_speed}}$ | $J_{\text{base}}$ |
|---|---|---:|---:|---:|---:|---:|
| `stand` | `Frozen FB (z_r)` | 0.981 | $-0.003$ | $-0.010$ | 0.139 | 701.8 |
| `stand` | `BLS` | 0.890 | 0.113 | 0.179 | 0.285 | 814.8 |
| `stand` | `Soft FB (z_r)` | 1.062 | 0.386 | $-0.048$ | 0.219 | 611.8 |
| `stand` | `ANFIS (sep-CMA-ES)` | 1.001 | $-0.614$ | $-0.224$ | 0.271 | 813.5 |
| `stand` | `OpTI-BFM (TS)` | 1.173 | 1.269 | 0.200 | 0.552 | 799.4 |
| `stand` | `OpTI-BFM (UCB)` | 1.177 | 1.267 | 0.191 | 0.543 | 851.2 |
| `stand` | `ReLA (z)` | 1.035 | $-1.005$ | 0.039 | 0.145 | 790.4 |
| `stand` | `CMA-ES (z)` | 0.850 | $-0.413$ | 0.033 | 0.221 | 863.9 |
| `stand` | `LoLA (z)` | 0.755 | $-1.014$ | $-0.084$ | 0.081 | 884.7 |
| `jump` | `Frozen FB (z_r)` | 1.004 | 0.649 | 0.021 | 0.105 | 527.0 |
| `jump` | `BLS` | 0.972 | 1.597 | 0.061 | 0.262 | 648.9 |
| `jump` | `Soft FB (z_r)` | 1.071 | 1.064 | $-0.016$ | 0.185 | 415.5 |
| `jump` | `ANFIS (sep-CMA-ES)` | 0.708 | 1.301 | 0.043 | 0.108 | 582.4 |
| `jump` | `OpTI-BFM (TS)` | 1.020 | 1.461 | 0.222 | 0.565 | 566.9 |
| `jump` | `OpTI-BFM (UCB)` | 1.046 | 1.514 | 0.196 | 0.571 | 599.0 |
| `jump` | `ReLA (z)` | 1.026 | $-0.352$ | 0.097 | 0.092 | 589.5 |
| `jump` | `CMA-ES (z)` | 0.459 | $-0.042$ | 0.159 | $-0.057$ | 687.9 |
| `jump` | `LoLA (z)` | 0.581 | $-1.296$ | 0.063 | $-0.129$ | 689.3 |
| `roll` | `Frozen FB (z_r)` | 1.005 | $-0.012$ | 0.002 | 0.143 | 668.3 |
| `roll` | `BLS` | 0.912 | 0.095 | 0.178 | 0.292 | 792.0 |
| `roll` | `Soft FB (z_r)` | 1.099 | 0.385 | $-0.028$ | 0.226 | 568.4 |
| `roll` | `ANFIS (sep-CMA-ES)` | 0.966 | 0.358 | $-0.004$ | 0.163 | 793.0 |
| `roll` | `OpTI-BFM (TS)` | 1.132 | 0.858 | 0.254 | 0.675 | 733.6 |
| `roll` | `OpTI-BFM (UCB)` | 1.174 | 0.889 | 0.265 | 0.652 | 784.2 |
| `roll` | `ReLA (z)` | 0.737 | $-1.025$ | 0.074 | 0.304 | 660.6 |
| `roll` | `CMA-ES (z)` | 0.569 | $-1.740$ | 0.040 | 0.074 | 856.7 |
| `roll` | `LoLA (z)` | 0.601 | $-1.560$ | $-0.005$ | 0.168 | 885.5 |
| `roll_fast` | `Frozen FB (z_r)` | 0.953 | 0.003 | 0.011 | 0.299 | 412.5 |
| `roll_fast` | `BLS` | 0.793 | 0.195 | 0.118 | 0.736 | 472.0 |
| `roll_fast` | `Soft FB (z_r)` | 1.013 | 0.339 | $-0.029$ | 0.385 | 322.6 |
| `roll_fast` | `ANFIS (sep-CMA-ES)` | 1.088 | 0.212 | 0.011 | 0.156 | 482.9 |
| `roll_fast` | `OpTI-BFM (TS)` | 0.957 | 0.600 | 0.306 | 0.735 | 439.0 |
| `roll_fast` | `OpTI-BFM (UCB)` | 0.962 | 0.549 | 0.300 | 0.722 | 453.6 |
| `roll_fast` | `ReLA (z)` | 0.886 | $-1.065$ | 0.044 | 0.328 | 418.8 |
| `roll_fast` | `CMA-ES (z)` | 0.728 | $-0.465$ | 0.115 | 0.221 | 543.3 |
| `roll_fast` | `LoLA (z)` | 0.729 | $-1.467$ | 0.042 | 0.139 | 532.4 |

</details>

## Appendix D: Delivery checklist, provenance, and reproducibility

| Sub-task / delivery | Status | Where |
|---|---|---|
| RQ1 bounded-norm projection + 100-vector random-$z$ null | Complete | `artifacts/posthoc-anfis-projection/quadruped/rq1_summary.csv`, `rq1_rollouts.csv`, `linear_probe.csv`, `null_linear.csv`, `verdicts.json`, `figures/quadruped_rq1_pareto.png` |
| RQ2A fixed-MF and learned-MF reachability + 4-sensor Wasserstein dispersion | Complete | `artifacts/posthoc-anfis-projection/quadruped/rq2a_reach.csv`, `rq2a_learned_rollouts.csv`, `rq2a_dispersion.csv`, `rq2a_dispersion_summary.csv`, `verdicts_rq2.json` |
| View B standardized physical gradient plane | Complete | `artifacts/posthoc-anfis-projection/quadruped/view_b_gradients.csv`, `figures/quadruped_view_b.png` |
| RQ2B rule transplant and View A return grids | Skipped (by plan) | Recorded as `skipped` / 0 episodes in `verdicts.json`, `verdicts_rq2.json`, and `manifest.json` |

### Run status

| Stage / arm | Finished | Running | Missing | Expected |
|---|---:|---:|---:|---:|
| `linear` (`linear_probe.csv` rows) | 5,760 | 0 | 0 | 5,760 |
| `linear` (`null_linear.csv` rows) | 6,400 | 0 | 0 | 6,400 |
| `rq1` rollouts (episodes) | 10,800 | 0 | 0 | 10,800 |
| `rq2a` learned-MF rollouts (episodes) | 1,200 | 0 | 0 | 1,200 |
| `rq2a` dispersion rollouts (episodes) | 800 | 0 | 0 | 800 |
| `plots` figures | 2 | 0 | 0 | 2 |

**Provenance.**
- Host and GPU: `idlab1` GPU0 (RTX 5090), commit `408f88407f747af38fe1cddf44e9a8cc3d3af279` (`git_dirty = false`).
- Standard FB checkpoint: `artifacts/runs/fb/quadruped-T6.5-zsrl-155/checkpoints/220000.pt` (sha256 `968d13de2c8920dd013cf4c8b02d6a99ceb19ff51a614ed46a21c40b39bddb6e`).
- Soft FB S2 checkpoint: `artifacts/runs/soft_fb/quadruped-softfb-min-b512-s3/checkpoints/300000.pt` (sha256 `8afc04d8ec761ea3441ab024714a5155233df068a267299aa8bbd245ed7351df`).
- RND dataset: `/home/sam/zsrl-datasets/quadruped/rnd/dataset.npz`.
- Input latents: `artifacts/latent-z-stability/stage_a_s2_merged/latents.npz` (`Z__quadruped`, 360 latents).
- Artifact directory: `artifacts/posthoc-anfis-projection/quadruped/` (`manifest.json`, `verdicts.json`, `verdicts_rq2.json`).

**Exact commands to regenerate:**

```bash
cd /mnt/train-data-1-hdd/sam/zero-shot-rl/.worktrees/posthoc-anfis-projection
MUJOCO_GL=egl uv run python -m zero_shot_rl.analysis.posthoc_anfis_projection.run_stage_a \
  --stage linear --domain quadruped --skip-rq2b --skip-view-a --resume --device cuda:0
MUJOCO_GL=egl uv run python -m zero_shot_rl.analysis.posthoc_anfis_projection.run_stage_a \
  --stage all --domain quadruped --skip-rq2b --skip-view-a --resume --device cuda:0
```
