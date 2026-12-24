# Results: Post-Hoc ANFIS Projection, Policy-Gap Attribution, and Return Landscapes (Stage A)

- **Author:** Chih-Chung, Chang
- **Date:** 2026-12-16 (updated 2026-12-21 for per-task tuned BLS and Soft FB S2, and 2026-12-24 for $z_r$-initialized OpTI-BFM)
- **Plan:** [stage-a-plan.md](stage-a-plan.md)
- **Commit:** `174fa93` on `feat/posthoc-anfis-projection` (resume fix `e764563`, S2 refresh in `stage-a-s2`, OpTI-BFM `init=z_r` refresh at `8bb4f95` in `stage-a-optibfm`)
- **Scope:** Walker clean (`stand`, `walk`, `run`, `flip`), 9 methods, 10 latent seeds per method (360 latents total), zero baseline retraining, pure inference on `idlab1` GPU0.
- **Provenance and reproducibility:** see [Appendix D](#appendix-d-delivery-checklist-provenance-and-reproducibility) for checkpoint hashes, artifact paths, and exact commands.

## Summary

**Core question.** Can existing frozen FB and Soft FB latents be projected post-hoc onto a bounded-norm 4-sensor ANFIS basis, with zero retraining, to explain why policies differ in return and seed stability, verify those explanations via top-$k$ rule transplant, and plot 2D return landscapes?

**Verdict.** **Conditional yes on offline baselines, clear no on direct-$z$ online optimizers, and Stage B stays closed.** Post-hoc projection beats the random-$z$ null on 4/4 tasks for `Frozen FB (z_r)`, `ANFIS (sep-CMA-ES)`, `BLS` (confirmed on `stand` 1.02, `walk` 1.19, `run` 1.39, and inconclusive on `flip` 0.89), `Soft FB (z_r)` (confirmed on `walk` 1.07, `run` 1.00, and inconclusive on `stand` 0.92, `flip` 0.86), and both $z_r$-initialized `OpTI-BFM` variants within the online ANFIS norm budget $\rho_{\text{task}}$. Re-running `OpTI-BFM` with `init: z_r, lam: 1000.0` upgrades both variants to `confirmed` on `stand` (1.01 TS, 0.97 UCB) and clears the `flip` $r^2$ null, but flips both from `confirmed` to `falsified` on `walk` (retention 0.73 TS, 0.71 UCB) because their improved `walk` latents ($J_{\text{base}} = 453.5 / 442.7$) hit the same fixed-basis ceiling as direct-$z$ optimizers. Direct-$z$ optimizers (`LoLA (z)`, `ReLA (z)`, `CMA-ES (z)`) fail projection and lose 34 to 58 percent of their return on locomotion and flip tasks. That failure directly answers why online ANFIS trails direct-$z$ methods: **10 of 10 significant gaps are `basis_norm_limit`**, even inside each seed own learned membership basis. Top-$k$ rule transplant fails on all 4 tasks (0 of 4 passing), so Stage B does not proceed.

| Method | Backbone | RQ1 confirmed (of 4) | Median $\cos$ at $\rho_{\text{task}}$ | Return retention at $\rho_{\text{task}}$ | Oracle $r^2$ range | Bottom line |
|---|---|---|---|---|---|---|
| `Frozen FB (z_r)` | Standard FB | 4 / 4 | 0.997 to 0.999 | 0.93 to 1.03 | 0.50 to 0.65 | Fully inside bounded ANFIS |
| `Soft FB (z_r)` | Soft FB S2 | 2 / 4 | 0.999 | 0.86 to 1.07 | 0.67 to 0.69 | Beats null 4/4 via $B_{\text{soft}}$ |
| `ANFIS (sep-CMA-ES)` | Standard FB | 4 / 4 | 0.997 to 0.999 | 0.97 to 1.03 | 0.73 to 0.76 | Self-consistent in fixed basis |
| `BLS` | Standard FB | 3 / 4 | 0.993 to 0.996 | 0.89 to 1.39 | 0.57 to 0.68 | Beats null 4/4; denoised on `walk`, `run` |
| `OpTI-BFM (TS)` | Standard FB | 2 / 4 | 0.903 to 0.984 | 0.73 to 1.08 | 0.41 to 0.59 | Beats null 4/4; falsified on `walk` |
| `OpTI-BFM (UCB)` | Standard FB | 1 / 4 | 0.901 to 0.977 | 0.71 to 0.97 | 0.40 to 0.58 | Beats null 4/4; falsified on `walk` |
| `LoLA (z)` | Standard FB | 0 / 4 | 0.659 to 0.804 | 0.53 to 0.84 | 0.31 to 0.40 | Falsified on 3 of 4 tasks |
| `ReLA (z)` | Standard FB | 0 / 4 | 0.512 to 0.731 | 0.43 to 0.85 | 0.24 to 0.42 | Below random-$z$ null on `walk`, `run` |
| `CMA-ES (z)` | Standard FB | 0 / 4 | 0.766 to 0.821 | 0.52 to 0.68 | 0.28 to 0.40 | Falsified on all 4 tasks |

All metrics use the pre-registered trust-region Ridge solver at $\rho_{\text{task}}$ (median scale-fixed norm of online ANFIS: 91.1 `stand`, 81.2 `walk`, 141.9 `run`, 113.5 `flip`) evaluated on paired env seeds 25 to 34.

## Finding Walkthrough

### RQ1: Offline latents live inside bounded ANFIS, direct-$z$ latents do not

**Idea.** Because $M = \frac{1}{N} B^\top \Phi \in \mathbb{R}^{50 \times 180}$ has full rank 50 (condition number 2,227), unconstrained projection fits even random noise. We test every method at the shared scale-fixed norm budget $\rho_{\text{task}}$ against 100 random-$z$ null vectors per task. `[pre-registered]`

**What happened.**

- Offline methods (`Frozen FB (z_r)`, `Soft FB (z_r)`, `BLS`) and `ANFIS (sep-CMA-ES)` clear the 95th percentile of the random-$z$ null on 4/4 tasks, with cosine 0.993 to 0.999 and return retention 0.86 to 1.39. `BLS` is confirmed on `stand` (1.02), `walk` (1.19), and `run` (1.39), and inconclusive on `flip` (0.89). `Soft FB (z_r)` is confirmed on `walk` (1.07) and `run` (1.00), and inconclusive on `stand` (0.92) and `flip` (0.86).
- `BLS` still gains return after projection into the bounded ANFIS subspace (`BLS` on `run`: 93.0 to 129.0, retention 1.39, and on `walk`: 295.9 to 351.1, retention 1.19).
- Both $z_r$-initialized `OpTI-BFM` variants now beat the random-$z$ $r^2$ null on 4/4 tasks (up from 3/4, now clearing `flip` with $r^2 = 0.328 / 0.327$ vs. null 0.203) and upgrade to `confirmed` on `stand` (retention 1.013 TS / 0.974 UCB). On `walk`, however, both flip from `confirmed` (previously denoised from degraded baselines 280 to 327) to `falsified` (retention 0.729 TS / 0.707 UCB) because their genuinely improved `walk` latents ($J_{\text{base}} = 453.5 / 442.7$) hit the same fixed-basis ceiling as `LoLA`, `ReLA`, and `CMA-ES`.
- Direct-$z$ optimizers fail sharply. `CMA-ES (z)` is falsified on all 4 tasks (retention 0.52 to 0.68). `LoLA (z)` is falsified on 3 of 4 tasks (0.53 to 0.66 on `walk`, `run`, `flip`). `ReLA (z)` falls below the random-$z$ 95th percentile cosine on both `walk` (0.512 vs null 0.586) and `run` (0.554 vs null 0.716).
- Even loosening the budget to $2\rho_{\text{task}}$ barely helps direct-$z$ (`LoLA` `walk` retention moves only from 0.565 to 0.616), while `OpTI-BFM` moves to `inconclusive` on `walk` (0.766 TS / 0.775 UCB) and `confirmed` on `run` (1.039 TS / 1.031 UCB). Only weak regularization ($\alpha = 10^{-5}$, huge $\|\theta\|_2$) recovers 73 to 95 percent of return for direct-$z$ and 91 to 111 percent for `OpTI-BFM`.

**Why / catch.** The oracle $r^2$ ceiling of projecting $B(s)^\top z_{\text{base}}$ directly onto $\mathrm{span}(\Phi_{\text{quant}})$ is 0.50 to 0.76 for offline methods and ANFIS, 0.40 to 0.59 for $z_r$-initialized `OpTI-BFM`, and drops to 0.24 to 0.42 for `LoLA (z)`, `ReLA (z)`, and `CMA-ES (z)`. Most of the direct-$z$ signal sits outside the 4-sensor basis before regularization even acts. `(post-hoc / descriptive)`

![RQ1 fidelity-norm Pareto curves vs random-z null](figures/rq1_pareto.png)

*Each panel is one Walker task. The x-axis shows scale-fixed parameter norm $\|\tilde{\theta}\|_2$ on a log scale and the y-axis shows cosine fidelity to $z_{\text{base}}$. The shaded band marks the 100-vector random-$z$ null distribution, and the vertical dashed line marks $\rho_{\text{task}}$. Offline baselines and ANFIS hug the top-left corner while direct-$z$ methods sit near the null band until norms exceed 500.*

### RQ2A: Why ANFIS trails LoLA, ReLA, and CMA-ES

**Idea.** To separate optimization failure from basis limits, we project `LoLA (z)`, `ReLA (z)`, and `CMA-ES (z)` under budget $\rho_{\text{task}}$ into both the fixed quantile basis and each online ANFIS seed own learned membership basis. `[pre-registered]`

**What happened.**

- Across all 12 `(task, target)` pairs, 2 have no significant gap (`stand` for `LoLA` and `ReLA`) and all 10 remaining pairs are classified as **`basis_norm_limit`** (10 of 10).
- Inside the bounded-norm ANFIS subspace, online `ANFIS (sep-CMA-ES)` strictly outperforms every projected direct-$z$ target on every task (all 12 in-basis gaps are negative, from $-59.8$ to $-308.8$). Even in each seed own learned MF basis on `walk`, projected `ReLA` scores 466.1 vs online `ANFIS` 683.4 and unprojected `ReLA` 858.9.
- For within-method seed dispersion, Spearman correlation between 50D $z$-cosine and rollout physical-sensor 1D Wasserstein distance is weak ($-0.265$ to $+0.140$). Matched-return seed pairs stay closer in physical sensors than unmatched pairs (for example, `stand` `CMA-ES`: 0.580 vs 0.994), showing that divergent direct-$z$ seeds share similar high-level sensor behavior when returns match.

**Why / catch.** Online `ANFIS (sep-CMA-ES)` is not under-optimized inside its 4-sensor bounded-norm space. Direct-$z$ optimizers earn their extra 41 to 176 return points by exploiting weak singular directions of $B(s)$ that represent proprioceptive details outside `torso_height`, `torso_upright`, `horizontal_velocity`, and `angmomentum`. `(post-hoc / descriptive)`

### RQ2B: Top-$k$ rule transplant is falsified (0 of 4 tasks pass)

**Idea.** On eligible pairs (`Frozen FB (z_r)` to the strongest in-basis target per task, all 10 seeds), transplant the top-$k$ aligned rules ($k \in \{1, 3, 6\}$) and compare fractional gap recovery $\text{Rec}(k)$ against uniform random-$k$, mass-matched random-$k$, and a cosine-matched non-rule SVD control. `[pre-registered]`

**What happened.**

- At $k = 6$, top-$k$ transplant recovers only 9.5 percent on `stand`, 0.5 percent on `walk`, $-108.6$ percent on `run`, and $-132.0$ percent on `flip`. Zero of 4 tasks clear the 50 percent gate.
- On `run` and `flip`, top-$k$ is significantly worse than all three controls (top minus SVD is $-1.165$ on `run` and $-1.277$ on `flip`).
- Because every `ANFIS (sep-CMA-ES)` to direct-$z$ in-basis gap was negative, no `ANFIS` source pairs were eligible for RQ2B.

**Why / catch.** Projecting an out-of-basis target (`LoLA` or `ReLA`) into $\rho_{\text{task}}$ leaves a distorted in-basis remnant whose largest rule deltas cancel across rules. Moving 6 of 36 rules breaks that cancellation and drops return below `Frozen FB (z_r)`. `(post-hoc / descriptive)`

![RQ2B top-k rule transplant recovery vs controls](figures/rq2b_recovery.png)

*Each panel shows fractional in-basis return recovery $\text{Rec}(k)$ against cosine progress toward the target for $k \in \{1, 3, 6\}$. Top-$k$ rule transplant fails to beat uniform random-$k$, mass-matched random-$k$, and the non-rule SVD control across all four tasks.*

### RQ3: Return landscapes and cross-backbone physical gradients

**Idea.** Plot all 8 standard FB methods on a 2D geodesic normal chart of $S^{49}(\sqrt{50})$ (View A, exact norm $\sqrt{50}$ everywhere, 10 env seeds per grid point) and compare all 9 methods including `Soft FB (z_r)` on standardized expected physical gradients $\bar{g}_d(\tilde{\theta}) = \mathbb{E}_{\text{ref}}[\partial r_{\tilde{\theta}} / \partial x_d]$ colored by measured return (View B). `[pre-registered]`

**What happened.**

- **View A** separates the low-return offline basin (`Frozen FB`, `BLS`, `OpTI-BFM`) from the high-return online ridge (`LoLA`, `ReLA`, `CMA-ES`, `ANFIS`) with grid SE 11.8 to 33.7. Off-chart centroids (`BLS`, `ReLA`, `ANFIS`) show interpolation residuals up to 218 points, confirming that 2D slices are local views of a 50D sphere.
- **View B** reveals a consistent physical split across all 9 methods, including `Soft FB (z_r)`. On `walk`, offline methods (`Frozen FB`, `Soft FB`, `BLS`) load heavily on `horizontal_velocity` (median 0.33 to 0.35) with modest `torso_height` (1.14 to 1.22), whereas online methods shift strongly toward `torso_height` (1.24 to 2.45, including `OpTI-BFM` at 2.02 to 2.04) to stay upright. On `flip`, all three offline methods keep positive `torso_upright` (+0.16 to +0.26), $z_r$-initialized `OpTI-BFM` stays slightly positive (+0.05 to +0.06), and the higher-return online methods (`ANFIS`, `LoLA`, `ReLA`, `CMA-ES`) flip `torso_upright` negative ($-0.32$ to $-0.44$).

![View A geodesic return landscape on walk](figures/view_a_walk_A.png)

*Geodesic normal chart on $S^{49}(\sqrt{50})$ for Walker `walk` (panel A centered between `Frozen FB (z_r)` and `LoLA (z)`, coordinates in radians, 15 by 15 grid, 10 env seeds per grid point, mean grid SE 29.1). Contours show measured rollout return $J(z)$, dots show 10-seed clouds, and arrows trace top-$k$ rule transplant from `Frozen FB (z_r)` toward `LoLA (z)`. `Soft FB (z_r)` is excluded.*

![View B shared physical gradient plane across all 9 methods](figures/view_b.png)

*Each panel is one Walker task. Axes show unit-variance expected physical reward gradients $\bar{g}_d(\tilde{\theta})$ on the two primary sensors, and point color encodes measured baseline return $J_{\text{base}}$. All 9 methods including `Soft FB (z_r)` share the same physical axes.*

## Concrete Examples

| Case | Measured numbers | What it shows |
|---|---|---|
| `Soft FB (z_r)` across all 4 tasks | $\cos = 0.999$, beats null 4/4, retention 0.86 to 1.07 | Post-hoc ANFIS transfers cleanly to Soft FB S2 via $B_{\text{soft}}$ |
| `BLS` on `run` | $J_{\text{base}} = 93.0 \to J_{\text{proj}} = 129.0$ (1.39x) | Bounded ANFIS projection still denoises tuned offline BLS latents |
| `OpTI-BFM (TS/UCB)` on `walk` | $J_{\text{base}} = 453.5 / 442.7 \to J_{\text{proj}} = 330.7 / 313.0$ (0.729 / 0.707) | Improved $z_r$-initialized `walk` latents hit the same fixed-basis ceiling as direct-$z$ |
| `ReLA (z)` on `walk` | $\cos = 0.512 < \text{null p95 } 0.586$, $J: 858.9 \to 365.0$ | Direct-$z$ online gain lives outside the 4-sensor ANFIS subspace |
| `flip` physical gradient (`torso_upright`) | Offline +0.16 to +0.26, `OpTI-BFM` +0.05 to +0.06, top online $-0.32$ to $-0.44$ | Shared ANFIS gradients separate offline, $z_r$-anchored, and high-return online `flip` policies |

## What This Report Does Not Prove

- **Single domain (Walker clean).** Because the Stage B gate closed (`proceed_to_stage_b = False`), we did not extend Stage A rule transplant or View A to Quadruped, Point Mass Maze, OOD dynamics, or per-iteration optimizer trajectories $z_t$ (see [task-2-1-report.md](task-2-1-report.md) for the follow-up Quadruped RQ1, RQ2A, and View B replication).
- **Expanded sensor bases.** This experiment proves that the current **4-sensor** bounded-norm ANFIS basis cannot represent direct-$z$ gains. It does not rule out that adding joint-angle or contact sensors, or distilling rewards on rollout states rather than RND states, could close the gap.
- **No retraining comparison.** We tested post-hoc linear $z$-projection only, not online training with richer ANFIS sensors or nonlinear reward distillation.

---

## Appendix A — Setup, Implementation Details, and Disclosed Deviations

### A.1 Physical Tasks and Shared ANFIS Basis

All 9 methods share one fixed-membership first-order Takagi-Sugeno ANFIS basis $\Phi_{\text{quant}}(s) \in \mathbb{R}^{180}$ over 4 Walker physical sensors (`torso_height`, `torso_upright`, `horizontal_velocity`, `angmomentum`) with `term_counts = (3, 2, 3, 2)` ($K = 36$ rules, 5 linear terms per rule). Gaussian memberships are quantile-initialized on the frozen 10k RND reference states (seed 42). Raw observations were regenerated from `datasets/walker/rnd/dataset.npz` and verified exact against `artifacts/anfis-semantic-viz/v2/reference_set.npz` (`sensors_max_abs_diff = 0.0`, `backward_max_abs_diff = 0.0`).

Scale-fixed online ANFIS norm budgets $\rho_{\text{task}}$ (median across 10 T6.5 checkpoints per task, with `stored_latent_cosine` median 0.996 and min 0.991):

| Task | Median $\rho_{\text{task}}$ | Min norm | Max norm | Median stored-latent $\cos$ |
|---|---:|---:|---:|---:|
| `stand` | 91.07 | 78.26 | 140.56 | 0.996 |
| `walk` | 81.21 | 71.93 | 162.53 | 0.996 |
| `run` | 141.89 | 98.06 | 275.89 | 0.996 |
| `flip` | 113.47 | 81.53 | 163.09 | 0.996 |

### A.2 Disclosed Deviations from `stage-a-plan.md`

1. **View A chart parameterization:** The plan originally called View A a 2D great-circle slice. Because an origin-passing 2D plane intersects $S^{49}(\sqrt{50})$ only in a 1D circle, we implemented an exact 2D geodesic normal chart (`sphere_exp` / `sphere_log`) so every grid point, centroid, and transplant path point has exact norm $\sqrt{50}$ (verified by `test_rollout_latents_on_sphere`).
2. **RQ1 retention statistic and bootstrap:** Implemented as ratio of paired env-seed means with bootstrap over the 10 env seeds (10 latent seeds averaged first), rather than median across latent seeds.
3. **RQ1 inconclusive rule:** When median cosine beats null p95 but Pearson $r^2$ does not beat null p95 (or retention CI falls below confirmation bounds), `verdict` is marked `inconclusive`.
4. **RQ2B uniform random draws:** Used 10 uniform random-$k$ draws per seed (matching §2.3 rather than §4 text of 5).
5. **Secondary Elastic-Net scaling:** Column-standardized $M_n$ was used for $\lambda_1$ and $\lambda_2 = 10^{-4}\sigma_{\max}^2(M_n)$ so $\beta$ stayed scale-meaningful. Primary gates used Ridge only.
6. **Stage B primary methods:** Defined in `config.GATE_PRIMARY_METHODS` as `Frozen FB (z_r)`, `BLS`, and `ANFIS (sep-CMA-ES)` ($\ge 3$ tasks beating null). Stage B closed due to RQ2B (0 of 4 tasks passing).
7. **2026-12-21 S2 refresh (`stage-a-s2`):** Re-ran `--stage linear`, `rq1`, `rq3`, and `plots` into `artifacts/posthoc-anfis-projection/stage-a-s2/` using per-task tuned `BLS` (`stand` 0.99/0.03/0.10, `walk` 0.995/0.03/0.05, `run` 0.995/0.003/0.20, `flip` 0.995/0.003/0.20) and Soft FB S2 (`walker-softfb-min-b512-s4/checkpoints/900000.pt`). RQ2A and RQ2B depend only on standard FB online methods and `Frozen FB (z_r)` and are carried over unchanged.
8. **2026-12-24 OpTI-BFM refresh (`stage-a-optibfm`):** Incrementally refreshed `OpTI-BFM (TS)` and `OpTI-BFM (UCB)` on top of `stage-a-s2` at commit `8bb4f95` using `--stage linear`, `rq1`, `rq3`, and `plots --resume` with `--latents-dir artifacts/latent-z-stability/stage_a_s2_optibfm_merged` (`init: z_r`, `lam: 1000.0`, `sigma: 1.0`, 2,400 new RQ1 rollout episodes + 320 centroid episodes). RQ2A, RQ2B, and View A grids are unchanged.

## Appendix B — Pre-Registered Diagnostic Tables

### B.1 RQ1 Full Table at Shared Norm Budget $\rho_{\text{task}}$ `[pre-registered]`

Null 95th percentile thresholds at $\rho_{\text{task}}$ (100 random vectors per task):
- `stand`: standard $\cos = 0.607$, $r^2 = 0.208$; soft $\cos = 0.611$, $r^2 = 0.219$.
- `walk`: standard $\cos = 0.586$, $r^2 = 0.196$; soft $\cos = 0.615$, $r^2 = 0.237$.
- `run`: standard $\cos = 0.716$, $r^2 = 0.196$; soft $\cos = 0.686$, $r^2 = 0.198$.
- `flip`: standard $\cos = 0.659$, $r^2 = 0.203$; soft $\cos = 0.628$, $r^2 = 0.180$.

| Task | Method | Median $\cos$ | Median $r^2$ | Oracle $r^2$ | $J_{\text{base}}$ | $J_{\text{proj}}$ | Retention | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `stand` | `Frozen FB (z_r)` | 0.998 | 0.339 | 0.503 | 549.9 | 510.3 | 0.928 | confirmed |
| `stand` | `BLS` | 0.993 | 0.348 | 0.567 | 598.2 | 608.4 | 1.017 | confirmed |
| `stand` | `LoLA (z)` | 0.765 | 0.242 | 0.371 | 795.4 | 665.5 | 0.837 | inconclusive |
| `stand` | `ReLA (z)` | 0.731 | 0.294 | 0.379 | 757.1 | 646.6 | 0.854 | inconclusive |
| `stand` | `CMA-ES (z)` | 0.778 | 0.153 | 0.276 | 853.1 | 579.7 | 0.679 | falsified |
| `stand` | `OpTI-BFM (TS)` | 0.984 | 0.266 | 0.414 | 476.1 | 482.2 | 1.013 | confirmed |
| `stand` | `OpTI-BFM (UCB)` | 0.977 | 0.254 | 0.398 | 508.3 | 495.0 | 0.974 | confirmed |
| `stand` | `ANFIS (sep-CMA-ES)` | 0.998 | 0.656 | 0.757 | 779.9 | 760.1 | 0.975 | confirmed |
| `stand` | `Soft FB (z_r)` | 0.999 | 0.468 | 0.681 | 697.9 | 639.2 | 0.916 | inconclusive |
| `walk` | `Frozen FB (z_r)` | 0.998 | 0.428 | 0.654 | 323.3 | 330.4 | 1.022 | confirmed |
| `walk` | `BLS` | 0.995 | 0.412 | 0.673 | 295.9 | 351.1 | 1.186 | confirmed |
| `walk` | `LoLA (z)` | 0.756 | 0.250 | 0.383 | 773.0 | 436.7 | 0.565 | falsified |
| `walk` | `ReLA (z)` | 0.512 | 0.158 | 0.244 | 858.9 | 365.0 | 0.425 | falsified |
| `walk` | `CMA-ES (z)` | 0.790 | 0.232 | 0.347 | 771.7 | 418.1 | 0.542 | falsified |
| `walk` | `OpTI-BFM (TS)` | 0.963 | 0.431 | 0.588 | 453.5 | 330.7 | 0.729 | falsified |
| `walk` | `OpTI-BFM (UCB)` | 0.953 | 0.430 | 0.579 | 442.7 | 313.0 | 0.707 | falsified |
| `walk` | `ANFIS (sep-CMA-ES)` | 0.998 | 0.628 | 0.737 | 683.4 | 673.8 | 0.986 | confirmed |
| `walk` | `Soft FB (z_r)` | 0.999 | 0.451 | 0.687 | 414.3 | 441.5 | 1.066 | confirmed |
| `run` | `Frozen FB (z_r)` | 0.999 | 0.322 | 0.563 | 117.7 | 118.1 | 1.003 | confirmed |
| `run` | `BLS` | 0.996 | 0.309 | 0.603 | 93.0 | 129.0 | 1.387 | confirmed |
| `run` | `LoLA (z)` | 0.804 | 0.240 | 0.397 | 291.5 | 155.4 | 0.533 | falsified |
| `run` | `ReLA (z)` | 0.554 | 0.139 | 0.239 | 278.3 | 142.0 | 0.510 | falsified |
| `run` | `CMA-ES (z)` | 0.821 | 0.224 | 0.367 | 274.3 | 141.5 | 0.516 | falsified |
| `run` | `OpTI-BFM (TS)` | 0.966 | 0.356 | 0.549 | 167.3 | 181.2 | 1.083 | confirmed |
| `run` | `OpTI-BFM (UCB)` | 0.966 | 0.355 | 0.546 | 178.1 | 163.3 | 0.917 | inconclusive |
| `run` | `ANFIS (sep-CMA-ES)` | 0.999 | 0.566 | 0.726 | 213.1 | 219.3 | 1.029 | confirmed |
| `run` | `Soft FB (z_r)` | 0.999 | 0.386 | 0.667 | 177.0 | 177.2 | 1.001 | confirmed |
| `flip` | `Frozen FB (z_r)` | 0.997 | 0.402 | 0.642 | 314.5 | 324.1 | 1.030 | confirmed |
| `flip` | `BLS` | 0.995 | 0.419 | 0.676 | 351.0 | 312.4 | 0.890 | inconclusive |
| `flip` | `LoLA (z)` | 0.659 | 0.204 | 0.308 | 502.1 | 332.0 | 0.661 | falsified |
| `flip` | `ReLA (z)` | 0.730 | 0.306 | 0.423 | 495.9 | 387.5 | 0.781 | inconclusive |
| `flip` | `CMA-ES (z)` | 0.766 | 0.272 | 0.401 | 553.4 | 355.3 | 0.642 | falsified |
| `flip` | `OpTI-BFM (TS)` | 0.903 | 0.328 | 0.498 | 368.0 | 279.7 | 0.760 | inconclusive |
| `flip` | `OpTI-BFM (UCB)` | 0.901 | 0.327 | 0.496 | 357.4 | 275.6 | 0.771 | inconclusive |
| `flip` | `ANFIS (sep-CMA-ES)` | 0.997 | 0.606 | 0.745 | 454.8 | 447.3 | 0.984 | confirmed |
| `flip` | `Soft FB (z_r)` | 0.999 | 0.452 | 0.690 | 288.5 | 248.9 | 0.863 | inconclusive |

**Stage B gate null-beating counts (`verdicts.json`):** `Frozen FB (z_r)` 4/4, `Soft FB (z_r)` 4/4, `BLS` 4/4, `ANFIS (sep-CMA-ES)` 4/4, `OpTI-BFM (TS)` 4/4, `OpTI-BFM (UCB)` 4/4, `LoLA (z)` 4/4, `CMA-ES (z)` 3/4, `ReLA (z)` 2/4 (`rq1_primary_ok = true`, `rq2b_tasks_passing = 0/4`, `proceed_to_stage_b = false`).

#### OpTI-BFM Relaxation Points ($2\rho_{\text{task}}$ and $\alpha = 10^{-5}$)

| Task | Method | Point | Median $\cos$ | Median $r^2$ | $J_{\text{base}}$ | $J_{\text{proj}}$ | Retention [95% CI] | Verdict |
|---|---|---|---:|---:|---:|---:|---|---|
| `stand` | `OpTI-BFM (TS)` | $2\rho_{\text{task}}$ | 0.989 | 0.199 | 476.1 | 531.0 | 1.115 [1.042, 1.201] | confirmed |
| `stand` | `OpTI-BFM (TS)` | $\alpha = 10^{-5}$ | 0.995 | 0.100 | 476.1 | 530.2 | 1.114 [1.024, 1.224] | confirmed |
| `stand` | `OpTI-BFM (UCB)` | $2\rho_{\text{task}}$ | 0.983 | 0.194 | 508.3 | 489.1 | 0.962 [0.883, 1.048] | confirmed |
| `stand` | `OpTI-BFM (UCB)` | $\alpha = 10^{-5}$ | 0.992 | 0.089 | 508.3 | 524.7 | 1.032 [0.959, 1.140] | confirmed |
| `walk` | `OpTI-BFM (TS)` | $2\rho_{\text{task}}$ | 0.974 | 0.350 | 453.5 | 347.2 | 0.766 [0.677, 0.861] | inconclusive |
| `walk` | `OpTI-BFM (TS)` | $\alpha = 10^{-5}$ | 0.992 | 0.136 | 453.5 | 427.2 | 0.942 [0.877, 1.015] | confirmed |
| `walk` | `OpTI-BFM (UCB)` | $2\rho_{\text{task}}$ | 0.968 | 0.345 | 442.7 | 343.0 | 0.775 [0.652, 0.906] | inconclusive |
| `walk` | `OpTI-BFM (UCB)` | $\alpha = 10^{-5}$ | 0.990 | 0.124 | 442.7 | 403.0 | 0.910 [0.757, 1.016] | inconclusive |
| `run` | `OpTI-BFM (TS)` | $2\rho_{\text{task}}$ | 0.977 | 0.238 | 167.3 | 173.8 | 1.039 [0.931, 1.203] | confirmed |
| `run` | `OpTI-BFM (TS)` | $\alpha = 10^{-5}$ | 0.992 | 0.112 | 167.3 | 185.5 | 1.109 [1.006, 1.280] | confirmed |
| `run` | `OpTI-BFM (UCB)` | $2\rho_{\text{task}}$ | 0.977 | 0.239 | 178.1 | 183.6 | 1.031 [0.912, 1.165] | confirmed |
| `run` | `OpTI-BFM (UCB)` | $\alpha = 10^{-5}$ | 0.991 | 0.109 | 178.1 | 188.9 | 1.061 [0.998, 1.150] | confirmed |
| `flip` | `OpTI-BFM (TS)` | $2\rho_{\text{task}}$ | 0.933 | 0.247 | 368.0 | 265.1 | 0.720 [0.680, 0.759] | falsified |
| `flip` | `OpTI-BFM (TS)` | $\alpha = 10^{-5}$ | 0.986 | 0.063 | 368.0 | 369.2 | 1.003 [0.968, 1.045] | confirmed |
| `flip` | `OpTI-BFM (UCB)` | $2\rho_{\text{task}}$ | 0.931 | 0.246 | 357.4 | 267.1 | 0.747 [0.717, 0.780] | falsified |
| `flip` | `OpTI-BFM (UCB)` | $\alpha = 10^{-5}$ | 0.986 | 0.062 | 357.4 | 353.6 | 0.989 [0.923, 1.060] | confirmed |

### B.2 RQ2A Reachability (`ANFIS (sep-CMA-ES)` vs Direct-$z$ Targets at $\rho_{\text{task}}$) `[pre-registered]`

| Task | Target | $J_{\text{ANFIS}}$ | $J_{\text{target}}$ | Gap [95% CI] | $J_{\text{proj}}$ (fixed MF) | $J_{\text{proj}}$ (learned MF) | Verdict |
|---|---|---:|---:|---|---:|---:|---|
| `stand` | `LoLA (z)` | 779.9 | 795.4 | +15.5 [$-19.2$, +47.3] | 665.5 | 632.0 | no_significant_gap |
| `stand` | `ReLA (z)` | 779.9 | 757.1 | $-22.8$ [$-64.2$, +12.6] | 646.6 | 631.6 | no_significant_gap |
| `stand` | `CMA-ES (z)` | 779.9 | 853.1 | +73.3 [+25.7, +115.6] | 579.7 | 607.6 | basis_norm_limit |
| `walk` | `LoLA (z)` | 683.4 | 773.0 | +89.7 [+65.3, +113.0] | 436.7 | 421.5 | basis_norm_limit |
| `walk` | `ReLA (z)` | 683.4 | 858.9 | +175.5 [+158.8, +192.1] | 365.0 | 466.1 | basis_norm_limit |
| `walk` | `CMA-ES (z)` | 683.4 | 771.7 | +88.3 [+32.9, +134.3] | 418.1 | 412.3 | basis_norm_limit |
| `run` | `LoLA (z)` | 213.1 | 291.5 | +78.4 [+60.5, +97.4] | 155.4 | 174.5 | basis_norm_limit |
| `run` | `ReLA (z)` | 213.1 | 278.3 | +65.1 [+49.2, +81.2] | 142.0 | 147.7 | basis_norm_limit |
| `run` | `CMA-ES (z)` | 213.1 | 274.3 | +61.2 [+43.6, +80.7] | 141.5 | 131.7 | basis_norm_limit |
| `flip` | `LoLA (z)` | 454.8 | 502.1 | +47.3 [+22.7, +72.4] | 332.0 | 338.3 | basis_norm_limit |
| `flip` | `ReLA (z)` | 454.8 | 495.9 | +41.1 [+19.2, +63.9] | 387.5 | 379.5 | basis_norm_limit |
| `flip` | `CMA-ES (z)` | 454.8 | 553.4 | +98.6 [+83.0, +114.1] | 355.3 | 372.3 | basis_norm_limit |

### B.3 RQ2B Rule Transplant at $k = 6$ (`Frozen FB (z_r)` $\to$ Best Eligible In-Basis Target) `[pre-registered]`

| Task | Target | Top-6 $\text{Rec}$ [95% CI] | Uniform-6 $\text{Rec}$ | Mass-6 $\text{Rec}$ | SVD-6 $\text{Rec}$ | Top minus SVD [95% CI] |
|---|---|---|---:|---:|---:|---|
| `stand` | `LoLA (z)` | 0.095 [$-0.467$, 0.387] | 0.138 | 0.056 | 0.250 | $-0.156$ [$-0.546$, 0.049] |
| `walk` | `LoLA (z)` | 0.005 [$-2.374$, 0.487] | 0.040 | $-0.138$ | $-0.352$ | +0.357 [$-0.659$, 0.947] |
| `run` | `LoLA (z)` | $-1.086$ [$-3.318$, $-0.344$] | $-0.015$ | $-0.251$ | 0.079 | $-1.165$ [$-3.401$, $-0.452$] |
| `flip` | `ReLA (z)` | $-1.320$ [$-2.469$, $-0.651$] | $-0.449$ | $-0.804$ | $-0.043$ | $-1.277$ [$-2.465$, $-0.575$] |

## Appendix C — Additional Figures and Seed-Dispersion Table

### C.1 RQ2A Seed Dispersion (50D Cosine vs Rollout 1D Wasserstein Distance)

| Task | Method | Mean $\cos$ | Spearman ($\cos$ vs W1) | W1 (matched return) | W1 (unmatched return) |
|---|---|---:|---:|---:|---:|
| `stand` | `LoLA (z)` | 0.535 | $-0.254$ | 0.398 | 0.766 |
| `stand` | `CMA-ES (z)` | 0.534 | $-0.212$ | 0.580 | 0.994 |
| `walk` | `LoLA (z)` | 0.609 | +0.005 | 0.266 | 0.371 |
| `walk` | `CMA-ES (z)` | 0.587 | +0.092 | 0.256 | 0.345 |
| `run` | `LoLA (z)` | 0.617 | $-0.265$ | 0.334 | 0.495 |
| `run` | `CMA-ES (z)` | 0.580 | +0.140 | 0.256 | 0.427 |
| `flip` | `LoLA (z)` | 0.474 | $-0.227$ | 0.431 | 0.501 |
| `flip` | `CMA-ES (z)` | 0.556 | +0.068 | 0.333 | 0.442 |

`Frozen FB (z_r)` has 10 identical latents ($\hat{\sigma}_z = 0$) on all 4 tasks and is excluded from within-method dispersion.

### C.2 Remaining View A Return Landscapes (`stand`, `run`, `flip`)

![View A geodesic return landscape on stand](figures/view_a_stand_A.png)

![View A geodesic return landscape on run](figures/view_a_run_A.png)

![View A geodesic return landscape on flip](figures/view_a_flip_A.png)

## Appendix D — Delivery Checklist, Provenance, and Reproducibility

| Sub-task / delivery | Status | Where |
|---|---|---|
| RQ1 norm-constrained projection + 100-vector null | Complete | `artifacts/posthoc-anfis-projection/stage-a-optibfm/rq1_summary.csv`, `linear_probe.csv`, `null_linear.csv` |
| RQ2A learned-MF vs fixed-MF reachability + Wasserstein dispersion | Complete | `artifacts/posthoc-anfis-projection/stage-a-optibfm/rq2a_reach.csv`, `rq2a_dispersion_summary.csv` |
| RQ2B norm-matched top-$k$ rule transplant vs 3 controls | Complete | `artifacts/posthoc-anfis-projection/stage-a-optibfm/rq2b_recovery.csv`, `rq2b_rollouts.csv` |
| RQ3 View A geodesic charts + View B physical gradient scatter | Complete | `docs/posthoc-anfis-projection/figures/` (11 PNGs) |

**Provenance.**
- Host and GPU: `idlab1` GPU0 (RTX 5090), commit `8bb4f952086f468259ef954b4243f62aa54bcb50` (`git_dirty = false`).
- Standard FB checkpoint: `artifacts/runs/fb/walker-T4.1.3.1-zsrl-297/checkpoints/660000.pt` (sha256 `9b194f3546a8377c...`).
- Soft FB S2 checkpoint: `artifacts/runs/soft_fb/walker-softfb-min-b512-s4/checkpoints/900000.pt` (sha256 `dbe0712a4613cea8...`).
- Latents bundle: `artifacts/latent-z-stability/stage_a_s2_optibfm_merged`.
- Artifact directory: `artifacts/posthoc-anfis-projection/stage-a-optibfm/` (`manifest.json`, `verdicts.json`, `verdicts_rq2.json`).

**Exact commands to regenerate:**

```bash
cd /mnt/train-data-1-hdd/sam/zero-shot-rl
MUJOCO_GL=egl uv run python -m zero_shot_rl.analysis.posthoc_anfis_projection.run_stage_a \
    --domain walker --stage all --resume --device cuda:0 \
    --latents-dir artifacts/latent-z-stability/stage_a_s2_optibfm_merged \
    --out-dir artifacts/posthoc-anfis-projection/stage-a-optibfm
```
