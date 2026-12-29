# Results: Post-Hoc ANFIS Projection, Policy-Gap Attribution, and Return Landscapes (Stage A)

- **Author:** Chih-Chung, Chang
- **Date:** 2026-12-28 (refresh of the 2026-12-24 report, first published 2026-12-16)
- **Plan:** [stage-a-plan.md](stage-a-plan.md)
- **Commit:** `3991a0d` on `feat/refresh-constrained-anfis` (`git_dirty = false`), preset `constrained_t3`
- **Scope:** Clean `walker` (`stand`, `walk`, `run`, `flip`), 9 methods, 10 latents per method and task, env seeds 25 to 34, no baseline retraining, inference only on `idlab1` GPU0.
- **Provenance and reproducibility:** see [Appendix D](#appendix-d-delivery-checklist-provenance-and-reproducibility).

## Summary

**Core question.** Can frozen FB and Soft FB latents be projected post-hoc onto a bounded-norm 4-sensor ANFIS basis, to explain why policies differ in return, verify that explanation by top-$k$ rule transplant, and plot 2D return landscapes?

**Verdict.** **Conditional yes for RQ1 and RQ2A. No for rule transplant, so Stage B stays closed.** `Frozen FB (z_r)`, `BLS`, `ANFIS (sep-CMA-ES)`, `Soft FB (z_r)`, and both `OpTI-BFM` variants beat the random-$z$ null on 4 of 4 tasks. `ANFIS` and `Soft FB (z_r)` are confirmed everywhere, the others on 2 or 3 tasks. `LoLA (z)`, `ReLA (z)`, and `CMA-ES (z)` are confirmed on none. All 8 significant return gaps over online `ANFIS` classify as `basis_norm_limit`. Top-$k$ rule transplant passes on 0 of 4 tasks.

| Method | Backbone | Beats null (of 4) | RQ1 confirmed (of 4) | Median $\cos$ | Return retention | Oracle $r^2$ | Bottom line |
|---|---|---:|---:|---|---|---|---|
| `Frozen FB (z_r)` | Standard FB | 4 | 3 | 0.999 to 1.000 | 0.921 to 1.062 | 0.526 to 0.668 | Inside the basis, `walk` inconclusive on a wide CI |
| `BLS` | Standard FB | 4 | 2 | 0.996 to 0.998 | 0.915 to 1.223 | 0.585 to 0.692 | Inside the basis, `walk` and `flip` inconclusive |
| `ANFIS (sep-CMA-ES)` | Standard FB | 4 | 4 | 1.000 | 0.989 to 1.001 | 0.710 to 0.746 | Inside the basis |
| `Soft FB (z_r)` | Soft FB S2 | 4 | 4 | 1.000 | 0.943 to 1.026 | 0.687 to 0.705 | Inside the basis on its own $B_{\text{soft}}$ |
| `OpTI-BFM (TS)` | Standard FB | 4 | 2 | 0.950 to 0.992 | 0.764 to 1.158 | 0.444 to 0.608 | `walk` and `flip` short of the retention bar |
| `OpTI-BFM (UCB)` | Standard FB | 4 | 3 | 0.948 to 0.987 | 0.805 to 1.068 | 0.430 to 0.601 | `flip` short of the retention bar |
| `LoLA (z)` | Standard FB | 3 | 0 | 0.754 to 0.873 | 0.621 to 0.854 | 0.346 to 0.423 | Falsified on 3 of 4 |
| `ReLA (z)` | Standard FB | 2 | 0 | 0.694 to 0.789 | 0.511 to 0.832 | 0.266 to 0.436 | Falsified on 2 of 4 |
| `CMA-ES (z)` | Standard FB | 2 | 0 | 0.830 to 0.897 | 0.589 to 0.729 | 0.308 to 0.435 | Falsified on 4 of 4 |

All rows use the trust-region Ridge solver at the shared norm budget $\rho_{\text{task}}$, the median scale-fixed norm of online `ANFIS`. "Beats null" means both $\cos$ and reward-space $r^2$ exceed the 95th percentile of 100 random-$z$ vectors. Ranges span the 4 tasks.

### What changed since the 2026-12-24 report

| Item | Earlier run (`stage-a-optibfm`) | This run (`stage-a-constrained-t3`) |
|---|---|---|
| Basis | Grid 3,2,3,2, 36 rules, $P = 180$, Gaussian memberships | Grid 3,3,3,3, 81 rules, $P = 405$, `ConstrainedGaussianMembership` |
| Online `ANFIS` checkpoints | T6.5 | `walker_4d_t3` |
| `ReLA (z)` checkpoints | `*_best.pt` | 800k `*_final.pt`, 0 of 40 at step 0 |
| Soft FB backbone for projection | `walker_s4_580000.pt` (did not match the S2 latents) | `walker-softfb-min-b512-s4` at 900000.pt (matches) |
| $\rho_{\text{task}}$ (`stand`, `walk`, `run`, `flip`) | 91.1, 81.2, 141.9, 113.5 | 222.6, 287.9, 312.9, 217.6 |
| Online `ANFIS` return (`stand`, `walk`, `run`, `flip`) | 779.9, 683.4, 213.1, 454.8 | 808.3, 630.5, 215.1, 494.7 |
| Significant gaps over `ANFIS` | 10 of 10 `basis_norm_limit` | 8 of 8 `basis_norm_limit` |

These changes happened together, so this report does not attribute any difference to one of them. The random-$z$ null cosine threshold at $\rho_{\text{task}}$ is now 0.760 to 0.830 on the standard backbone. `(post-hoc / descriptive)`

## Finding walkthrough

### RQ1: in-basis methods stay inside, direct-$z$ methods are not confirmed

**Idea.** Map basis parameters to latents with $M = \frac{1}{N} B^\top \Phi \in \mathbb{R}^{50 \times 405}$. $M$ has full rank 50 (condition number 645 standard, 702 Soft FB), so an unbounded fit matches any latent. The test is whether a latent can be rebuilt at the norm that online `ANFIS` uses. `[pre-registered]`

**What happened.**

- `ANFIS` and `Soft FB (z_r)` are confirmed in all 8 cells. `Soft FB (z_r)` is now projected on the backbone that produced its latents.
- `Frozen FB (z_r)` is confirmed on `stand`, `run`, and `flip`. On `walk` retention is 0.975 [0.756, 1.239], so the CI is too wide to confirm.
- `BLS` is confirmed on `stand` and `run`, and inconclusive on `walk` and `flip`.
- `OpTI-BFM (UCB)` is confirmed on 3 tasks and `OpTI-BFM (TS)` on 2. No `OpTI-BFM` cell is falsified.
- Direct-$z$ latents keep 0.511 to 0.811 of their return on `walk`, `run`, and `flip`. `CMA-ES (z)` is falsified 4 of 4, `LoLA (z)` 3 of 4, and `ReLA (z)` 2 of 4. The other 3 direct-$z$ cells are inconclusive.
- Doubling the budget to $2\rho_{\text{task}}$ gives direct-$z$ retention 0.550 to 0.902. Only `LoLA (z)` on `stand` becomes confirmed.
- Weak regularization ($\alpha = 10^{-5}$, median norms 2,008 to 2,871) gives retention 0.868 to 1.014. It does not rescue the verdict. Median $\cos$ is 0.970 to 0.989 against a null threshold of 0.986 to 0.988, and 11 of 12 direct-$z$ cells are falsified.

**Why / catch.** The oracle $r^2$ of projecting $B(s)^\top z_{\text{base}}$ on the span of the basis is 0.266 to 0.436 for direct-$z$ latents, against 0.526 to 0.746 for `Frozen FB`, `BLS`, `ANFIS`, and `Soft FB`. Much of the direct-$z$ implied reward lies outside these 4 sensors before any norm limit acts. `(post-hoc / descriptive)`

![RQ1 fidelity-norm Pareto curves vs random-z null](figures/rq1_pareto.png)

*One column per task. The top row is median cosine to $z_{\text{base}}$ and the bottom row is median reward-space $r^2$, both against scale-fixed norm $\|\tilde{\theta}\|_2$ (log scale) over the Ridge $\alpha$ grid. All 9 methods are shown, with `Soft FB (z_r)` dashed. Shaded bands are the 5th to 95th percentile of the random-$z$ null (grey standard FB, orange Soft FB). Dotted lines mark $\rho_{\text{task}}$ and $2\rho_{\text{task}}$.*

### RQ2A: all 8 significant gaps over ANFIS are `basis_norm_limit`

**Idea.** Where `LoLA (z)`, `ReLA (z)`, or `CMA-ES (z)` beats online `ANFIS`, project its latent into each `ANFIS` seed's own learned basis and roll it out. If the return gap does not come back, the basis at that norm is the limit. `[pre-registered]`

**What happened.**

- The significant gaps are all 3 targets on `walk` and `run`, and `CMA-ES (z)` on `stand` and `flip`. They range from 44.8 to 226.5 return points. All 8 are `basis_norm_limit`.
- Every projected target returns less than online `ANFIS`, in all 12 pairs and in both bases. Learned-basis recovery of the 8 gaps is therefore negative ($-364.8\%$ to $-40.4\%$).
- `LoLA (z)` and `ReLA (z)` on `stand` and `flip` have no significant gap.
- Cross-seed latent cosine of `LoLA (z)` and `CMA-ES (z)` is 0.474 to 0.617 and barely predicts 4-sensor Wasserstein distance (Spearman $-0.265$ to $+0.140$). Matched-return seed pairs are closer in sensor space than unmatched pairs in all 8 cells.

**Why / catch.** The extra direct-$z$ return plausibly comes from directions these 4 sensors do not span, but no experiment here tests that. `(post-hoc / descriptive)`

### RQ2B: top-$k$ rule transplant is falsified (0 of 4 tasks pass)

**Idea.** Move the $k$ most aligned rules of `Frozen FB (z_r)` to the values of the best in-basis target, and compare the recovered return fraction $\text{Rec}(k)$ with uniform random-$k$, mass-matched random-$k$, and a non-rule SVD control. `[pre-registered]`

**What happened.**

- At $k = 6$ the recovered fraction is $28.1\%$ on `stand`, $-95.6\%$ on `walk`, $-76.9\%$ on `run`, and $-93.8\%$ on `flip`. The gate is 50 percent.
- On `walk`, `run`, and `flip`, top-6 is significantly worse than uniform and mass-matched random-6.
- On `stand`, top-6 is significantly above uniform random-6 only, and still far below the gate.
- No `ANFIS` source pair is eligible, because every projected target returns less than projected `ANFIS`.

**Why / catch.** On `walk`, `run`, and `flip`, moving 6 of 81 rules turns the latent away from its target. The SVD control matches that cosine by clipping to the source, so there it means "no edit" and not a competing edit (Appendix B.3). `(post-hoc / descriptive)`

![RQ2B top-k rule transplant recovery vs controls](figures/rq2b_recovery.png)

*One panel per task. The y-axis is the recovered in-basis return fraction $\text{Rec}(k)$ with 95% CI and the x-axis is cosine to the target latent. Colors are top-$k$ (red), uniform random-$k$ (grey), mass-matched random-$k$ (blue), and SVD control (green), for $k \in \{1, 3, 6\}$. The dotted line is the 50 percent gate.*

### RQ3: return landscapes and physical gradients

**Idea.** View A plots the 8 standard FB methods on a 2D geodesic normal chart of $S^{49}(\sqrt{50})$ with 10 env seeds per grid point. View B compares all 9 methods on the standardized expected gradient $\bar{g}_d(\tilde{\theta}) = \mathbb{E}_{\text{ref}}[\partial r_{\tilde{\theta}} / \partial x_d]$. `[pre-registered]`

**What happened.**

- On `walk`, the rolled-out method centroids separate. Offline centroids score 120.1 to 286.4, direct-$z$ centroids 727.7 to 796.4, and the `ANFIS` centroid 525.3. `run` and `flip` also put direct-$z$ above offline.
- `stand` does not separate cleanly. `Frozen FB` and `BLS` score 600.1 to 630.3, above `OpTI-BFM` at 496.1 to 545.2.
- The `ANFIS` centroid on `run` scores 104.9 although its own latents average 215.1. A centroid is not a typical member of a spread-out method. `(post-hoc / descriptive)`
- Mean grid SE is 11.2 to 34.7 and interpolation residuals reach 179 points, so each chart is a local, noisy view of a 50D sphere.
- View B, `flip`: the 3 offline methods have positive `torso_upright` (0.105 to 0.390) and the other 6 have negative values ($-0.396$ to $-0.038$).
- View B, `walk`: offline methods weight `horizontal_velocity` more (0.283 to 0.324) than the other 6 (0.092 to 0.141). `OpTI-BFM`, `ReLA`, and `ANFIS` weight `torso_height` more (1.625 to 1.873) than offline (0.844 to 1.028). `LoLA` (0.765) and `CMA-ES` (1.000) do not.

**Why / catch.** The `walk` speed gradient falls as return rises (pooled Spearman $-0.608$). Direct-$z$ methods fail RQ1, so their projected rewards are poor proxies and their gradients should not be read as explanations of their return. `(post-hoc / descriptive)`

![View A geodesic return landscape on walk](figures/view_a_walk_A.png)

*Chart A on `walk`, centered between `Frozen FB (z_r)` and `LoLA (z)`, axes in radians, 15 by 15 grid. Left: measured return, with method centroids (large markers), individual latents (small), and the top-$k$ transplant path for $k = 0, 1, 3, 6, 81$ (red). Right: standard error of the grid return.*

![View B shared physical gradient plane across all 9 methods](figures/view_b.png)

*One panel per task, one marker per latent, color is measured $J(z_{\text{base}})$ with a separate scale per panel. Axes (x, y) are `torso_height` and `torso_upright` on `stand`, `horizontal_velocity` and `torso_height` on `walk` and `run`, and `angmomentum` and `torso_upright` on `flip`.*

## Concrete examples

| Case | Measured numbers | What it shows |
|---|---|---|
| `ReLA (z)` final on `walk` | $\cos = 0.694$ vs null 0.774, $J$ 856.9 to 437.6 (`ANFIS` 630.5) | The strongest `walk` policy here is outside the basis |
| `CMA-ES (z)` on `stand` | $J$ 853.1 to 621.7, $r^2 = 0.130$ vs null 0.187 | The highest `stand` return does not survive projection |
| `BLS` on `run` | $J$ 93.0 to 113.8, retention 1.223 [0.997, 1.484] | Projection can raise a weak offline return |
| Top-6 transplant on `walk` | $J$ 315.3 to 158.1, $\cos$ to target 0.769 to 0.281 | Moving aligned rules can move away from the target |
| `torso_upright` gradient on `flip` | Offline 0.105 to 0.390, others $-0.396$ to $-0.038$ | A sign split that the shared basis makes readable |

## What this report does not prove

- **Single domain.** This is Walker only. See [task-2-1-report.md](task-2-1-report.md) for Quadruped. Point Mass Maze, OOD dynamics, and optimizer trajectories were not run.
- **One basis.** It covers 4 sensors, grid 3,3,3,3, at the online `ANFIS` norm. It does not test joint or contact sensors.
- **Cause of the change from the earlier report.** Basis, `ANFIS` checkpoints, `ReLA (z)` checkpoints, and the Soft FB backbone all changed at once.
- **A matched comparison across arms.** `ReLA (z)` is read at 800k while the other online arms use selected best checkpoints. The `ANFIS` configuration was chosen after seeing earlier results (post-hoc).
- **A working rule-level control.** The SVD control is empty where top-$k$ moves away from the target.
- **Tight margins.** Some $r^2$ results sit within 0.004 of a null threshold estimated from 100 random vectors. Return statistics use 10 env seeds.

---

## Appendix A: Setup, implementation details, and disclosed deviations

### A.1 Basis, mapping matrices, and norm budgets

The fixed basis $\Phi_{\text{quant}}(s) \in \mathbb{R}^{405}$ is a first-order Takagi-Sugeno ANFIS on `torso_height`, `torso_upright`, `horizontal_velocity`, and `angmomentum` with `term_counts = (3, 3, 3, 3)`, 81 rules, and 5 consequent terms per rule. It uses `ConstrainedGaussianMembership` (`center_mode: bounded`, `delta_min: 0.25`, `sigma_mode: spacing_coupled`, `min_sigma: 0.15`, `max_sigma: 4.0`, `alpha_min: 0.35`, `alpha_max: 0.85`, `init_alpha: 0.6`), `t_norm: product`, `temperature: null`, and `normalize_inputs: true`. It is initialized from the 10,000 reference states and then held fixed. All methods, including `Soft FB (z_r)`, share it.

Reference set: 10,000 RND states (`dataset_transitions = 100000`, `z_inference_steps = 10000`, `seed = 42`, `discount = 0.98`), regenerated from `datasets/walker/rnd/dataset.npz`. Sensors and standard $B(s)$ match `artifacts/anfis-semantic-viz/v2/reference_set.npz` exactly (`sensors_max_abs_diff = 0.0`, `backward_max_abs_diff = 0.0`).

Spectra of $M \in \mathbb{R}^{50 \times 405}$, computed on CPU from the cached `reference.npz` `(post-hoc / descriptive)`:

| Backbone | Rank | $\sigma_{\max}$ | $\sigma_{50}$ | Condition number | $\|\mathbb{E}[B]\|_2$ |
|---|---:|---:|---:|---:|---:|
| Standard FB | 50 | 0.2031 | $3.15 \times 10^{-4}$ | 645 | 1.074 |
| Soft FB S2 | 50 | 0.2177 | $3.10 \times 10^{-4}$ | 702 | 1.235 |

Norm budgets from the 10 `walker_4d_t3` checkpoints per task, each in its own learned basis (`rho_task.csv`):

| Task | Median $\rho_{\text{task}}$ | Min norm | Max norm | Min stored-latent $\cos$ | Selected step |
|---|---:|---:|---:|---:|---|
| `stand` | 222.6 | 152.4 | 292.0 | 1.0000 | 320k to 760k |
| `walk` | 287.9 | 190.6 | 329.4 | 1.0000 | 400k to 800k |
| `run` | 312.9 | 249.5 | 512.5 | 1.0000 | 120k to 800k |
| `flip` | 217.6 | 159.9 | 358.9 | 1.0000 | 120k to 800k |

Latents come from `artifacts/latent-z-stability/stage_a_s2_optibfm_anfis_rela_merged` (see [stability-report.md](../latent-z-stability/stability-report.md)). `ANFIS (sep-CMA-ES)` is `walker_4d_t3`. `ReLA (z)` is the 800k `*_final.pt` set, with 0 of 40 latents at step 0. The 10 `Frozen FB (z_r)` latents differ across reference seeds (mean cosine to the first 0.994 to 0.995), so no rollout dispersion was measured for them.

### A.2 Deviations from `stage-a-plan.md`

1. **Basis and checkpoints.** The plan fixes a 4-sensor 3,2,3,2 basis and T6.5 `ANFIS` checkpoints. This run uses the `constrained_t3` preset described above.
2. **Latents.** The plan names `stage_a_merged`. This run passes `--latents-dir` pointing at `stage_a_s2_optibfm_anfis_rela_merged`.
3. **Soft FB backbone.** The plan names `walker_s4_580000.pt`. The S2 `Soft FB (z_r)` latents come from `walker-softfb-min-b512-s4/checkpoints/900000.pt`. The earlier `stage-a-s2` and `stage-a-optibfm` manifests record `walker_s4_580000.pt`, so those runs projected S2 latents on the older backbone, contrary to what the 2026-12-24 report stated. This run projects them on 900000.pt.
4. **View A chart.** A 2D plane through the origin meets the sphere only in a circle, so View A is an exact 2D geodesic normal chart.
5. **Retention statistic.** Retention is a ratio of paired env-seed means over seeds 25 to 34 with a bootstrap over env seeds, averaging the 10 latents first.
6. **Inconclusive vs falsified.** `solvers.rq1_verdict` falsifies a cell only when cosine is at or below the null threshold or retention is below 0.75. A cell that passes both but misses the $r^2$ or retention bar is `inconclusive`.
7. **RQ2B draws.** 10 uniform random-$k$ draws, 5 mass-matched draws, and 1 SVD control per latent.
8. **Secondary Elastic-Net and group lasso.** Columns of $M$ are standardized. Results are in `linear_probe.csv`. Primary gates use Ridge only.
9. **Stage B primary methods.** `Frozen FB (z_r)`, `BLS`, and `ANFIS (sep-CMA-ES)` (`config.GATE_PRIMARY_METHODS`).

## Appendix B: Pre-registered diagnostic tables

### B.1 RQ1 at $\rho_{\text{task}}$ `[pre-registered]`

Null 95th percentile thresholds at $\rho_{\text{task}}$, 100 random vectors per task:

| Task | Standard $\cos$ | Standard $r^2$ | Soft $\cos$ | Soft $r^2$ |
|---|---:|---:|---:|---:|
| `stand` | 0.764 | 0.187 | 0.748 | 0.183 |
| `walk` | 0.774 | 0.155 | 0.780 | 0.166 |
| `run` | 0.830 | 0.159 | 0.790 | 0.163 |
| `flip` | 0.760 | 0.182 | 0.738 | 0.169 |

<details markdown="1">
<summary>RQ1 at the shared norm budget, all 36 cells</summary>

| Task | Method | Median $\cos$ | Median $r^2$ | Oracle $r^2$ | $J_{\text{base}}$ | $J_{\text{proj}}$ | Retention [95% CI] | Verdict |
|---|---|---:|---:|---:|---:|---:|---|---|
| `stand` | `Frozen FB (z_r)` | 0.999 | 0.234 | 0.526 | 549.9 | 506.2 | 0.921 [0.869, 0.962] | confirmed |
| `stand` | `BLS` | 0.996 | 0.199 | 0.585 | 598.2 | 604.8 | 1.011 [0.960, 1.072] | confirmed |
| `stand` | `ANFIS (sep-CMA-ES)` | 1.000 | 0.603 | 0.746 | 808.3 | 799.3 | 0.989 [0.955, 1.018] | confirmed |
| `stand` | `Soft FB (z_r)` | 1.000 | 0.311 | 0.698 | 697.9 | 658.2 | 0.943 [0.879, 1.023] | confirmed |
| `stand` | `OpTI-BFM (TS)` | 0.992 | 0.192 | 0.444 | 476.1 | 516.3 | 1.084 [0.997, 1.187] | confirmed |
| `stand` | `OpTI-BFM (UCB)` | 0.987 | 0.199 | 0.430 | 508.3 | 511.2 | 1.006 [0.943, 1.086] | confirmed |
| `stand` | `LoLA (z)` | 0.843 | 0.216 | 0.399 | 795.4 | 679.4 | 0.854 [0.813, 0.895] | inconclusive |
| `stand` | `ReLA (z)` | 0.774 | 0.188 | 0.369 | 753.6 | 627.1 | 0.832 [0.785, 0.879] | inconclusive |
| `stand` | `CMA-ES (z)` | 0.843 | 0.130 | 0.308 | 853.1 | 621.7 | 0.729 [0.686, 0.769] | falsified |
| `walk` | `Frozen FB (z_r)` | 1.000 | 0.312 | 0.668 | 323.3 | 315.3 | 0.975 [0.756, 1.239] | inconclusive |
| `walk` | `BLS` | 0.998 | 0.291 | 0.685 | 295.9 | 312.2 | 1.055 [0.849, 1.314] | inconclusive |
| `walk` | `ANFIS (sep-CMA-ES)` | 1.000 | 0.499 | 0.710 | 630.5 | 629.9 | 0.999 [0.937, 1.051] | confirmed |
| `walk` | `Soft FB (z_r)` | 1.000 | 0.299 | 0.704 | 414.3 | 416.1 | 1.004 [0.907, 1.114] | confirmed |
| `walk` | `OpTI-BFM (TS)` | 0.987 | 0.263 | 0.608 | 453.5 | 406.8 | 0.897 [0.801, 0.990] | inconclusive |
| `walk` | `OpTI-BFM (UCB)` | 0.982 | 0.266 | 0.601 | 442.7 | 433.1 | 0.978 [0.903, 1.066] | confirmed |
| `walk` | `LoLA (z)` | 0.867 | 0.183 | 0.415 | 773.0 | 479.7 | 0.621 [0.586, 0.663] | falsified |
| `walk` | `ReLA (z)` | 0.694 | 0.110 | 0.266 | 856.9 | 437.6 | 0.511 [0.466, 0.549] | falsified |
| `walk` | `CMA-ES (z)` | 0.878 | 0.158 | 0.380 | 771.7 | 454.7 | 0.589 [0.462, 0.713] | falsified |
| `run` | `Frozen FB (z_r)` | 1.000 | 0.222 | 0.581 | 117.7 | 125.0 | 1.062 [0.870, 1.370] | confirmed |
| `run` | `BLS` | 0.998 | 0.175 | 0.619 | 93.0 | 113.8 | 1.223 [0.997, 1.484] | confirmed |
| `run` | `ANFIS (sep-CMA-ES)` | 1.000 | 0.537 | 0.721 | 215.1 | 215.2 | 1.001 [0.977, 1.028] | confirmed |
| `run` | `Soft FB (z_r)` | 1.000 | 0.239 | 0.687 | 177.0 | 181.5 | 1.026 [0.975, 1.078] | confirmed |
| `run` | `OpTI-BFM (TS)` | 0.985 | 0.238 | 0.575 | 167.3 | 193.7 | 1.158 [1.057, 1.341] | confirmed |
| `run` | `OpTI-BFM (UCB)` | 0.985 | 0.241 | 0.573 | 178.1 | 190.3 | 1.068 [0.999, 1.165] | confirmed |
| `run` | `LoLA (z)` | 0.873 | 0.185 | 0.423 | 291.5 | 189.3 | 0.649 [0.602, 0.698] | falsified |
| `run` | `ReLA (z)` | 0.703 | 0.117 | 0.275 | 273.2 | 165.6 | 0.606 [0.554, 0.652] | falsified |
| `run` | `CMA-ES (z)` | 0.897 | 0.159 | 0.401 | 274.3 | 186.0 | 0.678 [0.602, 0.750] | falsified |
| `flip` | `Frozen FB (z_r)` | 0.999 | 0.322 | 0.660 | 314.5 | 310.2 | 0.986 [0.959, 1.015] | confirmed |
| `flip` | `BLS` | 0.998 | 0.320 | 0.692 | 351.0 | 321.2 | 0.915 [0.817, 0.991] | inconclusive |
| `flip` | `ANFIS (sep-CMA-ES)` | 1.000 | 0.502 | 0.725 | 494.7 | 490.8 | 0.992 [0.966, 1.021] | confirmed |
| `flip` | `Soft FB (z_r)` | 1.000 | 0.379 | 0.705 | 288.5 | 274.5 | 0.952 [0.855, 1.069] | confirmed |
| `flip` | `OpTI-BFM (TS)` | 0.950 | 0.237 | 0.529 | 368.0 | 281.2 | 0.764 [0.720, 0.812] | inconclusive |
| `flip` | `OpTI-BFM (UCB)` | 0.948 | 0.238 | 0.527 | 357.4 | 287.6 | 0.805 [0.769, 0.840] | inconclusive |
| `flip` | `LoLA (z)` | 0.754 | 0.167 | 0.346 | 502.1 | 343.7 | 0.684 [0.650, 0.713] | falsified |
| `flip` | `ReLA (z)` | 0.789 | 0.252 | 0.436 | 481.9 | 390.7 | 0.811 [0.755, 0.858] | inconclusive |
| `flip` | `CMA-ES (z)` | 0.830 | 0.227 | 0.435 | 553.4 | 395.3 | 0.714 [0.696, 0.734] | falsified |

</details>

Stage B gate counts (`verdicts.json`): tasks beating the null are 4 for `Frozen FB`, `BLS`, `ANFIS`, `Soft FB`, and both `OpTI-BFM` variants, 3 for `LoLA (z)`, and 2 for `ReLA (z)` and `CMA-ES (z)`. `rq1_primary_ok = true`, `rq2b_tasks_passing = 0`, `proceed_to_stage_b = false`.

#### Relaxation points ($2\rho_{\text{task}}$ and $\alpha = 10^{-5}$)

<details markdown="1">
<summary>Doubled budget, all 36 cells</summary>

| Task | Method | Median $\cos$ | Null p95 $\cos$ | Median $r^2$ | Null p95 $r^2$ | Median norm | Retention [95% CI] | Verdict |
|---|---|---:|---:|---:|---:|---:|---|---|
| `stand` | `Frozen FB (z_r)` | 1.000 | 0.845 | 0.145 | 0.141 | 445.3 | 0.927 [0.820, 1.023] | inconclusive |
| `stand` | `BLS` | 0.998 | 0.845 | 0.097 | 0.141 | 445.3 | 0.999 [0.945, 1.060] | inconclusive |
| `stand` | `ANFIS (sep-CMA-ES)` | 1.000 | 0.845 | 0.603 | 0.141 | 118.6 | 0.989 [0.955, 1.018] | confirmed |
| `stand` | `Soft FB (z_r)` | 1.000 | 0.842 | 0.164 | 0.119 | 445.3 | 0.912 [0.817, 1.010] | inconclusive |
| `stand` | `OpTI-BFM (TS)` | 0.997 | 0.845 | 0.109 | 0.141 | 445.3 | 1.030 [0.988, 1.079] | inconclusive |
| `stand` | `OpTI-BFM (UCB)` | 0.993 | 0.845 | 0.110 | 0.141 | 445.3 | 0.974 [0.898, 1.064] | inconclusive |
| `stand` | `LoLA (z)` | 0.891 | 0.845 | 0.145 | 0.141 | 445.3 | 0.902 [0.883, 0.923] | confirmed |
| `stand` | `ReLA (z)` | 0.835 | 0.845 | 0.125 | 0.141 | 445.3 | 0.865 [0.807, 0.926] | falsified |
| `stand` | `CMA-ES (z)` | 0.891 | 0.845 | 0.086 | 0.141 | 445.3 | 0.732 [0.686, 0.779] | falsified |
| `walk` | `Frozen FB (z_r)` | 1.000 | 0.865 | 0.196 | 0.109 | 575.8 | 0.945 [0.759, 1.186] | inconclusive |
| `walk` | `BLS` | 0.999 | 0.865 | 0.192 | 0.109 | 575.8 | 1.035 [0.840, 1.258] | inconclusive |
| `walk` | `ANFIS (sep-CMA-ES)` | 1.000 | 0.865 | 0.493 | 0.109 | 202.2 | 0.998 [0.936, 1.051] | confirmed |
| `walk` | `Soft FB (z_r)` | 1.000 | 0.855 | 0.195 | 0.109 | 513.4 | 1.035 [0.977, 1.094] | confirmed |
| `walk` | `OpTI-BFM (TS)` | 0.995 | 0.865 | 0.155 | 0.109 | 575.8 | 0.948 [0.823, 1.056] | inconclusive |
| `walk` | `OpTI-BFM (UCB)` | 0.993 | 0.865 | 0.155 | 0.109 | 575.8 | 1.034 [0.964, 1.111] | confirmed |
| `walk` | `LoLA (z)` | 0.909 | 0.865 | 0.113 | 0.109 | 575.8 | 0.695 [0.661, 0.725] | falsified |
| `walk` | `ReLA (z)` | 0.810 | 0.865 | 0.081 | 0.109 | 575.8 | 0.550 [0.511, 0.594] | falsified |
| `walk` | `CMA-ES (z)` | 0.915 | 0.865 | 0.098 | 0.109 | 575.8 | 0.674 [0.564, 0.774] | falsified |
| `run` | `Frozen FB (z_r)` | 1.000 | 0.903 | 0.125 | 0.102 | 625.8 | 0.853 [0.650, 1.120] | inconclusive |
| `run` | `BLS` | 0.999 | 0.903 | 0.094 | 0.102 | 625.8 | 1.031 [0.858, 1.240] | inconclusive |
| `run` | `ANFIS (sep-CMA-ES)` | 1.000 | 0.903 | 0.537 | 0.102 | 105.3 | 1.001 [0.977, 1.028] | confirmed |
| `run` | `Soft FB (z_r)` | 1.000 | 0.860 | 0.147 | 0.097 | 513.3 | 0.954 [0.899, 1.013] | confirmed |
| `run` | `OpTI-BFM (TS)` | 0.995 | 0.903 | 0.133 | 0.102 | 625.8 | 1.143 [1.047, 1.307] | confirmed |
| `run` | `OpTI-BFM (UCB)` | 0.995 | 0.903 | 0.134 | 0.102 | 625.8 | 1.060 [0.977, 1.180] | confirmed |
| `run` | `LoLA (z)` | 0.914 | 0.903 | 0.114 | 0.102 | 625.8 | 0.742 [0.694, 0.787] | falsified |
| `run` | `ReLA (z)` | 0.809 | 0.903 | 0.086 | 0.102 | 625.8 | 0.672 [0.614, 0.718] | falsified |
| `run` | `CMA-ES (z)` | 0.936 | 0.903 | 0.097 | 0.102 | 625.8 | 0.724 [0.652, 0.790] | falsified |
| `flip` | `Frozen FB (z_r)` | 1.000 | 0.842 | 0.217 | 0.130 | 435.2 | 0.998 [0.930, 1.062] | confirmed |
| `flip` | `BLS` | 0.999 | 0.842 | 0.202 | 0.130 | 435.2 | 0.939 [0.882, 0.995] | confirmed |
| `flip` | `ANFIS (sep-CMA-ES)` | 1.000 | 0.842 | 0.445 | 0.130 | 330.4 | 0.965 [0.919, 1.005] | confirmed |
| `flip` | `Soft FB (z_r)` | 1.000 | 0.819 | 0.243 | 0.116 | 435.2 | 0.928 [0.795, 1.058] | inconclusive |
| `flip` | `OpTI-BFM (TS)` | 0.975 | 0.842 | 0.134 | 0.130 | 435.2 | 0.907 [0.879, 0.936] | confirmed |
| `flip` | `OpTI-BFM (UCB)` | 0.974 | 0.842 | 0.133 | 0.130 | 435.2 | 0.927 [0.902, 0.954] | confirmed |
| `flip` | `LoLA (z)` | 0.827 | 0.842 | 0.118 | 0.130 | 435.2 | 0.711 [0.665, 0.756] | falsified |
| `flip` | `ReLA (z)` | 0.842 | 0.842 | 0.172 | 0.130 | 435.2 | 0.885 [0.836, 0.942] | falsified |
| `flip` | `CMA-ES (z)` | 0.879 | 0.842 | 0.151 | 0.130 | 435.2 | 0.756 [0.720, 0.799] | inconclusive |

</details>

<details markdown="1">
<summary>Weak regularization, all 36 cells</summary>

| Task | Method | Median $\cos$ | Null p95 $\cos$ | Median $r^2$ | Null p95 $r^2$ | Median norm | Retention [95% CI] | Verdict |
|---|---|---:|---:|---:|---:|---:|---|---|
| `stand` | `Frozen FB (z_r)` | 0.999 | 0.986 | 0.181 | 0.033 | 337.2 | 0.987 [0.938, 1.042] | confirmed |
| `stand` | `BLS` | 0.999 | 0.986 | 0.070 | 0.033 | 583.9 | 1.005 [0.938, 1.070] | confirmed |
| `stand` | `ANFIS (sep-CMA-ES)` | 1.000 | 0.986 | 0.607 | 0.033 | 103.7 | 1.001 [0.971, 1.028] | confirmed |
| `stand` | `Soft FB (z_r)` | 1.000 | 0.982 | 0.277 | 0.028 | 254.6 | 0.894 [0.778, 1.007] | inconclusive |
| `stand` | `OpTI-BFM (TS)` | 0.998 | 0.986 | 0.075 | 0.033 | 656.3 | 1.151 [1.076, 1.251] | confirmed |
| `stand` | `OpTI-BFM (UCB)` | 0.997 | 0.986 | 0.055 | 0.033 | 814.7 | 0.979 [0.908, 1.067] | confirmed |
| `stand` | `LoLA (z)` | 0.984 | 0.986 | 0.029 | 0.033 | 2120.1 | 0.945 [0.899, 0.989] | falsified |
| `stand` | `ReLA (z)` | 0.974 | 0.986 | 0.023 | 0.033 | 2629.6 | 0.878 [0.850, 0.910] | falsified |
| `stand` | `CMA-ES (z)` | 0.989 | 0.986 | 0.021 | 0.033 | 2153.0 | 0.944 [0.890, 0.996] | inconclusive |
| `walk` | `Frozen FB (z_r)` | 1.000 | 0.987 | 0.297 | 0.030 | 319.6 | 0.937 [0.785, 1.093] | inconclusive |
| `walk` | `BLS` | 0.999 | 0.987 | 0.225 | 0.030 | 445.3 | 1.039 [0.848, 1.308] | inconclusive |
| `walk` | `ANFIS (sep-CMA-ES)` | 1.000 | 0.987 | 0.512 | 0.030 | 150.7 | 1.013 [0.936, 1.109] | confirmed |
| `walk` | `Soft FB (z_r)` | 1.000 | 0.984 | 0.322 | 0.026 | 247.1 | 1.034 [0.930, 1.216] | confirmed |
| `walk` | `OpTI-BFM (TS)` | 0.998 | 0.987 | 0.114 | 0.030 | 835.3 | 1.036 [0.965, 1.103] | confirmed |
| `walk` | `OpTI-BFM (UCB)` | 0.998 | 0.987 | 0.093 | 0.030 | 940.5 | 1.034 [0.965, 1.112] | confirmed |
| `walk` | `LoLA (z)` | 0.987 | 0.987 | 0.031 | 0.030 | 2250.0 | 0.922 [0.882, 0.963] | falsified |
| `walk` | `ReLA (z)` | 0.976 | 0.987 | 0.024 | 0.030 | 2715.9 | 0.907 [0.869, 0.950] | falsified |
| `walk` | `CMA-ES (z)` | 0.984 | 0.987 | 0.023 | 0.030 | 2339.4 | 0.868 [0.779, 0.945] | falsified |
| `run` | `Frozen FB (z_r)` | 1.000 | 0.987 | 0.226 | 0.032 | 312.8 | 0.973 [0.832, 1.207] | inconclusive |
| `run` | `BLS` | 0.999 | 0.987 | 0.115 | 0.032 | 493.5 | 1.157 [0.866, 1.477] | confirmed |
| `run` | `ANFIS (sep-CMA-ES)` | 1.000 | 0.987 | 0.540 | 0.032 | 96.2 | 0.995 [0.916, 1.067] | confirmed |
| `run` | `Soft FB (z_r)` | 1.000 | 0.984 | 0.281 | 0.025 | 232.0 | 0.964 [0.883, 1.046] | confirmed |
| `run` | `OpTI-BFM (TS)` | 0.998 | 0.987 | 0.103 | 0.032 | 850.7 | 1.146 [1.062, 1.265] | confirmed |
| `run` | `OpTI-BFM (UCB)` | 0.998 | 0.987 | 0.100 | 0.032 | 856.4 | 0.992 [0.916, 1.071] | confirmed |
| `run` | `LoLA (z)` | 0.986 | 0.987 | 0.035 | 0.032 | 2234.2 | 0.930 [0.854, 1.005] | falsified |
| `run` | `ReLA (z)` | 0.970 | 0.987 | 0.028 | 0.032 | 2870.9 | 0.923 [0.853, 0.986] | falsified |
| `run` | `CMA-ES (z)` | 0.986 | 0.987 | 0.028 | 0.032 | 2007.7 | 0.937 [0.876, 0.995] | falsified |
| `flip` | `Frozen FB (z_r)` | 1.000 | 0.988 | 0.267 | 0.029 | 331.8 | 0.960 [0.912, 0.998] | confirmed |
| `flip` | `BLS` | 0.999 | 0.988 | 0.196 | 0.029 | 452.3 | 0.990 [0.933, 1.056] | confirmed |
| `flip` | `ANFIS (sep-CMA-ES)` | 1.000 | 0.988 | 0.495 | 0.029 | 238.9 | 0.985 [0.960, 1.011] | confirmed |
| `flip` | `Soft FB (z_r)` | 1.000 | 0.982 | 0.345 | 0.027 | 237.4 | 0.902 [0.773, 1.050] | inconclusive |
| `flip` | `OpTI-BFM (TS)` | 0.995 | 0.988 | 0.053 | 0.029 | 1184.8 | 0.995 [0.935, 1.049] | confirmed |
| `flip` | `OpTI-BFM (UCB)` | 0.996 | 0.988 | 0.052 | 0.029 | 1193.8 | 1.017 [0.950, 1.083] | confirmed |
| `flip` | `LoLA (z)` | 0.981 | 0.988 | 0.021 | 0.029 | 2817.8 | 0.964 [0.921, 1.006] | falsified |
| `flip` | `ReLA (z)` | 0.983 | 0.988 | 0.029 | 0.029 | 2640.6 | 1.014 [0.973, 1.051] | falsified |
| `flip` | `CMA-ES (z)` | 0.981 | 0.988 | 0.028 | 0.029 | 2525.9 | 0.954 [0.919, 0.996] | falsified |

</details>

### B.2 RQ2A reachability (online `ANFIS` vs direct-$z$ targets) `[pre-registered]`

Gap is $J_{\text{target}} - J_{\text{ANFIS}}$. Learned recovery is $(J_{\text{proj}} - J_{\text{ANFIS}}) / \text{gap}$, with $J_{\text{proj}}$ rolled out in each seed's learned basis.

| Task | Target | $J_{\text{ANFIS}}$ | $J_{\text{target}}$ | Gap [95% CI] | $J_{\text{proj}}$ fixed | $J_{\text{proj}}$ learned | Learned recovery | Verdict |
|---|---|---:|---:|---|---:|---:|---:|---|
| `stand` | `LoLA (z)` | 808.3 | 795.4 | $-12.9$ [$-32.8$, $+6.2$] | 679.4 | 694.1 | n/a | no_significant_gap |
| `stand` | `ReLA (z)` | 808.3 | 753.6 | $-54.7$ [$-86.7$, $-21.3$] | 627.1 | 635.7 | n/a | no_significant_gap |
| `stand` | `CMA-ES (z)` | 808.3 | 853.1 | $+44.8$ [$+10.2$, $+73.4$] | 621.7 | 644.8 | $-364.8\%$ | basis_norm_limit |
| `walk` | `LoLA (z)` | 630.5 | 773.0 | $+142.6$ [$+107.3$, $+178.7$] | 479.7 | 519.2 | $-78.0\%$ | basis_norm_limit |
| `walk` | `ReLA (z)` | 630.5 | 856.9 | $+226.5$ [$+183.5$, $+269.8$] | 437.6 | 486.6 | $-63.5\%$ | basis_norm_limit |
| `walk` | `CMA-ES (z)` | 630.5 | 771.7 | $+141.2$ [$+119.2$, $+164.0$] | 454.7 | 488.9 | $-100.2\%$ | basis_norm_limit |
| `run` | `LoLA (z)` | 215.1 | 291.5 | $+76.4$ [$+60.8$, $+91.2$] | 189.3 | 184.2 | $-40.4\%$ | basis_norm_limit |
| `run` | `ReLA (z)` | 215.1 | 273.2 | $+58.1$ [$+47.7$, $+69.6$] | 165.6 | 170.6 | $-76.6\%$ | basis_norm_limit |
| `run` | `CMA-ES (z)` | 215.1 | 274.3 | $+59.2$ [$+40.5$, $+77.3$] | 186.0 | 178.5 | $-61.8\%$ | basis_norm_limit |
| `flip` | `LoLA (z)` | 494.7 | 502.1 | $+7.4$ [$-4.6$, $+19.4$] | 343.7 | 378.4 | n/a | no_significant_gap |
| `flip` | `ReLA (z)` | 494.7 | 481.9 | $-12.8$ [$-34.5$, $+8.4$] | 390.7 | 402.9 | n/a | no_significant_gap |
| `flip` | `CMA-ES (z)` | 494.7 | 553.4 | $+58.7$ [$+36.7$, $+77.0$] | 395.3 | 446.8 | $-81.7\%$ | basis_norm_limit |

### B.3 RQ2B rule transplant `[pre-registered]`

| Task | Target | Top-6 $\text{Rec}$ [95% CI] | Uniform-6 | Mass-6 | SVD-6 | Top minus uniform | Top minus mass | Top minus SVD |
|---|---|---|---:|---:|---:|---|---|---|
| `stand` | `LoLA (z)` | 0.281 [0.034, 0.517] | 0.081 | 0.238 | 0.151 | 0.200 [0.103, 0.288] | 0.043 [$-0.042$, 0.131] | 0.130 [$-0.051$, 0.279] |
| `walk` | `LoLA (z)` | $-0.956$ [$-3.422$, $-0.295$] | $-0.190$ | $-0.620$ | 0.000 | $-0.765$ [$-2.185$, $-0.342$] | $-0.336$ [$-0.909$, $-0.169$] | $-0.956$ [$-3.422$, $-0.295$] |
| `run` | `LoLA (z)` | $-0.769$ [$-1.195$, $-0.482$] | $-0.140$ | $-0.595$ | 0.000 | $-0.629$ [$-0.847$, $-0.443$] | $-0.173$ [$-0.247$, $-0.104$] | $-0.769$ [$-1.195$, $-0.482$] |
| `flip` | `CMA-ES (z)` | $-0.938$ [$-1.716$, $-0.448$] | $-0.054$ | 0.118 | 0.000 | $-0.884$ [$-1.380$, $-0.604$] | $-1.056$ [$-1.524$, $-0.790$] | $-0.938$ [$-1.716$, $-0.448$] |

Number of latents whose SVD control is identical to the source latent (cosine target at or below the source cosine) `(post-hoc / descriptive)`:

| Task | $k = 1$ | $k = 3$ | $k = 6$ |
|---|---:|---:|---:|
| `stand` | 1 of 10 | 1 of 10 | 5 of 10 |
| `walk` | 5 of 10 | 7 of 10 | 10 of 10 |
| `run` | 6 of 10 | 10 of 10 | 10 of 10 |
| `flip` | 4 of 10 | 6 of 10 | 10 of 10 |

<details markdown="1">
<summary>RQ2B recovery for every $k$ and condition</summary>

| Task | $k$ | Condition | $\text{Rec}$ [95% CI] | $\cos$ to target | Top minus condition [95% CI] |
|---|---:|---|---|---:|---|
| `stand` | 1 | top | 0.199 [$-0.084$, 0.447] | 0.752 | n/a |
| `stand` | 1 | uniform | 0.159 [0.064, 0.226] | 0.695 | 0.040 [$-0.221$, 0.265] |
| `stand` | 1 | mass | 0.204 [0.025, 0.370] | 0.726 | $-0.006$ [$-0.173$, 0.153] |
| `stand` | 1 | svd | 0.333 [0.125, 0.534] | 0.752 | $-0.134$ [$-0.338$, 0.071] |
| `stand` | 3 | top | 0.171 [$-0.267$, 0.564] | 0.788 | n/a |
| `stand` | 3 | uniform | 0.197 [0.017, 0.339] | 0.705 | $-0.026$ [$-0.383$, 0.264] |
| `stand` | 3 | mass | 0.202 [$-0.065$, 0.456] | 0.790 | $-0.031$ [$-0.245$, 0.146] |
| `stand` | 3 | svd | 0.317 [0.090, 0.499] | 0.793 | $-0.147$ [$-0.557$, 0.180] |
| `stand` | 6 | top | 0.281 [0.034, 0.517] | 0.698 | n/a |
| `stand` | 6 | uniform | 0.081 [$-0.114$, 0.251] | 0.705 | 0.200 [0.103, 0.288] |
| `stand` | 6 | mass | 0.238 [0.004, 0.508] | 0.776 | 0.043 [$-0.042$, 0.131] |
| `stand` | 6 | svd | 0.151 [$-0.116$, 0.374] | 0.734 | 0.130 [$-0.051$, 0.279] |
| `walk` | 1 | top | 0.036 [$-0.997$, 0.320] | 0.754 | n/a |
| `walk` | 1 | uniform | 0.009 [$-0.678$, 0.255] | 0.768 | 0.026 [$-0.461$, 0.268] |
| `walk` | 1 | mass | $-0.364$ [$-1.698$, 0.011] | 0.770 | 0.400 [0.232, 0.765] |
| `walk` | 1 | svd | $-0.208$ [$-1.007$, 0.075] | 0.789 | 0.243 [$-0.253$, 0.538] |
| `walk` | 3 | top | $-0.166$ [$-1.694$, 0.268] | 0.569 | n/a |
| `walk` | 3 | uniform | $-0.208$ [$-1.273$, 0.086] | 0.763 | 0.042 [$-0.485$, 0.239] |
| `walk` | 3 | mass | $-0.247$ [$-1.716$, 0.131] | 0.597 | 0.081 [$-0.122$, 0.256] |
| `walk` | 3 | svd | $-0.167$ [$-0.783$, 0.099] | 0.792 | 0.001 [$-1.134$, 0.414] |
| `walk` | 6 | top | $-0.956$ [$-3.422$, $-0.295$] | 0.281 | n/a |
| `walk` | 6 | uniform | $-0.190$ [$-1.336$, 0.109] | 0.758 | $-0.765$ [$-2.185$, $-0.342$] |
| `walk` | 6 | mass | $-0.620$ [$-2.559$, $-0.090$] | 0.436 | $-0.336$ [$-0.909$, $-0.169$] |
| `walk` | 6 | svd | 0.000 [0.000, 0.000] | 0.769 | $-0.956$ [$-3.422$, $-0.295$] |
| `run` | 1 | top | 0.070 [$-0.308$, 0.345] | 0.693 | n/a |
| `run` | 1 | uniform | $-0.137$ [$-0.333$, 0.027] | 0.728 | 0.208 [$-0.069$, 0.441] |
| `run` | 1 | mass | $-0.082$ [$-0.307$, 0.121] | 0.745 | 0.152 [$-0.134$, 0.425] |
| `run` | 1 | svd | $-0.140$ [$-0.327$, 0.028] | 0.746 | 0.210 [$-0.194$, 0.522] |
| `run` | 3 | top | $-0.281$ [$-0.626$, $-0.035$] | 0.585 | n/a |
| `run` | 3 | uniform | $-0.033$ [$-0.271$, 0.176] | 0.719 | $-0.248$ [$-0.467$, $-0.061$] |
| `run` | 3 | mass | $-0.251$ [$-0.507$, $-0.033$] | 0.623 | $-0.031$ [$-0.220$, 0.133] |
| `run` | 3 | svd | 0.000 [$-0.000$, 0.000] | 0.730 | $-0.281$ [$-0.626$, $-0.035$] |
| `run` | 6 | top | $-0.769$ [$-1.195$, $-0.482$] | 0.301 | n/a |
| `run` | 6 | uniform | $-0.140$ [$-0.413$, 0.065] | 0.716 | $-0.629$ [$-0.847$, $-0.443$] |
| `run` | 6 | mass | $-0.595$ [$-0.971$, $-0.340$] | 0.448 | $-0.173$ [$-0.247$, $-0.104$] |
| `run` | 6 | svd | 0.000 [$-0.000$, 0.000] | 0.730 | $-0.769$ [$-1.195$, $-0.482$] |
| `flip` | 1 | top | $-0.060$ [$-0.349$, 0.157] | 0.803 | n/a |
| `flip` | 1 | uniform | $-0.138$ [$-0.358$, 0.005] | 0.816 | 0.078 [$-0.071$, 0.227] |
| `flip` | 1 | mass | $-0.053$ [$-0.337$, 0.169] | 0.827 | $-0.007$ [$-0.112$, 0.088] |
| `flip` | 1 | svd | $-0.075$ [$-0.319$, 0.067] | 0.829 | 0.015 [$-0.187$, 0.214] |
| `flip` | 3 | top | 0.053 [$-0.373$, 0.386] | 0.762 | n/a |
| `flip` | 3 | uniform | $-0.146$ [$-0.491$, 0.066] | 0.815 | 0.199 [$-0.070$, 0.428] |
| `flip` | 3 | mass | 0.126 [$-0.199$, 0.393] | 0.782 | $-0.073$ [$-0.337$, 0.162] |
| `flip` | 3 | svd | $-0.006$ [$-0.113$, 0.095] | 0.831 | 0.059 [$-0.394$, 0.407] |
| `flip` | 6 | top | $-0.938$ [$-1.716$, $-0.448$] | 0.598 | n/a |
| `flip` | 6 | uniform | $-0.054$ [$-0.361$, 0.178] | 0.811 | $-0.884$ [$-1.380$, $-0.604$] |
| `flip` | 6 | mass | 0.118 [$-0.258$, 0.365] | 0.747 | $-1.056$ [$-1.524$, $-0.790$] |
| `flip` | 6 | svd | 0.000 [0.000, 0.000] | 0.816 | $-0.938$ [$-1.716$, $-0.448$] |

</details>

<details markdown="1">
<summary>In-basis eligibility pairs</summary>

| Task | Source | Target | In-basis gap [95% CI] | Eligible |
|---|---|---|---|---|
| `stand` | `Frozen FB (z_r)` | `LoLA (z)` | $+173.1$ [$+126.0$, $+229.7$] | yes |
| `stand` | `ANFIS (sep-CMA-ES)` | `LoLA (z)` | $-119.9$ [$-157.0$, $-85.5$] | no |
| `stand` | `Frozen FB (z_r)` | `ReLA (z)` | $+120.8$ [$+56.8$, $+190.8$] | yes |
| `stand` | `ANFIS (sep-CMA-ES)` | `ReLA (z)` | $-172.2$ [$-208.2$, $-134.1$] | no |
| `stand` | `Frozen FB (z_r)` | `CMA-ES (z)` | $+115.5$ [$+71.4$, $+161.9$] | yes |
| `stand` | `ANFIS (sep-CMA-ES)` | `CMA-ES (z)` | $-177.6$ [$-217.5$, $-141.6$] | no |
| `walk` | `Frozen FB (z_r)` | `LoLA (z)` | $+164.4$ [$+71.0$, $+245.5$] | yes |
| `walk` | `ANFIS (sep-CMA-ES)` | `LoLA (z)` | $-150.2$ [$-207.3$, $-74.6$] | no |
| `walk` | `Frozen FB (z_r)` | `ReLA (z)` | $+122.3$ [$+37.9$, $+190.2$] | yes |
| `walk` | `ANFIS (sep-CMA-ES)` | `ReLA (z)` | $-192.3$ [$-251.2$, $-119.1$] | no |
| `walk` | `Frozen FB (z_r)` | `CMA-ES (z)` | $+139.5$ [$+58.6$, $+231.9$] | yes |
| `walk` | `ANFIS (sep-CMA-ES)` | `CMA-ES (z)` | $-175.2$ [$-275.6$, $-70.5$] | no |
| `run` | `Frozen FB (z_r)` | `LoLA (z)` | $+64.3$ [$+51.3$, $+76.8$] | yes |
| `run` | `ANFIS (sep-CMA-ES)` | `LoLA (z)` | $-25.9$ [$-45.9$, $-6.5$] | no |
| `run` | `Frozen FB (z_r)` | `ReLA (z)` | $+40.6$ [$+16.7$, $+59.7$] | yes |
| `run` | `ANFIS (sep-CMA-ES)` | `ReLA (z)` | $-49.6$ [$-64.8$, $-33.8$] | no |
| `run` | `Frozen FB (z_r)` | `CMA-ES (z)` | $+61.0$ [$+42.6$, $+80.4$] | yes |
| `run` | `ANFIS (sep-CMA-ES)` | `CMA-ES (z)` | $-29.2$ [$-55.7$, $-5.2$] | no |
| `flip` | `Frozen FB (z_r)` | `LoLA (z)` | $+33.5$ [$+2.1$, $+72.8$] | yes |
| `flip` | `ANFIS (sep-CMA-ES)` | `LoLA (z)` | $-147.1$ [$-159.3$, $-135.8$] | no |
| `flip` | `Frozen FB (z_r)` | `ReLA (z)` | $+80.5$ [$+49.5$, $+108.8$] | yes |
| `flip` | `ANFIS (sep-CMA-ES)` | `ReLA (z)` | $-100.1$ [$-131.0$, $-75.3$] | no |
| `flip` | `Frozen FB (z_r)` | `CMA-ES (z)` | $+85.2$ [$+61.2$, $+113.8$] | yes |
| `flip` | `ANFIS (sep-CMA-ES)` | `CMA-ES (z)` | $-95.5$ [$-112.8$, $-78.4$] | no |

</details>

<details markdown="1">
<summary>Unprojected pre-check pairs</summary>

| Task | Source | Target | Unprojected gap [95% CI] | Eligible |
|---|---|---|---|---|
| `stand` | `Frozen FB (z_r)` | `LoLA (z)` | $+245.5$ [$+204.3$, $+301.9$] | yes |
| `stand` | `Frozen FB (z_r)` | `ReLA (z)` | $+203.6$ [$+146.2$, $+273.2$] | yes |
| `stand` | `Frozen FB (z_r)` | `CMA-ES (z)` | $+303.2$ [$+261.0$, $+354.1$] | yes |
| `stand` | `ANFIS (sep-CMA-ES)` | `LoLA (z)` | $-12.9$ [$-32.8$, $+6.2$] | no |
| `stand` | `ANFIS (sep-CMA-ES)` | `ReLA (z)` | $-54.7$ [$-86.7$, $-21.3$] | no |
| `stand` | `ANFIS (sep-CMA-ES)` | `CMA-ES (z)` | $+44.8$ [$+10.2$, $+73.4$] | yes |
| `walk` | `Frozen FB (z_r)` | `LoLA (z)` | $+449.8$ [$+371.4$, $+536.3$] | yes |
| `walk` | `Frozen FB (z_r)` | `ReLA (z)` | $+533.7$ [$+439.3$, $+639.1$] | yes |
| `walk` | `Frozen FB (z_r)` | `CMA-ES (z)` | $+448.5$ [$+346.6$, $+561.1$] | yes |
| `walk` | `ANFIS (sep-CMA-ES)` | `LoLA (z)` | $+142.6$ [$+107.3$, $+178.7$] | yes |
| `walk` | `ANFIS (sep-CMA-ES)` | `ReLA (z)` | $+226.5$ [$+183.5$, $+269.8$] | yes |
| `walk` | `ANFIS (sep-CMA-ES)` | `CMA-ES (z)` | $+141.2$ [$+119.2$, $+164.0$] | yes |
| `run` | `Frozen FB (z_r)` | `LoLA (z)` | $+173.8$ [$+153.9$, $+198.5$] | yes |
| `run` | `Frozen FB (z_r)` | `ReLA (z)` | $+155.5$ [$+131.3$, $+185.4$] | yes |
| `run` | `Frozen FB (z_r)` | `CMA-ES (z)` | $+156.6$ [$+133.1$, $+182.1$] | yes |
| `run` | `ANFIS (sep-CMA-ES)` | `LoLA (z)` | $+76.4$ [$+60.8$, $+91.2$] | yes |
| `run` | `ANFIS (sep-CMA-ES)` | `ReLA (z)` | $+58.1$ [$+47.7$, $+69.6$] | yes |
| `run` | `ANFIS (sep-CMA-ES)` | `CMA-ES (z)` | $+59.2$ [$+40.5$, $+77.3$] | yes |
| `flip` | `Frozen FB (z_r)` | `LoLA (z)` | $+187.6$ [$+160.5$, $+222.6$] | yes |
| `flip` | `Frozen FB (z_r)` | `ReLA (z)` | $+167.4$ [$+146.8$, $+191.4$] | yes |
| `flip` | `Frozen FB (z_r)` | `CMA-ES (z)` | $+238.9$ [$+220.2$, $+258.4$] | yes |
| `flip` | `ANFIS (sep-CMA-ES)` | `LoLA (z)` | $+7.4$ [$-4.6$, $+19.4$] | no |
| `flip` | `ANFIS (sep-CMA-ES)` | `ReLA (z)` | $-12.8$ [$-34.5$, $+8.4$] | no |
| `flip` | `ANFIS (sep-CMA-ES)` | `CMA-ES (z)` | $+58.7$ [$+36.7$, $+77.0$] | yes |

</details>

## Appendix C: Seed dispersion, View A, and View B

### C.1 RQ2A seed dispersion (50D cosine vs 1D Wasserstein distance)

| Task | Method | Mean $\cos$ | Spearman ($\cos$ vs W1) | W1 matched return | W1 unmatched return |
|---|---|---:|---:|---:|---:|
| `stand` | `LoLA (z)` | 0.535 | $-0.254$ | 0.398 | 0.766 |
| `stand` | `CMA-ES (z)` | 0.534 | $-0.212$ | 0.580 | 0.994 |
| `walk` | `LoLA (z)` | 0.609 | $+0.005$ | 0.266 | 0.371 |
| `walk` | `CMA-ES (z)` | 0.587 | $+0.092$ | 0.256 | 0.345 |
| `run` | `LoLA (z)` | 0.617 | $-0.265$ | 0.334 | 0.495 |
| `run` | `CMA-ES (z)` | 0.580 | $+0.140$ | 0.256 | 0.427 |
| `flip` | `LoLA (z)` | 0.474 | $-0.227$ | 0.431 | 0.501 |
| `flip` | `CMA-ES (z)` | 0.556 | $+0.068$ | 0.333 | 0.442 |

### C.2 View A charts

| Task | Chart | Plane | Mean grid SE | Centroid $J$ range | Max interpolation residual |
|---|---|---|---:|---|---:|
| `stand` | A | `Frozen FB (z_r)+LoLA (z)` | 34.7 | 496.1 to 794.8 | 136.1 |
| `stand` | B | `ANFIS (sep-CMA-ES)+CMA-ES (z)` | 33.3 | 496.1 to 794.8 | 130.8 |
| `walk` | A | `Frozen FB (z_r)+LoLA (z)` | 30.6 | 120.1 to 796.4 | 179.5 |
| `walk` | B | `ANFIS (sep-CMA-ES)+CMA-ES (z)` | 28.5 | 120.1 to 796.4 | 156.7 |
| `run` | A | `Frozen FB (z_r)+LoLA (z)` | 12.3 | 74.4 to 252.1 | 97.3 |
| `run` | B | `ANFIS (sep-CMA-ES)+CMA-ES (z)` | 11.2 | 74.4 to 252.1 | 35.1 |
| `flip` | A | `Frozen FB (z_r)+LoLA (z)` | 20.0 | 330.4 to 504.4 | 58.5 |
| `flip` | B | `ANFIS (sep-CMA-ES)+CMA-ES (z)` | 22.9 | 330.4 to 504.4 | 57.9 |

Measured return of each method centroid:

| Method | `stand` | `walk` | `run` | `flip` |
|---|---:|---:|---:|---:|
| `Frozen FB (z_r)` | 630.3 | 286.4 | 127.4 | 338.6 |
| `BLS` | 600.1 | 120.1 | 74.4 | 330.4 |
| `ANFIS (sep-CMA-ES)` | 794.8 | 525.3 | 104.9 | 504.4 |
| `OpTI-BFM (TS)` | 545.2 | 485.2 | 161.8 | 370.9 |
| `OpTI-BFM (UCB)` | 496.1 | 435.9 | 143.9 | 393.1 |
| `LoLA (z)` | 709.4 | 727.7 | 242.2 | 502.1 |
| `ReLA (z)` | 650.2 | 796.4 | 252.1 | 496.1 |
| `CMA-ES (z)` | 693.7 | 759.1 | 240.0 | 472.2 |

Measured return along the top-$k$ transplant path (`Frozen FB (z_r)` to the target):

| Task | Chart | Target | $k = 0$ (source) | $k = 1$ | $k = 3$ | $k = 6$ | $k = 81$ (target) |
|---|---|---|---:|---:|---:|---:|---:|
| `stand` | A | `LoLA (z)` | 506.2 | 540.7 | 535.8 | 554.9 | 679.4 |
| `stand` | B | `LoLA (z)` | 506.2 | 540.7 | 535.8 | 554.9 | 679.4 |
| `walk` | A | `LoLA (z)` | 315.3 | 321.2 | 287.9 | 158.1 | 479.7 |
| `walk` | B | `LoLA (z)` | 315.3 | 321.2 | 287.9 | 158.1 | 479.7 |
| `run` | A | `LoLA (z)` | 125.0 | 129.5 | 106.9 | 75.6 | 189.3 |
| `run` | B | `LoLA (z)` | 125.0 | 129.5 | 106.9 | 75.6 | 189.3 |
| `flip` | A | `CMA-ES (z)` | 310.2 | 305.0 | 314.7 | 230.3 | 395.3 |
| `flip` | B | `CMA-ES (z)` | 310.2 | 305.0 | 314.7 | 230.3 | 395.3 |

<details markdown="1">
<summary>Every View A centroid</summary>

| Task | Chart | Method | $a$ | $b$ | Off-plane | $J$ measured | $J$ SE | $J$ interpolated | Residual |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `stand` | A | `Frozen FB (z_r)` | $-0.386$ | 0.000 | 0.000 | 630.3 | 19.1 | 494.2 | $+136.1$ |
| `stand` | A | `BLS` | $-0.356$ | 0.016 | 1.009 | 600.1 | 59.3 | 492.9 | $+107.2$ |
| `stand` | A | `LoLA (z)` | 0.386 | $-0.000$ | 0.000 | 709.4 | 45.8 | 756.4 | $-47.0$ |
| `stand` | A | `ReLA (z)` | 0.099 | $-0.065$ | 7.213 | 650.2 | 59.6 | 754.8 | $-104.6$ |
| `stand` | A | `CMA-ES (z)` | $-0.021$ | 0.351 | 0.000 | 693.7 | 46.4 | 722.0 | $-28.3$ |
| `stand` | A | `OpTI-BFM (TS)` | $-0.383$ | 0.059 | 1.916 | 545.2 | 43.7 | 517.4 | $+27.8$ |
| `stand` | A | `OpTI-BFM (UCB)` | $-0.365$ | 0.070 | 2.153 | 496.1 | 63.7 | 519.1 | $-23.1$ |
| `stand` | A | `ANFIS (sep-CMA-ES)` | 0.192 | $-0.186$ | 6.189 | 794.8 | 31.6 | 776.0 | $+18.8$ |
| `stand` | B | `Frozen FB (z_r)` | 0.409 | 0.512 | 0.000 | 630.3 | 19.1 | 583.2 | $+47.1$ |
| `stand` | B | `BLS` | 0.388 | 0.471 | 1.034 | 600.1 | 59.3 | 616.7 | $-16.7$ |
| `stand` | B | `LoLA (z)` | 0.250 | $-0.118$ | 3.308 | 709.4 | 45.8 | 698.5 | $+10.9$ |
| `stand` | B | `ReLA (z)` | $-0.179$ | 0.032 | 6.213 | 650.2 | 59.6 | 777.5 | $-127.3$ |
| `stand` | B | `CMA-ES (z)` | 0.516 | $-0.000$ | 0.000 | 693.7 | 46.4 | 727.8 | $-34.1$ |
| `stand` | B | `OpTI-BFM (TS)` | 0.499 | 0.481 | 1.941 | 545.2 | 43.7 | 617.7 | $-72.5$ |
| `stand` | B | `OpTI-BFM (UCB)` | 0.508 | 0.461 | 2.183 | 496.1 | 63.7 | 626.8 | $-130.8$ |
| `stand` | B | `ANFIS (sep-CMA-ES)` | $-0.516$ | 0.000 | 0.000 | 794.8 | 31.6 | 804.1 | $-9.3$ |
| `walk` | A | `Frozen FB (z_r)` | $-0.348$ | 0.000 | 0.000 | 286.4 | 83.8 | 286.4 | $-0.0$ |
| `walk` | A | `BLS` | $-0.341$ | 0.006 | 0.674 | 120.1 | 53.9 | 299.6 | $-179.5$ |
| `walk` | A | `LoLA (z)` | 0.348 | 0.000 | 0.000 | 727.7 | 81.4 | 825.5 | $-97.8$ |
| `walk` | A | `ReLA (z)` | 0.362 | 0.326 | 6.701 | 796.4 | 38.5 | 669.7 | $+126.7$ |
| `walk` | A | `CMA-ES (z)` | 0.105 | 0.356 | 0.000 | 759.1 | 83.3 | 727.8 | $+31.3$ |
| `walk` | A | `OpTI-BFM (TS)` | $-0.225$ | 0.066 | 2.927 | 485.2 | 54.4 | 476.7 | $+8.5$ |
| `walk` | A | `OpTI-BFM (UCB)` | $-0.217$ | 0.071 | 3.025 | 435.9 | 50.3 | 487.9 | $-52.0$ |
| `walk` | A | `ANFIS (sep-CMA-ES)` | $-0.086$ | 0.076 | 5.160 | 525.3 | 93.2 | 557.9 | $-32.6$ |
| `walk` | B | `Frozen FB (z_r)` | 0.163 | 0.538 | 0.000 | 286.4 | 83.8 | 223.5 | $+63.0$ |
| `walk` | B | `BLS` | 0.146 | 0.519 | 0.674 | 120.1 | 53.9 | 232.7 | $-112.6$ |
| `walk` | B | `LoLA (z)` | 0.333 | $-0.011$ | 3.051 | 727.7 | 81.4 | 734.8 | $-7.0$ |
| `walk` | B | `ReLA (z)` | 0.302 | $-0.291$ | 6.625 | 796.4 | 38.5 | 639.7 | $+156.7$ |
| `walk` | B | `CMA-ES (z)` | 0.394 | $-0.000$ | 0.000 | 759.1 | 83.3 | 738.3 | $+20.8$ |
| `walk` | B | `OpTI-BFM (TS)` | 0.115 | 0.356 | 2.875 | 485.2 | 54.4 | 364.4 | $+120.8$ |
| `walk` | B | `OpTI-BFM (UCB)` | 0.127 | 0.350 | 2.996 | 435.9 | 50.3 | 390.2 | $+45.7$ |
| `walk` | B | `ANFIS (sep-CMA-ES)` | $-0.394$ | $-0.000$ | 0.000 | 525.3 | 93.2 | 612.3 | $-87.0$ |
| `run` | A | `Frozen FB (z_r)` | $-0.373$ | 0.000 | 0.000 | 127.4 | 24.0 | 130.5 | $-3.1$ |
| `run` | A | `BLS` | $-0.349$ | $-0.001$ | 0.666 | 74.4 | 19.3 | 135.6 | $-61.2$ |
| `run` | A | `LoLA (z)` | 0.373 | 0.000 | 0.000 | 242.2 | 45.3 | 262.1 | $-19.9$ |
| `run` | A | `ReLA (z)` | 0.295 | 0.304 | 7.548 | 252.1 | 3.7 | 266.6 | $-14.5$ |
| `run` | A | `CMA-ES (z)` | 0.027 | 0.303 | 0.000 | 240.0 | 39.6 | 262.4 | $-22.4$ |
| `run` | A | `OpTI-BFM (TS)` | $-0.259$ | $-0.021$ | 3.422 | 161.8 | 28.3 | 152.9 | $+8.9$ |
| `run` | A | `OpTI-BFM (UCB)` | $-0.258$ | $-0.022$ | 3.427 | 143.9 | 23.9 | 153.0 | $-9.1$ |
| `run` | A | `ANFIS (sep-CMA-ES)` | $-0.111$ | $-0.024$ | 3.687 | 104.9 | 15.4 | 202.2 | $-97.3$ |
| `run` | B | `Frozen FB (z_r)` | 0.065 | 0.439 | 0.000 | 127.4 | 24.0 | 104.1 | $+23.3$ |
| `run` | B | `BLS` | 0.064 | 0.417 | 0.676 | 74.4 | 19.3 | 109.5 | $-35.1$ |
| `run` | B | `LoLA (z)` | 0.230 | $-0.166$ | 2.997 | 242.2 | 45.3 | 275.1 | $-32.8$ |
| `run` | B | `ReLA (z)` | 0.224 | $-0.317$ | 7.434 | 252.1 | 3.7 | 269.1 | $-17.1$ |
| `run` | B | `CMA-ES (z)` | 0.312 | $-0.000$ | 0.000 | 240.0 | 39.6 | 249.3 | $-9.3$ |
| `run` | B | `OpTI-BFM (TS)` | $-0.135$ | 0.231 | 2.885 | 161.8 | 28.3 | 134.0 | $+27.7$ |
| `run` | B | `OpTI-BFM (UCB)` | $-0.134$ | 0.231 | 2.893 | 143.9 | 23.9 | 134.2 | $+9.7$ |
| `run` | B | `ANFIS (sep-CMA-ES)` | $-0.312$ | $-0.000$ | 0.000 | 104.9 | 15.4 | 105.9 | $-1.0$ |
| `flip` | A | `Frozen FB (z_r)` | $-0.432$ | $-0.000$ | 0.000 | 338.6 | 20.2 | 305.9 | $+32.7$ |
| `flip` | A | `BLS` | $-0.418$ | $-0.003$ | 0.715 | 330.4 | 19.1 | 309.8 | $+20.7$ |
| `flip` | A | `LoLA (z)` | 0.432 | $-0.000$ | 0.000 | 502.1 | 43.1 | 529.3 | $-27.3$ |
| `flip` | A | `ReLA (z)` | 0.194 | 0.103 | 5.485 | 496.1 | 14.9 | 523.7 | $-27.6$ |
| `flip` | A | `CMA-ES (z)` | 0.050 | 0.429 | 0.000 | 472.2 | 77.3 | 530.7 | $-58.5$ |
| `flip` | A | `OpTI-BFM (TS)` | $-0.278$ | 0.002 | 3.730 | 370.9 | 18.4 | 367.9 | $+3.0$ |
| `flip` | A | `OpTI-BFM (UCB)` | $-0.283$ | 0.012 | 3.727 | 393.1 | 8.6 | 369.2 | $+23.9$ |
| `flip` | A | `ANFIS (sep-CMA-ES)` | 0.067 | 0.198 | 6.872 | 504.4 | 16.1 | 527.6 | $-23.2$ |
| `flip` | B | `Frozen FB (z_r)` | 0.395 | 0.656 | 0.000 | 338.6 | 20.2 | 308.1 | $+30.4$ |
| `flip` | B | `BLS` | 0.354 | 0.641 | 0.701 | 330.4 | 19.1 | 304.9 | $+25.5$ |
| `flip` | B | `LoLA (z)` | 0.380 | $-0.058$ | 4.066 | 502.1 | 43.1 | 541.0 | $-38.9$ |
| `flip` | B | `ReLA (z)` | 0.029 | 0.012 | 5.118 | 496.1 | 14.9 | 476.4 | $+19.7$ |
| `flip` | B | `CMA-ES (z)` | 0.484 | 0.000 | 0.000 | 472.2 | 77.3 | 530.1 | $-57.9$ |
| `flip` | B | `OpTI-BFM (TS)` | 0.397 | 0.508 | 4.029 | 370.9 | 18.4 | 374.2 | $-3.3$ |
| `flip` | B | `OpTI-BFM (UCB)` | 0.392 | 0.505 | 4.007 | 393.1 | 8.6 | 375.1 | $+18.1$ |
| `flip` | B | `ANFIS (sep-CMA-ES)` | $-0.484$ | 0.000 | 0.000 | 504.4 | 16.1 | 509.8 | $-5.4$ |

</details>

<details markdown="1">
<summary>Tangent-plane coordinates of the 8 standard FB centroids</summary>

| Task | Method | $t_1$ | $t_2$ | Off-plane |
|---|---|---:|---:|---:|
| `stand` | `Frozen FB (z_r)` | 2.400 | 0.000 | 0.000 |
| `stand` | `BLS` | 2.079 | $-0.065$ | 0.978 |
| `stand` | `LoLA (z)` | $-2.033$ | 3.264 | 0.000 |
| `stand` | `ReLA (z)` | $-3.618$ | $-2.832$ | 4.249 |
| `stand` | `CMA-ES (z)` | 0.087 | 1.199 | 2.454 |
| `stand` | `OpTI-BFM (TS)` | 2.318 | $-0.100$ | 1.945 |
| `stand` | `OpTI-BFM (UCB)` | 2.239 | $-0.005$ | 2.195 |
| `stand` | `ANFIS (sep-CMA-ES)` | $-3.474$ | $-1.461$ | 4.338 |
| `walk` | `Frozen FB (z_r)` | 2.686 | 0.000 | 0.000 |
| `walk` | `BLS` | 2.609 | $-0.013$ | 0.675 |
| `walk` | `LoLA (z)` | $-1.189$ | 3.119 | 0.000 |
| `walk` | `ReLA (z)` | $-4.300$ | $-1.023$ | 4.972 |
| `walk` | `CMA-ES (z)` | $-0.597$ | 1.053 | 2.183 |
| `walk` | `OpTI-BFM (TS)` | 0.812 | $-0.891$ | 2.273 |
| `walk` | `OpTI-BFM (UCB)` | 0.743 | $-0.889$ | 2.372 |
| `walk` | `ANFIS (sep-CMA-ES)` | $-0.764$ | $-1.356$ | 4.050 |
| `run` | `Frozen FB (z_r)` | 2.657 | $-0.000$ | 0.000 |
| `run` | `BLS` | 2.552 | 0.137 | 0.666 |
| `run` | `LoLA (z)` | $-1.425$ | 3.431 | 0.000 |
| `run` | `ReLA (z)` | $-4.541$ | $-1.740$ | 5.244 |
| `run` | `CMA-ES (z)` | 0.102 | 1.378 | 2.061 |
| `run` | `OpTI-BFM (TS)` | 0.414 | $-1.361$ | 2.303 |
| `run` | `OpTI-BFM (UCB)` | 0.423 | $-1.343$ | 2.331 |
| `run` | `ANFIS (sep-CMA-ES)` | $-0.183$ | $-0.501$ | 2.919 |
| `flip` | `Frozen FB (z_r)` | 3.028 | $-0.000$ | 0.000 |
| `flip` | `BLS` | 2.787 | $-0.146$ | 0.662 |
| `flip` | `LoLA (z)` | $-1.962$ | 3.652 | 0.000 |
| `flip` | `ReLA (z)` | $-2.680$ | $-0.508$ | 4.051 |
| `flip` | `CMA-ES (z)` | $-0.401$ | 1.091 | 2.801 |
| `flip` | `OpTI-BFM (TS)` | 1.004 | $-0.890$ | 3.165 |
| `flip` | `OpTI-BFM (UCB)` | 0.989 | $-0.972$ | 3.114 |
| `flip` | `ANFIS (sep-CMA-ES)` | $-2.766$ | $-2.228$ | 4.643 |

</details>

![View A chart A on stand](figures/view_a_stand_A.png)

![View A chart B on stand](figures/view_a_stand_B.png)

![View A chart B on walk](figures/view_a_walk_B.png)

![View A chart A on run](figures/view_a_run_A.png)

![View A chart B on run](figures/view_a_run_B.png)

![View A chart A on flip](figures/view_a_flip_A.png)

![View A chart B on flip](figures/view_a_flip_B.png)

*Chart A is centered between `Frozen FB (z_r)` and `LoLA (z)`, chart B between `ANFIS (sep-CMA-ES)` and `CMA-ES (z)`. `Soft FB (z_r)` lives on another backbone and is excluded from View A.*

### C.3 View B gradients

Spearman correlation between $J(z_{\text{base}})$ and each gradient over all 90 latents per task `(post-hoc / descriptive)`:

| Task | `torso_height` | `torso_upright` | `horizontal_velocity` | `angmomentum` |
|---|---:|---:|---:|---:|
| `stand` | $+0.097$ | $+0.094$ | $+0.261$ | $-0.483$ |
| `walk` | $+0.237$ | $-0.642$ | $-0.608$ | $+0.194$ |
| `run` | $+0.288$ | $-0.480$ | $-0.202$ | $-0.370$ |
| `flip` | $+0.444$ | $-0.477$ | $+0.533$ | $-0.790$ |

<details markdown="1">
<summary>Median expected physical gradient per task and method</summary>

| Task | Method | `torso_height` | `torso_upright` | `horizontal_velocity` | `angmomentum` | Median $J_{\text{base}}$ |
|---|---|---:|---:|---:|---:|---:|
| `stand` | `Frozen FB (z_r)` | 1.156 | 0.261 | $-0.026$ | 0.001 | 549.7 |
| `stand` | `BLS` | 0.753 | $-0.099$ | $-0.007$ | 0.002 | 595.5 |
| `stand` | `ANFIS (sep-CMA-ES)` | 2.014 | 0.178 | 0.128 | $-0.010$ | 805.1 |
| `stand` | `Soft FB (z_r)` | 1.297 | 0.285 | $-0.023$ | 0.001 | 721.3 |
| `stand` | `OpTI-BFM (TS)` | 1.188 | 0.085 | 0.024 | 0.001 | 494.9 |
| `stand` | `OpTI-BFM (UCB)` | 1.014 | 0.105 | 0.028 | 0.000 | 503.3 |
| `stand` | `LoLA (z)` | 0.620 | 0.188 | 0.082 | $-0.003$ | 798.8 |
| `stand` | `ReLA (z)` | 1.735 | $-0.507$ | 0.084 | $-0.005$ | 789.9 |
| `stand` | `CMA-ES (z)` | 0.459 | 0.359 | 0.021 | $-0.006$ | 853.2 |
| `walk` | `Frozen FB (z_r)` | 1.028 | 0.326 | 0.317 | $-0.001$ | 325.6 |
| `walk` | `BLS` | 0.925 | 0.201 | 0.324 | $-0.002$ | 283.9 |
| `walk` | `ANFIS (sep-CMA-ES)` | 1.873 | $-0.084$ | 0.107 | $-0.002$ | 652.0 |
| `walk` | `Soft FB (z_r)` | 0.844 | 0.276 | 0.283 | $-0.002$ | 411.9 |
| `walk` | `OpTI-BFM (TS)` | 1.648 | 0.106 | 0.108 | 0.010 | 449.0 |
| `walk` | `OpTI-BFM (UCB)` | 1.625 | 0.007 | 0.109 | 0.010 | 428.3 |
| `walk` | `LoLA (z)` | 0.765 | $-0.014$ | 0.141 | 0.002 | 788.9 |
| `walk` | `ReLA (z)` | 1.758 | $-0.631$ | 0.092 | 0.002 | 862.8 |
| `walk` | `CMA-ES (z)` | 1.000 | 0.031 | 0.136 | $-0.001$ | 799.7 |
| `run` | `Frozen FB (z_r)` | 1.015 | 0.300 | 0.186 | 0.000 | 122.4 |
| `run` | `BLS` | 0.726 | 0.057 | 0.189 | $-0.000$ | 86.0 |
| `run` | `ANFIS (sep-CMA-ES)` | 1.915 | $-0.314$ | 0.104 | 0.003 | 216.0 |
| `run` | `Soft FB (z_r)` | 0.997 | 0.311 | 0.169 | $-0.000$ | 183.7 |
| `run` | `OpTI-BFM (TS)` | 1.514 | 0.112 | 0.106 | 0.007 | 162.1 |
| `run` | `OpTI-BFM (UCB)` | 1.478 | 0.158 | 0.105 | 0.007 | 178.2 |
| `run` | `LoLA (z)` | 1.068 | 0.029 | 0.156 | $-0.003$ | 292.9 |
| `run` | `ReLA (z)` | 1.823 | $-0.683$ | 0.097 | $-0.002$ | 273.5 |
| `run` | `CMA-ES (z)` | 1.159 | $-0.021$ | 0.162 | $-0.004$ | 288.4 |
| `flip` | `Frozen FB (z_r)` | 1.013 | 0.390 | $-0.029$ | 0.020 | 308.9 |
| `flip` | `BLS` | 0.786 | 0.105 | $-0.027$ | 0.020 | 352.5 |
| `flip` | `ANFIS (sep-CMA-ES)` | 1.809 | $-0.038$ | 0.093 | $-0.005$ | 498.5 |
| `flip` | `Soft FB (z_r)` | 0.970 | 0.232 | $-0.033$ | 0.019 | 297.5 |
| `flip` | `OpTI-BFM (TS)` | 1.016 | $-0.291$ | $-0.005$ | 0.015 | 373.9 |
| `flip` | `OpTI-BFM (UCB)` | 1.028 | $-0.277$ | $-0.009$ | 0.015 | 359.7 |
| `flip` | `LoLA (z)` | 1.220 | $-0.396$ | 0.057 | 0.007 | 513.5 |
| `flip` | `ReLA (z)` | 1.398 | $-0.366$ | $-0.008$ | 0.008 | 487.1 |
| `flip` | `CMA-ES (z)` | 1.260 | $-0.220$ | 0.070 | 0.005 | 561.4 |

</details>

## Appendix D: Delivery checklist, provenance, and reproducibility

| Sub-task / delivery | Status | Where |
|---|---|---|
| RQ1 norm-constrained projection and 100-vector null | Complete | `rq1_summary.csv`, `linear_probe.csv`, `null_linear.csv` |
| RQ2A reachability and Wasserstein dispersion | Complete | `rq2a_reach.csv`, `rq2a_dispersion_summary.csv` |
| RQ2B top-$k$ rule transplant vs 3 controls | Complete, falsified | `rq2b_recovery.csv`, `rq2b_rollouts.csv`, `rq2b_in_basis.csv` |
| RQ3 View A charts and View B gradients | Complete | `rq3_*.csv`, `view_b_gradients.csv`, 11 PNGs in `figures/` |
| Stage B | Not run (gate closed) | `verdicts.json` |

All artifact files are under `artifacts/posthoc-anfis-projection/stage-a-constrained-t3/`.

Rollout episodes, 51,520 in total:

| Stage | Episodes |
|---|---:|
| RQ1 | 10,800 |
| RQ2A learned basis | 1,200 |
| RQ2A dispersion | 800 |
| RQ2B | 20,400 |
| View A grids | 18,000 |
| View A centroids | 320 |

**Provenance.**

- Host: `idlab1` GPU0, code commit `3991a0d`, `git_dirty = false`, run recorded at 2026-12-28T12:39:05Z.
- Standard FB checkpoint: `artifacts/runs/fb/walker-T4.1.3.1-zsrl-297/checkpoints/660000.pt` (sha256 `9b194f3546a8377c...`).
- Soft FB S2 checkpoint: `artifacts/runs/soft_fb/walker-softfb-min-b512-s4/checkpoints/900000.pt` (sha256 `dbe0712a4613cea8...`).
- Online `ANFIS` checkpoints: `artifacts/anfis-mf-constraints/stage3-multidomain/walker_4d_t3/ft1000..ft1090/models/{task}_best.pt`, hashes in `manifest.json`.

**Command recorded in `manifest.json`:**

```bash
cd /mnt/train-data-1-hdd/sam/zero-shot-rl
MUJOCO_GL=egl uv run python -m zero_shot_rl.analysis.posthoc_anfis_projection.run_stage_a --domain walker --preset constrained_t3 --latents-dir /mnt/train-data-1-hdd/sam/zero-shot-rl/artifacts/latent-z-stability/stage_a_s2_optibfm_anfis_rela_merged --out-dir /mnt/train-data-1-hdd/sam/zero-shot-rl/artifacts/posthoc-anfis-projection/stage-a-constrained-t3 --stage all --resume --device cuda:0
```
