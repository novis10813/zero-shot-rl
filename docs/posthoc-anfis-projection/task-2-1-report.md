# Results: second-domain post-hoc ANFIS projection and physical gradients (Task 2.1, Quadruped)

- **Author:** Chih-Chung, Chang
- **Date:** 2026-12-28 (refresh of the 2026-12-23 report)
- **Plan:** [task-2-1-plan.md](task-2-1-plan.md)
- **Parent work:** [stage-a-report.md](stage-a-report.md) (Walker Stage A, earlier unconstrained basis)
- **Commit:** `a18ac11` on `feat/refresh-constrained-anfis` (`git_dirty = false`), preset `constrained_t3`
- **Scope:** Clean `quadruped` (`stand`, `jump`, `roll`, `roll_fast`), 9 methods, 10 latents per method and task, env seeds 25 to 34, no baseline retraining, 12,800 inference episodes on `idlab1` GPU0. RQ2B rule transplant and View A return grids are skipped by design.
- **Provenance and reproducibility:** see [Appendix D](#appendix-d-delivery-checklist-provenance-and-reproducibility).

## Summary

**Core question.** On Clean `quadruped`, do offline baselines and `ANFIS (sep-CMA-ES)` stay inside a bounded-norm ANFIS basis built on the reward sensors, while stronger direct-$z$ optimizers do not?

**Verdict.** **Yes for RQ1 and RQ2A under the pre-registered rules. No for the View B alignment check.** The basis now uses only the 3 exact reward sensors. `Frozen FB (z_r)`, `BLS`, and `ANFIS (sep-CMA-ES)` are confirmed on 4 of 4 tasks. `Soft FB (z_r)` beats the random-$z$ null on 4 of 4 tasks but is confirmed on only 2. `LoLA (z)`, `CMA-ES (z)`, and `ReLA (z)` beat the null on 0 of 4 tasks. All 5 significant return gaps over online `ANFIS` classify as `basis_norm_limit`.

| Method | Backbone | Beats null (of 4) | RQ1 confirmed (of 4) | Median $\cos$ | Return retention | Oracle $r^2$ | Bottom line |
|---|---|---:|---:|---|---|---|---|
| `Frozen FB (z_r)` | Standard FB | 4 | 4 | 0.999 | 1.014 to 1.118 | 0.412 to 0.420 | Inside the basis |
| `BLS` | Standard FB | 4 | 4 | 0.988 to 0.994 | 0.956 to 1.013 | 0.517 to 0.557 | Inside the basis |
| `ANFIS (sep-CMA-ES)` | Standard FB | 4 | 4 | 0.996 to 0.997 | 0.962 to 1.065 | 0.673 to 0.805 | Inside the basis |
| `Soft FB (z_r)` | Soft FB S2 | 4 | 2 | 0.998 | 0.773 to 1.025 | 0.515 to 0.524 | Inconclusive on `stand` and `roll` |
| `OpTI-BFM (TS)` | Standard FB | 1 | 1 | 0.990 to 0.994 | 0.929 to 0.980 | 0.415 to 0.433 | $r^2$ near the null threshold |
| `OpTI-BFM (UCB)` | Standard FB | 0 | 0 | 0.990 to 0.994 | 0.891 to 0.971 | 0.416 to 0.424 | $r^2$ near the null threshold |
| `LoLA (z)` | Standard FB | 0 | 0 | 0.744 to 0.783 | 0.857 to 0.920 | 0.198 to 0.254 | Inconclusive 4 of 4 |
| `CMA-ES (z)` | Standard FB | 0 | 0 | 0.747 to 0.808 | 0.810 to 0.964 | 0.223 to 0.269 | Inconclusive 4 of 4 |
| `ReLA (z)` | Standard FB | 0 | 0 | 0.394 to 0.544 | 0.661 to 0.826 | 0.135 to 0.144 | Falsified 4 of 4 |

All rows use the trust-region Ridge solver at the shared norm budget $\rho_{\text{task}}$, the median scale-fixed norm of online `ANFIS`: 59.65 (`stand`), 73.89 (`jump`), 62.02 (`roll`), 85.04 (`roll_fast`). "Beats null" means both $\cos$ and reward-space $r^2$ exceed the 95th percentile of 100 random-$z$ vectors.

### What changed since the 2026-12-23 run

| Item | Earlier run | This run |
|---|---|---|
| Sensors | 4, including `torso_vel_x` | 3 exact reward sensors: `torso_upright`, `com_height`, `torso_speed` |
| Basis | Grid 2,3,3,2, 36 rules, $P = 180$ | Grid 3,3,3, 27 rules, $P = 108$, `ConstrainedGaussianMembership` |
| Online `ANFIS` checkpoints | T6.5 4-sensor | `quadruped_3d_t3` |
| `ReLA (z)` checkpoints | `best.pt`, 35 of 40 at step 0, excluded from figures | 800k `*_final.pt`, 0 of 40 at step 0, included in all 9-method results |
| Online `ANFIS` return (`stand`, `jump`, `roll`, `roll_fast`) | 813.5, 582.4, 793.0, 482.9 | 871.9, 634.3, 830.7, 488.4 |
| Significant gaps over `ANFIS` | 8 of 8 `basis_norm_limit` | 5 of 5 `basis_norm_limit` |

These changes happened together, so this report does not attribute any difference to one of them. `(post-hoc / descriptive)`

## Finding walkthrough

### RQ1: offline baselines and ANFIS stay inside the basis, direct-$z$ methods are not confirmed

**Idea.** Map basis parameters to latents with $M = \frac{1}{N} B^\top \Phi \in \mathbb{R}^{50 \times 108}$. Then ask whether each latent can be rebuilt at the norm that online `ANFIS` actually uses. `[pre-registered]`

**What happened.**

- `Frozen FB (z_r)`, `BLS`, and `ANFIS (sep-CMA-ES)` are confirmed in all 12 cells.
- `Soft FB (z_r)` beats the null in all 4 cells. It is confirmed on `jump` (1.025) and `roll_fast` (0.979), and inconclusive on `stand` (0.773) and `roll` (0.837).
- `LoLA (z)` and `CMA-ES (z)` keep cosine above the null but their $r^2$ (0.044 to 0.095) falls below the null threshold in each cell (0.063 to 0.101). All 8 cells are inconclusive, not falsified.
- `ReLA (z)` is falsified in all 4 cells. Three have cosine below the null threshold. `roll_fast` clears it (0.544 vs 0.470) but retains only 0.661 of its return.
- `OpTI-BFM` keeps high cosine and return, but its $r^2$ sits near the null threshold. Only `OpTI-BFM (TS)` on `jump` passes. `OpTI-BFM (UCB)` on `jump` misses at three decimals (0.076 vs 0.076).

**Why / catch.** The 3-sensor oracle $r^2$ ceiling is already low for direct-$z$ latents (0.135 to 0.269, against 0.412 to 0.805 for the confirmed methods). Much of their implied reward lies outside these sensors before any norm limit acts. $M$ also has a 58-dimensional kernel, so a larger norm raises cosine while reward-space $r^2$ falls toward zero. `(post-hoc / descriptive)`

![Quadruped RQ1 fidelity-norm Pareto curves vs random-z null](figures/quadruped_rq1_pareto.png)

*One column per task. The top row is median cosine to $z_{\text{base}}$ and the bottom row is median reward-space $r^2$, both against scale-fixed norm $\|\tilde{\theta}\|_2$ (log scale) over the Ridge $\alpha$ grid. All 9 methods are shown, with `Soft FB (z_r)` dashed. Shaded bands are the 5th to 95th percentile of the random-$z$ null (grey standard FB, orange Soft FB). Dotted lines mark $\rho_{\text{task}}$ and $2\rho_{\text{task}}$. `ReLA (z)` cosine follows the null band at every norm.*

### RQ2A: all 5 significant gaps over ANFIS are `basis_norm_limit`

**Idea.** Where `LoLA (z)`, `CMA-ES (z)`, or `ReLA (z)` beats online `ANFIS`, project its latent into each `ANFIS` seed's own learned basis and roll it out. If the return gap does not come back, the basis at that norm is the limit. `[pre-registered]`

**What happened.**

- The significant gaps are `jump` `LoLA (z)` (+55.0) and `CMA-ES (z)` (+53.6), `roll` `LoLA (z)` (+54.9), and `roll_fast` `LoLA (z)` (+44.0) and `CMA-ES (z)` (+54.9). All 5 are `basis_norm_limit`.
- Each of the 5 projected latents returns less than `ANFIS` itself, so learned-basis recovery is negative ($-166.2\%$ to $-47.5\%$). The fixed basis gives the same verdict.
- `stand` `LoLA (z)` and `CMA-ES (z)` and `roll` `CMA-ES (z)` now have `no_significant_gap`. Their target returns match the earlier run, and online `ANFIS` returns rose.
- `ReLA (z)` trails `ANFIS` on all 4 tasks by 234.4 to 536.7 points, so it has no gap to explain.
- Cross-seed latent cosine is low (0.509 to 0.636) and barely predicts 3-sensor Wasserstein distance (Spearman $-0.215$ to $+0.114$). Matched-return seed pairs are closer in sensor space than unmatched pairs in all 8 cells.

**Why / catch.** `quadruped` exposes many more physics signals than these 3 reward sensors. The extra direct-$z$ return plausibly comes from directions the sensors do not span, but no experiment here tests that. `(post-hoc / descriptive)`

### View B: the pre-registered gradient alignment check fails

**Idea.** Standardize each projected reward $r_{\tilde{\theta}}(s)$ to unit variance and compare its expected gradient on the reward sensors. Higher-return latents should point to positive `torso_upright`, positive `com_height` on `jump`, and positive `torso_speed` on `roll` and `roll_fast`. `[pre-registered]`

**What happened.** Spearman correlation between $J(z_{\text{base}})$ and the gradient, recomputed from `view_b_gradients.csv`: `(post-hoc / descriptive)`

| Latent set | $n$ per task | `jump` `com_height` | `roll` `torso_speed` | `roll_fast` `torso_speed` | `torso_upright` (`jump`, `roll`, `roll_fast`) |
|---|---:|---:|---:|---:|---|
| All 9 methods | 90 | +0.017 | $-0.249$ | $-0.155$ | $-0.031$, $-0.120$, $-0.066$ |
| Without `ReLA (z)` | 80 | +0.023 | $-0.024$ | $-0.185$ | $-0.407$, $-0.562$, $-0.461$ |
| 4 offline and ANFIS methods | 40 | +0.611 | +0.348 | +0.224 | $-0.176$, $-0.288$, $-0.113$ |

- Pooled over all methods, no reward axis tracks return.
- The 4-method subset turns the task-specific axis positive, but this is mostly differences between methods. Within single methods (10 latents each) the signs are mixed, and on `roll_fast` all 4 are negative. The pooled `torso_upright` correlation stays negative.
- Mean gradients still differ by group. `ReLA (z)` has near-zero or negative `torso_upright` (mean $-0.250$ to $-0.006$). `LoLA (z)` has negative `com_height` on all 4 tasks (mean $-1.434$ to $-0.859$) while holding high returns.

**Why / catch.** A method that fails RQ1 has a projected reward that is a poor proxy for its policy. Its gradient should not be read as an explanation of its return. `(post-hoc / descriptive)`

![Quadruped View B shared physical gradient plane](figures/quadruped_view_b.png)

*One panel per task, one marker per latent (10 per method), 9 methods. The y-axis is the standardized expected gradient on `torso_upright`. The x-axis is `com_height` for `stand` and `jump`, and `torso_speed` for `roll` and `roll_fast`. Color is measured $J(z_{\text{base}})$, with a separate scale per panel. `ReLA (z)` (upward triangles) mostly combines low return with low or negative `torso_upright`.*

## Concrete examples

| Case | Measured numbers | What it shows |
|---|---|---|
| `Frozen FB (z_r)` on `roll` | $\cos = 0.999$, $J$ 668.3 to 747.0 | Projection keeps, and here raises, zero-shot return |
| `ReLA (z)` final on `roll` | $J_{\text{base}} = 294.0$ (`ANFIS` 830.7), $\cos = 0.443$ vs null 0.490 | The 800k latent is a genuine adapted policy that fails both return and projection |
| `CMA-ES (z)` on `jump` | $J$ 687.9, projected 557.0, learned basis 545.2 (`ANFIS` 634.3) | The direct-$z$ gain disappears inside the basis |
| `LoLA (z)` View B on `jump` | $J_{\text{base}} = 689.3$ (highest), mean `com_height` gradient $-1.115$ | An out-of-basis latent gives a misleading physical reading |

## What this report does not prove

- **Larger bases.** It covers one basis: 3 reward sensors, grid 3,3,3, at the online `ANFIS` norm. It does not test joint, IMU, or contact sensors.
- **Cause of the change from the earlier run.** Sensors, membership family, `ANFIS` checkpoints, and `ReLA (z)` checkpoints all changed at once.
- **A matched Walker comparison.** [stage-a-report.md](stage-a-report.md) still uses the earlier basis.
- **Tight margins.** Several $r^2$ results sit close to the null threshold, which rests on 100 random vectors. Return statistics use 10 env seeds.
- **Other domains, OOD dynamics, rule transplant, and return surfaces.** None were run.

---

## Appendix A: Setup, implementation details, and disclosed deviations

### A.1 Basis, mapping matrices, and norm budgets

The fixed basis $\Phi_{\text{quant}}(s) \in \mathbb{R}^{108}$ is a first-order Takagi-Sugeno ANFIS on `torso_upright`, `com_height`, and `torso_speed` with `term_counts = (3, 3, 3)`, 27 rules, and 4 consequent terms per rule. It uses `ConstrainedGaussianMembership` (`center_mode: bounded`, `delta_min: 0.25`, `sigma_mode: spacing_coupled`, `min_sigma: 0.15`, `max_sigma: 4.0`, `alpha_min: 0.35`, `alpha_max: 0.85`, `init_alpha: 0.6`), `t_norm: product`, `temperature: null`, and `normalize_inputs: true`. It is initialized from the 10,000 reference states (`init_from_data`) and then held fixed. All methods, including `Soft FB (z_r)`, share it.

Reference set: 10,000 RND states (`dataset_transitions = 100000`, `z_inference_steps = 10000`, `seed = 42`, `discount = 0.98`). Integrity checks passed (all finite, `backward_min_row_norm = 7.0711`, `backward_soft_min_row_norm = 7.0711`).

Spectra of $M \in \mathbb{R}^{50 \times 108}$, computed on CPU from the cached `reference.npz` `(post-hoc / descriptive)`:

| Backbone | Rank | $\sigma_{\max}$ | $\sigma_{50}$ | Condition number | $\|\mathbb{E}[B]\|_2$ |
|---|---:|---:|---:|---:|---:|
| Standard FB | 50 | 0.4321 | $8.41 \times 10^{-5}$ | 5,136 | 1.369 |
| Soft FB S2 | 50 | 0.3847 | $8.80 \times 10^{-5}$ | 4,373 | 1.148 |

Norm budgets from the 10 `quadruped_3d_t3` checkpoints per task, each in its own learned basis (`rho_task.csv`):

| Task | Median $\rho_{\text{task}}$ | Min norm | Max norm | Median stored-latent $\cos$ |
|---|---:|---:|---:|---:|
| `stand` | 59.65 | 54.34 | 156.63 | 0.9952 |
| `jump` | 73.89 | 49.26 | 143.79 | 0.9940 |
| `roll` | 62.02 | 40.22 | 118.40 | 0.9952 |
| `roll_fast` | 85.04 | 54.68 | 124.06 | 0.9949 |

All Ridge points in `rq1_summary.csv` are feasible (`feasible_frac = 1.0`).

### A.2 Deviations from `task-2-1-plan.md`

1. **Basis and checkpoints.** The plan fixes a 4-sensor 2,3,3,2 basis and T6.5 `ANFIS` checkpoints. This run uses the `constrained_t3` preset described above.
2. **Latents.** The plan names `stage_a_s2_merged`. This run passes `--latents-dir` pointing at `stage_a_s2_optibfm_anfis_rela_merged`.
3. **Retention statistic (inherited from Stage A).** Retention is a ratio of paired env-seed means over seeds 25 to 34, with a 10,000-draw bootstrap, averaging the 10 latents per env seed first.
4. **Inconclusive vs falsified (inherited from Stage A).** `solvers.rq1_verdict` falsifies a cell only when cosine is at or below the null threshold or retention is below 0.75. A cell that passes both but has $r^2$ below the null threshold is `inconclusive`.
5. **Baseline means.** All paired metrics use env seeds 25 to 34. The plan's Appendix A quotes 20-seed means.

### A.3 `ReLA (z)` checkpoint audit

The `rela_final` manifest lists 40 `quadruped` checkpoints, all `*_final.pt` with `selected_step = 800000`. In `latents.npz`, none of the 40 `ReLA (z)` latents equals any `Frozen FB (z_r)` reference latent of its task (minimum $L_2$ distance 7.21). The same holds for every other non-reference method in the standard FB space.

Earlier history, carried over from the 2026-12-23 report and not re-run here: the T6.5 `ReLA (z)` `best.pt` files came from commit `601c1e0`, before `22d9b3d` excluded step 0 from best selection, and 35 of 40 stored step-0 $z_r$. A 1-seed pilot on `jump` also collapsed with a residual critic (`utd = 1`), with `utd = 4` and `actor_lr = 3e-5`, and with a 1024-wide scratch critic. Those notes pointed to off-policy TD3 critic exploitation. `(post-hoc / descriptive)`

### A.4 Dataset zip order

The `quadruped_3d_t3` training runs read `datasets/quadruped/rnd/dataset.npz`. This analysis reads `/home/sam/zsrl-datasets/quadruped/rnd/dataset.npz`. Both files hold the same 10,000 episodes (matching per-member names and CRCs) in a different zip order. The 100,000-transition subsets therefore differ, so training-time and analysis-time reference samples are not identical.

## Appendix B: Pre-registered diagnostic tables

### B.1 RQ1 at $\rho_{\text{task}}$ `[pre-registered]`

Null 95th percentile thresholds (100 random vectors per task):

- `stand`: standard $\cos = 0.475$, $r^2 = 0.101$. Soft $\cos = 0.457$, $r^2 = 0.069$.
- `jump`: standard $\cos = 0.498$, $r^2 = 0.076$. Soft $\cos = 0.519$, $r^2 = 0.090$.
- `roll`: standard $\cos = 0.490$, $r^2 = 0.089$. Soft $\cos = 0.529$, $r^2 = 0.081$.
- `roll_fast`: standard $\cos = 0.470$, $r^2 = 0.063$. Soft $\cos = 0.528$, $r^2 = 0.090$.

<details markdown="1">
<summary>Full 36-row RQ1 table (4 tasks times 9 methods)</summary>

| Task | Method | Median $\cos$ | Median $r^2$ | Oracle $r^2$ | $J_{\text{base}}$ | $J_{\text{proj}}$ | Retention [95% CI] | Verdict |
|---|---|---:|---:|---:|---:|---:|---|---|
| `stand` | `Frozen FB (z_r)` | 0.999 | 0.170 | 0.412 | 701.8 | 769.7 | 1.097 [1.030, 1.184] | confirmed |
| `stand` | `BLS` | 0.994 | 0.160 | 0.517 | 814.8 | 825.6 | 1.013 [0.959, 1.071] | confirmed |
| `stand` | `LoLA (z)` | 0.783 | 0.095 | 0.254 | 884.7 | 813.9 | 0.920 [0.868, 0.969] | inconclusive |
| `stand` | `ReLA (z)` | 0.394 | 0.076 | 0.135 | 456.0 | 322.9 | 0.708 [0.595, 0.840] | falsified |
| `stand` | `CMA-ES (z)` | 0.789 | 0.083 | 0.241 | 863.9 | 833.2 | 0.964 [0.902, 1.036] | inconclusive |
| `stand` | `OpTI-BFM (TS)` | 0.990 | 0.094 | 0.415 | 799.4 | 743.0 | 0.929 [0.859, 1.001] | inconclusive |
| `stand` | `OpTI-BFM (UCB)` | 0.990 | 0.096 | 0.416 | 851.2 | 758.8 | 0.891 [0.838, 0.941] | inconclusive |
| `stand` | `ANFIS (sep-CMA-ES)` | 0.997 | 0.620 | 0.805 | 871.9 | 866.4 | 0.994 [0.946, 1.060] | confirmed |
| `stand` | `Soft FB (z_r)` | 0.998 | 0.185 | 0.515 | 611.8 | 473.1 | 0.773 [0.610, 0.940] | inconclusive |
| `jump` | `Frozen FB (z_r)` | 0.999 | 0.139 | 0.420 | 527.0 | 566.7 | 1.075 [1.013, 1.152] | confirmed |
| `jump` | `BLS` | 0.988 | 0.107 | 0.557 | 648.9 | 623.3 | 0.960 [0.900, 1.017] | confirmed |
| `jump` | `LoLA (z)` | 0.744 | 0.063 | 0.217 | 689.3 | 601.8 | 0.873 [0.836, 0.907] | inconclusive |
| `jump` | `ReLA (z)` | 0.468 | 0.060 | 0.144 | 312.2 | 258.0 | 0.826 [0.707, 0.991] | falsified |
| `jump` | `CMA-ES (z)` | 0.747 | 0.063 | 0.223 | 687.9 | 557.0 | 0.810 [0.790, 0.835] | inconclusive |
| `jump` | `OpTI-BFM (TS)` | 0.991 | 0.078 | 0.433 | 566.9 | 554.4 | 0.978 [0.934, 1.028] | confirmed |
| `jump` | `OpTI-BFM (UCB)` | 0.990 | 0.076 | 0.424 | 599.0 | 581.6 | 0.971 [0.931, 1.011] | inconclusive |
| `jump` | `ANFIS (sep-CMA-ES)` | 0.996 | 0.316 | 0.673 | 634.3 | 610.2 | 0.962 [0.920, 1.003] | confirmed |
| `jump` | `Soft FB (z_r)` | 0.998 | 0.155 | 0.524 | 415.5 | 425.7 | 1.025 [0.937, 1.144] | confirmed |
| `roll` | `Frozen FB (z_r)` | 0.999 | 0.167 | 0.413 | 668.3 | 747.0 | 1.118 [1.038, 1.225] | confirmed |
| `roll` | `BLS` | 0.994 | 0.156 | 0.517 | 792.0 | 795.9 | 1.005 [0.970, 1.044] | confirmed |
| `roll` | `LoLA (z)` | 0.751 | 0.067 | 0.198 | 885.5 | 781.5 | 0.882 [0.844, 0.925] | inconclusive |
| `roll` | `ReLA (z)` | 0.443 | 0.072 | 0.141 | 294.0 | 238.4 | 0.811 [0.682, 0.994] | falsified |
| `roll` | `CMA-ES (z)` | 0.801 | 0.066 | 0.269 | 856.7 | 784.6 | 0.916 [0.869, 0.961] | inconclusive |
| `roll` | `OpTI-BFM (TS)` | 0.993 | 0.085 | 0.425 | 733.6 | 719.3 | 0.980 [0.877, 1.072] | inconclusive |
| `roll` | `OpTI-BFM (UCB)` | 0.992 | 0.084 | 0.423 | 784.2 | 715.0 | 0.912 [0.847, 0.974] | inconclusive |
| `roll` | `ANFIS (sep-CMA-ES)` | 0.997 | 0.527 | 0.739 | 830.7 | 840.6 | 1.012 [0.977, 1.046] | confirmed |
| `roll` | `Soft FB (z_r)` | 0.998 | 0.182 | 0.516 | 568.4 | 475.8 | 0.837 [0.702, 1.002] | inconclusive |
| `roll_fast` | `Frozen FB (z_r)` | 0.999 | 0.135 | 0.416 | 412.5 | 418.4 | 1.014 [0.951, 1.093] | confirmed |
| `roll_fast` | `BLS` | 0.991 | 0.105 | 0.531 | 472.0 | 451.1 | 0.956 [0.911, 0.996] | confirmed |
| `roll_fast` | `LoLA (z)` | 0.761 | 0.061 | 0.231 | 532.4 | 456.5 | 0.857 [0.803, 0.908] | inconclusive |
| `roll_fast` | `ReLA (z)` | 0.544 | 0.051 | 0.138 | 253.9 | 167.9 | 0.661 [0.589, 0.772] | falsified |
| `roll_fast` | `CMA-ES (z)` | 0.808 | 0.044 | 0.238 | 543.3 | 474.6 | 0.874 [0.833, 0.913] | inconclusive |
| `roll_fast` | `OpTI-BFM (TS)` | 0.994 | 0.057 | 0.422 | 439.0 | 429.1 | 0.977 [0.862, 1.075] | inconclusive |
| `roll_fast` | `OpTI-BFM (UCB)` | 0.994 | 0.058 | 0.421 | 453.6 | 434.8 | 0.958 [0.883, 1.035] | inconclusive |
| `roll_fast` | `ANFIS (sep-CMA-ES)` | 0.997 | 0.544 | 0.757 | 488.4 | 520.2 | 1.065 [1.028, 1.113] | confirmed |
| `roll_fast` | `Soft FB (z_r)` | 0.998 | 0.144 | 0.520 | 322.6 | 315.8 | 0.979 [0.868, 1.114] | confirmed |

</details>

### B.2 Relaxed budgets ($2\rho_{\text{task}}$ and $\alpha = 10^{-5}$) `[pre-registered]`

A verdict in parentheses marks cells that are not `inconclusive`. At $\alpha = 10^{-5}$, both `OpTI-BFM` arms are confirmed on 4 of 4 tasks (norms 232 to 286).

| Task | Method | $2\rho_{\text{task}}$: $\cos$ / $r^2$ / retention | $\alpha = 10^{-5}$: norm / $\cos$ / $r^2$ / retention |
|---|---|---|---|
| `stand` | `LoLA (z)` | 0.813 / 0.054 / 0.868 | 1,126 / 0.913 / 0.009 / 0.891 |
| `stand` | `ReLA (z)` | 0.492 / 0.045 / 0.524 (falsified) | 1,990 / 0.852 / 0.005 / 0.733 (falsified) |
| `stand` | `CMA-ES (z)` | 0.811 / 0.050 / 0.952 | 1,231 / 0.910 / 0.008 / 0.921 |
| `stand` | `Soft FB (z_r)` | 0.998 / 0.116 / 0.858 | 167 / 0.999 / 0.089 / 0.854 |
| `jump` | `LoLA (z)` | 0.773 / 0.034 / 0.849 | 1,447 / 0.902 / 0.008 / 0.882 |
| `jump` | `ReLA (z)` | 0.514 / 0.033 / 0.592 (falsified) | 1,999 / 0.824 / 0.005 / 0.659 (falsified) |
| `jump` | `CMA-ES (z)` | 0.771 / 0.034 / 0.823 | 1,324 / 0.895 / 0.006 / 0.810 |
| `jump` | `Soft FB (z_r)` | 0.998 / 0.095 / 0.955 | 168 / 0.998 / 0.089 / 0.973 (confirmed) |
| `roll` | `LoLA (z)` | 0.777 / 0.036 / 0.803 | 1,332 / 0.899 / 0.006 / 0.895 |
| `roll` | `ReLA (z)` | 0.529 / 0.049 / 0.658 (falsified) | 1,838 / 0.869 / 0.006 / 0.884 |
| `roll` | `CMA-ES (z)` | 0.821 / 0.039 / 0.906 | 1,185 / 0.932 / 0.008 / 0.741 (falsified) |
| `roll` | `Soft FB (z_r)` | 0.998 / 0.113 / 0.851 | 167 / 0.998 / 0.089 / 0.900 |
| `roll_fast` | `LoLA (z)` | 0.783 / 0.039 / 0.895 | 1,321 / 0.899 / 0.006 / 0.844 |
| `roll_fast` | `ReLA (z)` | 0.589 / 0.030 / 0.610 (falsified) | 1,880 / 0.843 / 0.005 / 0.665 (falsified) |
| `roll_fast` | `CMA-ES (z)` | 0.838 / 0.026 / 0.857 | 1,079 / 0.906 / 0.007 / 0.883 |
| `roll_fast` | `Soft FB (z_r)` | 0.999 / 0.086 / 0.979 (confirmed) | 162 / 0.999 / 0.089 / 0.929 |

At $\alpha = 10^{-5}$ (13 to 21 times $\rho_{\text{task}}$), projected `LoLA (z)` and `CMA-ES (z)` still return 64 to 222 points less than the unprojected latents.

### B.3 RQ2A reachability `[pre-registered]`

Recovery is the share of the gap closed by the projection. It is reported only for significant positive gaps.

| Task | Target | $J_{\text{ANFIS}}$ | $J_{\text{target}}$ | Gap [95% CI] | $J_{\text{proj}}$ (fixed) | $J_{\text{proj}}$ (learned) | Fixed recovery | Learned recovery | Verdict |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| `stand` | `LoLA (z)` | 871.9 | 884.7 | +12.8 [$-26.4$, +66.2] | 813.9 | 823.3 | n/a | n/a | `no_significant_gap` |
| `stand` | `CMA-ES (z)` | 871.9 | 863.9 | $-8.0$ [$-67.5$, +44.6] | 833.2 | 790.4 | n/a | n/a | `no_significant_gap` |
| `stand` | `ReLA (z)` | 871.9 | 456.0 | $-415.9$ [$-476.0$, $-356.3$] | 322.9 | 337.3 | n/a | n/a | `no_significant_gap` |
| `jump` | `LoLA (z)` | 634.3 | 689.3 | +55.0 [+26.1, +80.7] | 601.8 | 576.4 | $-58.9\%$ | $-105.1\%$ | `basis_norm_limit` |
| `jump` | `CMA-ES (z)` | 634.3 | 687.9 | +53.6 [+24.2, +81.3] | 557.0 | 545.2 | $-144.2\%$ | $-166.2\%$ | `basis_norm_limit` |
| `jump` | `ReLA (z)` | 634.3 | 312.2 | $-322.1$ [$-374.4$, $-261.6$] | 258.0 | 239.2 | n/a | n/a | `no_significant_gap` |
| `roll` | `LoLA (z)` | 830.7 | 885.5 | +54.9 [+27.2, +86.9] | 781.5 | 750.0 | $-89.7\%$ | $-147.1\%$ | `basis_norm_limit` |
| `roll` | `CMA-ES (z)` | 830.7 | 856.7 | +26.1 [$-13.8$, +60.5] | 784.6 | 803.0 | n/a | n/a | `no_significant_gap` |
| `roll` | `ReLA (z)` | 830.7 | 294.0 | $-536.7$ [$-612.3$, $-444.0$] | 238.4 | 263.3 | n/a | n/a | `no_significant_gap` |
| `roll_fast` | `LoLA (z)` | 488.4 | 532.4 | +44.0 [+21.3, +68.1] | 456.5 | 452.6 | $-72.4\%$ | $-81.3\%$ | `basis_norm_limit` |
| `roll_fast` | `CMA-ES (z)` | 488.4 | 543.3 | +54.9 [+33.9, +77.4] | 474.6 | 462.3 | $-25.0\%$ | $-47.5\%$ | `basis_norm_limit` |
| `roll_fast` | `ReLA (z)` | 488.4 | 253.9 | $-234.4$ [$-288.5$, $-170.3$] | 167.9 | 178.0 | n/a | n/a | `no_significant_gap` |

## Appendix C: Seed dispersion and View B tables

### C.1 Cross-seed 50D cosine vs 3-sensor 1D Wasserstein distance `[pre-registered]`

| Task | Method | Mean $\cos$ | Spearman ($\cos$ vs W1) | W1 (matched return) | W1 (unmatched return) |
|---|---|---:|---:|---:|---:|
| `stand` | `LoLA (z)` | 0.549 | $-0.215$ | 0.088 | 0.129 |
| `stand` | `CMA-ES (z)` | 0.596 | +0.055 | 0.131 | 0.162 |
| `jump` | `LoLA (z)` | 0.509 | +0.101 | 0.072 | 0.118 |
| `jump` | `CMA-ES (z)` | 0.530 | $-0.057$ | 0.109 | 0.162 |
| `roll` | `LoLA (z)` | 0.540 | +0.114 | 0.060 | 0.086 |
| `roll` | `CMA-ES (z)` | 0.636 | +0.033 | 0.092 | 0.142 |
| `roll_fast` | `LoLA (z)` | 0.523 | $-0.023$ | 0.098 | 0.121 |
| `roll_fast` | `CMA-ES (z)` | 0.619 | $-0.105$ | 0.091 | 0.122 |

`Frozen FB (z_r)` has mean cross-seed cosine 0.997 on all 4 tasks. Its latents differ across reference seeds, and the protocol does not measure its rollout dispersion.

### C.2 View B mean standardized gradients `(post-hoc / descriptive)`

<details markdown="1">
<summary>Full 36-row mean gradient table (4 tasks times 9 methods)</summary>

| Task | Method | $\bar{g}_{\text{upright}}$ | $\bar{g}_{\text{height}}$ | $\bar{g}_{\text{speed}}$ | Mean $J_{\text{base}}$ |
|---|---|---:|---:|---:|---:|
| `stand` | `Frozen FB (z_r)` | 1.345 | $-0.030$ | 0.001 | 701.8 |
| `stand` | `BLS` | 1.380 | 0.362 | 0.099 | 814.8 |
| `stand` | `LoLA (z)` | 0.874 | $-0.859$ | $-0.054$ | 884.7 |
| `stand` | `ReLA (z)` | $-0.113$ | 1.100 | 0.503 | 456.0 |
| `stand` | `CMA-ES (z)` | 0.739 | $-0.156$ | 0.163 | 863.9 |
| `stand` | `OpTI-BFM (TS)` | 1.249 | 1.562 | 0.218 | 799.4 |
| `stand` | `OpTI-BFM (UCB)` | 1.236 | 1.536 | 0.212 | 851.2 |
| `stand` | `ANFIS (sep-CMA-ES)` | 0.892 | $-0.641$ | 0.205 | 871.9 |
| `stand` | `Soft FB (z_r)` | 1.098 | 0.257 | $-0.052$ | 611.8 |
| `jump` | `Frozen FB (z_r)` | 1.255 | 0.521 | $-0.006$ | 527.0 |
| `jump` | `BLS` | 1.030 | 1.805 | 0.051 | 648.9 |
| `jump` | `LoLA (z)` | 0.625 | $-1.115$ | $-0.191$ | 689.3 |
| `jump` | `ReLA (z)` | $-0.069$ | 0.656 | 0.187 | 312.2 |
| `jump` | `CMA-ES (z)` | 0.472 | 0.281 | $-0.213$ | 687.9 |
| `jump` | `OpTI-BFM (TS)` | 1.170 | 1.357 | 0.260 | 566.9 |
| `jump` | `OpTI-BFM (UCB)` | 1.186 | 1.484 | 0.243 | 599.0 |
| `jump` | `ANFIS (sep-CMA-ES)` | 0.499 | 1.903 | $-0.268$ | 634.3 |
| `jump` | `Soft FB (z_r)` | 0.967 | 0.825 | $-0.071$ | 415.5 |
| `roll` | `Frozen FB (z_r)` | 1.324 | $-0.056$ | 0.017 | 668.3 |
| `roll` | `BLS` | 1.367 | 0.357 | 0.115 | 792.0 |
| `roll` | `LoLA (z)` | 0.724 | $-1.434$ | 0.074 | 885.5 |
| `roll` | `ReLA (z)` | $-0.250$ | 0.068 | 0.579 | 294.0 |
| `roll` | `CMA-ES (z)` | 0.543 | $-1.694$ | 0.060 | 856.7 |
| `roll` | `OpTI-BFM (TS)` | 1.245 | 1.262 | 0.367 | 733.6 |
| `roll` | `OpTI-BFM (UCB)` | 1.251 | 1.316 | 0.342 | 784.2 |
| `roll` | `ANFIS (sep-CMA-ES)` | 0.811 | 0.065 | 0.017 | 830.7 |
| `roll` | `Soft FB (z_r)` | 1.080 | 0.246 | $-0.039$ | 568.4 |
| `roll_fast` | `Frozen FB (z_r)` | 1.265 | $-0.097$ | 0.169 | 412.5 |
| `roll_fast` | `BLS` | 0.851 | 0.517 | 0.379 | 472.0 |
| `roll_fast` | `LoLA (z)` | 0.627 | $-0.992$ | 0.023 | 532.4 |
| `roll_fast` | `ReLA (z)` | $-0.006$ | 0.959 | 0.255 | 253.9 |
| `roll_fast` | `CMA-ES (z)` | 0.555 | $-0.424$ | 0.091 | 543.3 |
| `roll_fast` | `OpTI-BFM (TS)` | 1.150 | 0.902 | 0.493 | 439.0 |
| `roll_fast` | `OpTI-BFM (UCB)` | 1.158 | 0.834 | 0.480 | 453.6 |
| `roll_fast` | `ANFIS (sep-CMA-ES)` | 0.868 | 0.140 | 0.120 | 488.4 |
| `roll_fast` | `Soft FB (z_r)` | 0.929 | 0.177 | 0.079 | 322.6 |

</details>

## Appendix D: Delivery checklist, provenance, and reproducibility

| Sub-task / delivery | Status | Where (under the artifact directory) |
|---|---|---|
| RQ1 bounded-norm projection and random-$z$ null | Complete | `rq1_summary.csv`, `rq1_rollouts.csv`, `linear_probe.csv`, `null_linear.csv`, `verdicts.json`, `figures/quadruped_rq1_pareto.png` |
| RQ2A reachability and dispersion | Complete | `rq2a_reach.csv`, `rq2a_learned_rollouts.csv`, `rq2a_dispersion.csv`, `rq2a_dispersion_summary.csv`, `dispersion/`, `verdicts_rq2.json` |
| View B gradient plane | Complete | `view_b_gradients.csv`, `figures/quadruped_view_b.png` |
| RQ2B rule transplant and View A grids | Skipped (by plan) | `verdicts.json` and `manifest.json` record `skipped` and 0 episodes. `eligible_pairs_baseline.csv` is an unused eligibility listing. |

| Stage / arm | Finished | Running | Missing | Expected |
|---|---:|---:|---:|---:|
| `linear_probe.csv` rows | 5,760 | 0 | 0 | 5,760 |
| `null_linear.csv` rows | 6,400 | 0 | 0 | 6,400 |
| RQ1 rollout episodes | 10,800 | 0 | 0 | 10,800 |
| RQ2A learned-basis episodes | 1,200 | 0 | 0 | 1,200 |
| RQ2A dispersion episodes | 800 | 0 | 0 | 800 |
| Figures | 2 | 0 | 0 | 2 |

**Provenance.**

- Host: `idlab1` GPU0, run recorded at 2026-12-28T10:23:02Z, commit `a18ac1165918bfef300a9f06a0e8ca007be2d96a` (`git_dirty = false`).
- Artifact directory: `artifacts/posthoc-anfis-projection/quadruped-constrained-t3/`.
- Standard FB: `artifacts/runs/fb/quadruped-T6.5-zsrl-155/checkpoints/220000.pt` (sha256 `968d13de2c8920dd013cf4c8b02d6a99ceb19ff51a614ed46a21c40b39bddb6e`).
- Soft FB S2: `artifacts/runs/soft_fb/quadruped-softfb-min-b512-s3/checkpoints/300000.pt` (sha256 `8afc04d8ec761ea3441ab024714a5155233df068a267299aa8bbd245ed7351df`).
- Online `ANFIS`: `artifacts/anfis-mf-constraints/stage3-multidomain/quadruped_3d_t3/ft1000` to `ft1090`, `models/<task>_best.pt` (40 hashes in `manifest.json`), listed in `configs/latent-z-stability/manifests/constrained_anfis_t3/quadruped_clean_fb.json`.
- `ReLA (z)`: `configs/latent-z-stability/manifests/rela_final/quadruped_clean_fb.json`.
- Latents and baseline returns: `artifacts/latent-z-stability/stage_a_s2_optibfm_anfis_rela_merged/` (built at commit `386d8f3`).

**Command recorded in `manifest.json`** (run from the worktree):

```bash
cd /mnt/train-data-1-hdd/sam/zero-shot-rl/.worktrees/refresh-constrained-anfis
MUJOCO_GL=egl uv run python -m zero_shot_rl.analysis.posthoc_anfis_projection.run_stage_a \
  --domain quadruped --preset constrained_t3 \
  --latents-dir /mnt/train-data-1-hdd/sam/zero-shot-rl/artifacts/latent-z-stability/stage_a_s2_optibfm_anfis_rela_merged \
  --out-dir /mnt/train-data-1-hdd/sam/zero-shot-rl/artifacts/posthoc-anfis-projection/quadruped-constrained-t3 \
  --stage all --skip-rq2b --skip-view-a --resume --device cuda:0
```

**View B correlations** (CPU, not stored in the artifacts):

```bash
cd /mnt/train-data-1-hdd/sam/zero-shot-rl
.venv/bin/python - <<'EOF'
import pandas as pd
from scipy.stats import spearmanr
v = pd.read_csv("artifacts/posthoc-anfis-projection/quadruped-constrained-t3/view_b_gradients.csv")
base = ["Frozen FB (z_r)", "BLS", "ANFIS (sep-CMA-ES)", "Soft FB (z_r)"]
for name, sub in [("all", v), ("no ReLA", v[v.method != "ReLA (z)"]), ("4 methods", v[v.method.isin(base)])]:
    for task, g in sub.groupby("task"):
        print(name, task, len(g), {c: round(spearmanr(g.J_base, g[c])[0], 3) for c in ["g_torso_upright", "g_com_height", "g_torso_speed"]})
EOF
```
