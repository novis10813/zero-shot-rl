# Stability of Zero-Shot vs. Finetuned Latent $z$: Stage A Results

**Date:** 2026-12-08 (updated 2026-12-21 for tuned BLS and Soft FB S2, 2026-12-24 for $z_r$-initialized OpTI-BFM, and 2026-12-28 for `constrained_bounded` ANFIS and 800k-final `ReLA (z)`) · **Plan:** [Pre-Registration Plan](stability-plan.md) · **Branch:** `main`
**Commits:** `c20c748` (`walker` + partial `quadruped/stand`), `fbe8abf` (5-way parallel `quadruped` + `point_mass_maze` shards), `f6d4e8e` (`--mode merge` + `--mode analyze` with heterogeneous $d_z$), `8bb4f95` (OpTI-BFM `init=z_r` refresh), `7858abc` (Stage 3 ANFIS configs), `f8e4733` (`constrained_anfis_t3` manifests + `--mode replace`), `386d8f3` (`rela_final` manifests)
**Provenance:** Every metric and figure below is generated directly from `artifacts/latent-z-stability/stage_a_s2_optibfm_anfis_rela_merged/summary/stability_report_tables.md`, `stability_domain_summary.csv`, and `stability_per_task.csv` (1,080 latents / 21,600 episodes evaluated on `idlab1` GPU0 on held-out test seeds 25..44, with strict `M=1` batching except the S2 `Soft FB (z_r)` episodes, which used `eval_batch_size=10`). See [Appendix A](#appendix-a-run-status-operational-notes-and-stage-a-to-stage-b-gate) and [Appendix C](#appendix-c-reproducible-commands) for run provenance and regeneration commands.

---

## 0. Answer in Brief (BLUF)

- **Core Question:** Does online latent finetuning produce more stable latent vectors $z$ than zero-shot $z_r$ or offline BLS?
- **Verdict:** **Conditional (split between rollout/tail stability vs. latent/semantic stability).** Online finetuning with `CMA-ES (z)`, `LoLA (z)` and `ANFIS (sep-CMA-ES)` raises the worst-case return floor (CVaR-20%) above `Frozen FB (z_r)` on all three domains. Direct-$z$ search (`CMA-ES (z)`, `LoLA (z)`, `ReLA (z)`) *increases* between-$z$ return variance $\hat{\sigma}_z$ and causes large geometric and semantic divergence ($\overline{\cos} \approx 0.29\text{–}0.61$, angular std $37^\circ\text{–}53^\circ$, implied-$r$ corr $0.10\text{–}0.62$). At its 800k final checkpoints, `ReLA (z)` also falls below `Frozen FB (z_r)` in mean return and CVaR-20% on `quadruped` and `point_mass_maze`. **`ANFIS (sep-CMA-ES)` only partially confirms the pre-registered secondary check.** Its implied-reward correlation ($0.698 / 0.917 / 0.528$ on `walker / quadruped / point_mass_maze`) beats all three direct-$z$ arms on every domain. Only on `quadruped` is it also ahead of all three on both latent cosine and $\hat{\sigma}_z$. The arms do not share one setup: ANFIS comes from a different training setup, and `ReLA (z)` is now read at its last checkpoint while the other direct-$z$ arms use selected best checkpoints (Appendix A, notes 6 and 7). Re-running `OpTI-BFM` with strong $z_r$ prior anchoring (`init: z_r`) on `walker` and `point_mass_maze` makes both UCB and TS geometrically tight there ($\overline{\cos} = 0.990\text{–}1.000$) and yields the lowest overall $\hat{\sigma}_z$ on `walker` (3.5 for UCB), though at lower mean returns (373.1 / 369.9). `quadruped` `OpTI-BFM` was not re-run. Its numbers are the legacy T6.5 `init: prior`, `lam: 1.0` setting.

### Key Takeaways by Research Question

- **RQ1 (`[pre-registered]` Return variance decomposition, between-$z$ $\hat{\sigma}_z$ vs. within-$z$ $\hat{\sigma}_e$): Mixed (falsified on $\hat{\sigma}_z$ for direct-$z$ search, confirmed on $\hat{\sigma}_e$ except for `ReLA (z)` on `quadruped`).** `Frozen FB (z_r)` exhibits low 10k data-seed variance across all three domains ($\hat{\sigma}_z = 11.8 / 7.3 / 3.8$ on `walker / quadruped / point_mass_maze`). Per-task tuned `BLS` achieves $\hat{\sigma}_z = 5.0 / 20.1 / 13.6$ while lifting zero-shot returns over `Frozen FB (z_r)` on `walker` (333.1 vs. 326.2) and `quadruped` (709.2 vs. 638.1). Direct-$z$ online finetuning increases $\hat{\sigma}_z$ (`CMA-ES (z)` 26.4 / 9.6 / 109.3, `LoLA (z)` 30.1 / 13.4 / 69.0, `ReLA (z)` 49.4 / 28.6 / 115.7), while reducing within-$z$ rollout std $\hat{\sigma}_e$ on `walker` (141.2 $\to$ 98.4 for ReLA, 96.9 for LoLA, 103.4 for ANFIS) and `quadruped` (200.7 $\to$ 83.1 for LoLA, 114.2 for CMA-ES, 118.1 for ANFIS). `ReLA (z)` instead raises it on `quadruped` (200.7 $\to$ 257.7). `ANFIS (sep-CMA-ES)` has $\hat{\sigma}_z = 33.9 / 7.3 / 99.5$. `OpTI-BFM (UCB)` achieves $\hat{\sigma}_z = 3.5 / 19.3 / 1.2$ (`OpTI-BFM (TS)`: 16.7 / 18.0 / 1.3). The `walker` and `point_mass_maze` values are $z_r$-anchored, and the `quadruped` values are legacy `init: prior`.
- **RQ2 (`[pre-registered]` Tail robustness, CVaR-20% and worst-seed return): Yes for `CMA-ES (z)`, `LoLA (z)` and `ANFIS (sep-CMA-ES)`, no for `ReLA (z)` on `quadruped` and `point_mass_maze`.** The top online finetuning arms substantially lift the worst-20% latent floor on every domain: `CMA-ES (z)` reaches CVaR-20% 551.9 / 719.5 / 497.0 vs. `Frozen FB (z_r)` 279.7 / 584.4 / 225.3, and `ANFIS (sep-CMA-ES)` reaches 482.4 / 700.6 / 306.3. At domain level, even the worst single finetune seed (`Min-z`, averaged over tasks) of `CMA-ES (z)`, `LoLA (z)`, and `ANFIS (sep-CMA-ES)` consistently exceeds the *mean* return of `Frozen FB (z_r)` on `walker` and `point_mass_maze`. `ReLA (z)` CVaR-20% is 510.7 / 324.2 / 0.1.
- **RQ3 (`[pre-registered]` Latent geometry & semantic consistency, ANFIS vs. direct-$z$ secondary check): Partially confirmed for ANFIS.** The plan asks whether ANFIS has higher $\overline{\cos}$ and lower $\hat{\sigma}_z$ than direct-$z$ search. Direct-$z$ search reaches distant optima (`CMA-ES (z)` $\overline{\cos} = 0.564 / 0.595 / 0.484$, `LoLA (z)` $0.559 / 0.530 / 0.551$, `ReLA (z)` $0.607 / 0.466 / 0.292$).
    - Implied-$r$ corr: **yes on all 3 domains**. ANFIS has $0.698 / 0.917 / 0.528$, above `CMA-ES (z)`, `LoLA (z)` and `ReLA (z)`.
    - `quadruped`: **yes**. ANFIS has $\hat{\sigma}_z = 7.3$, $\overline{\cos} = 0.926$ and implied-$r$ corr $0.917$. It beats all three direct-$z$ arms on each of the three.
    - `walker`: yes on $\overline{\cos}$ (0.686, next best `ReLA (z)` 0.607), no on $\hat{\sigma}_z$. ANFIS has 33.9, above `CMA-ES (z)` 26.4 and `LoLA (z)` 30.1 and below `ReLA (z)` 49.4.
    - `point_mass_maze`: ANFIS beats `CMA-ES (z)` and `ReLA (z)` on $\hat{\sigma}_z$ (99.5 vs. 109.3 / 115.7) and $\overline{\cos}$ (0.525 vs. 0.484 / 0.292). It trails `LoLA (z)` on $\overline{\cos}$ (0.525 vs. 0.551) and $\hat{\sigma}_z$ (99.5 vs. 69.0), and beats it on implied-$r$ corr (0.528 vs. 0.418).
    - `(post-hoc / descriptive)` 8 of 40 `LoLA (z)` latents on `point_mass_maze` still equal $z_r$ (7 on `reach_bottom_left`, 1 on `reach_bottom_right`). Selection saw zero reward there and kept step 0, which can raise the `LoLA (z)` cosine. No `ReLA (z)` final latent equals $z_r$ (0/120).
    - `(post-hoc / descriptive)` The comparison with `ReLA (z)` mixes checkpoint rules. `ReLA (z)` is read at 800k, while `CMA-ES (z)`, `LoLA (z)` and ANFIS use selected best checkpoints.
- **RQ4 (`[pre-registered]` Stage A $\to$ Stage B gate & Secondary backbone reference): Stage B waived.** `Frozen FB (z_r)` on `walker` yields $\hat{\sigma}_z = 44.39 / 0.00 / 3.00 / 0.00$ (`stand / walk / run / flip`, domain mean $11.85 < 30.0$, $\overline{\cos} = 0.994$), and 11/12 tasks across all 3 domains fall below 30.0. Because 10k `ref_seed` subsampling is already insensitive on 11/12 tasks, Stage B (20 paired finetuning runs) was waived (Option A). Reported separately as `Secondary (Backbone Reference)`, the shared-hyperparameter Soft FB S2 (`q_aggregation=min`, `batch_size=512`, `uniform_volume`) remains geometrically tight ($\overline{\cos} = 0.996 / 0.996 / 0.953$) and improves `walker` (377.0 vs. `Frozen FB` 326.2) and `quadruped` (538.7 vs. prior Soft FB 421.7), though with higher rollout noise $\hat{\sigma}_e$ (161.3 on `walker`, 267.1 on `quadruped`) and higher `quadruped` $\hat{\sigma}_z$ (51.7). On `point_mass_maze`, under `weighted_z` (10k sparse offline rewards), `s3@820k` drops to Mean 15.0 / IQM 13.3 even though under the official goal-state `infer_z` protocol (seeds 25..44) it improves from 209.2 (prior Soft FB `s4@840k`) to 241.6 (`reach_top_left=727.2`, `reach_top_right=237.0`, `reach_bottom_left=2.3`, `reach_bottom_right=0.0`).

### Exploratory Observations `(post-hoc / descriptive)`

- **Many-to-one policy redundancy on `quadruped` `(post-hoc / descriptive)`:** `CMA-ES (z)` and `LoLA (z)` achieve very small between-$z$ return variance ($\hat{\sigma}_z = 9.6 / 13.4$, CVaR-20% 719.5 / 731.8) despite large latent and implied-reward divergence ($\overline{\cos} = 0.595 / 0.530$, implied-$r$ corr 0.281 / 0.268). Distinct points on the $\sqrt{d_z}$-sphere induce distinct implied rewards yet nearly identical high-return quadruped behaviors.
- **`ReLA (z)` final checkpoints diverge on `quadruped` and `point_mass_maze` `(post-hoc / descriptive)`:** Arrows read `*_best.pt` $\to$ 800k `*_final.pt`. In `*_best.pt`, 49 of 120 latents equaled $z_r$ (1/40 on `walker`, 35/40 on `quadruped`, 13/40 on `point_mass_maze`), so the earlier `quadruped` cosine came mostly from latents that had not moved.
    - `quadruped`: Mean 654.1 $\to$ 413.3 (below `Frozen FB (z_r)` 638.1), $\overline{\cos}$ 0.944 $\to$ 0.466, implied-$r$ corr 0.851 $\to$ 0.464, $\hat{\sigma}_z$ 14.3 $\to$ 28.6.
    - `point_mass_maze`: Mean 255.6 $\to$ 93.7, $\overline{\cos}$ 0.644 $\to$ 0.292, implied-$r$ corr 0.300 $\to$ 0.174, $\hat{\sigma}_z$ 71.4 $\to$ 115.7. Only `reach_top_left` still earns reward, at Mean 374.7 with $\hat{\sigma}_z = 462.8$ (`Frozen FB (z_r)` 917.6).
    - `walker` stays near its prior level: Mean 607.0 $\to$ 597.6, $\overline{\cos}$ 0.622 $\to$ 0.607, $\hat{\sigma}_z$ 47.3 $\to$ 49.4.
- **Per-task tuned `BLS` eliminates the `quadruped` policy cliff `(post-hoc / descriptive)`:** Tightening `target_cos` from 0.95 to 0.98–0.995 with per-task `lr` and `top_frac` keeps `BLS` geometrically tight ($\overline{\cos} = 0.994 / 0.997$, angular std $4.1^\circ / 2.7^\circ$) while raising `quadruped` mean return to 709.2 (CVaR-20% 663.2, below the refreshed `ANFIS (sep-CMA-ES)` at 738.8) and cutting `quadruped` $\hat{\sigma}_z$ to 20.1 and `walker` $\hat{\sigma}_z$ to 5.0 (lowest among offline methods on `walker`).
- **The `ANFIS (sep-CMA-ES)` refresh moves each domain differently `(post-hoc / descriptive)`:** Arrows read legacy T6.5 model $\to$ `constrained_bounded` model with 3 terms per reward sensor. Several things changed at once, so no delta isolates one cause (Appendix A, note 6).
    - `quadruped` (3 sensors, 27 rules, up from 4 sensors and 36 rules with `torso_vel_x` dropped) improves. Mean 709.8 $\to$ 738.8, IQM 718.6 $\to$ 740.0, CVaR-20% 636.4 $\to$ 700.6, $\hat{\sigma}_z$ 28.6 $\to$ 7.3, $\hat{\sigma}_e$ 152.4 $\to$ 118.1, $\overline{\cos}$ 0.920 $\to$ 0.926, implied-$r$ corr 0.915 $\to$ 0.917. Its $\hat{\sigma}_z$ now matches `Frozen FB (z_r)` (7.3) and is the lowest among online methods.
    - `walker` (4 sensors, 81 rules, 429 parameters, up from 36 rules and 200) has similar return but less stability. Mean 539.4 $\to$ 542.5 and IQM 540.7 $\to$ 546.9 (`stand` 780.9 $\to$ 798.1, `flip` 465.5 $\to$ 501.8). CVaR-20% drops 507.7 $\to$ 482.4, $\hat{\sigma}_z$ rises 12.3 $\to$ 33.9 (`walk` 18.6 $\to$ 63.7), $\overline{\cos}$ falls 0.800 $\to$ 0.686, and implied-$r$ corr falls 0.804 $\to$ 0.698. ANFIS no longer has the lowest $\hat{\sigma}_z$ among online methods (`OpTI-BFM (UCB)` 3.5, `CMA-ES (z)` 26.4) or the lowest $\hat{\sigma}_e$ (`LoLA (z)` 96.9, `ReLA (z)` 98.4, ANFIS 103.4).
    - `point_mass_maze` (`pos_x`, `pos_y` only, 9 rules, 39 parameters, velocity sensors dropped) gets worse. Mean 500.0 $\to$ 413.2, IQM 505.6 $\to$ 408.6, CVaR-20% 405.5 $\to$ 306.3, $\hat{\sigma}_z$ 65.4 $\to$ 99.5, $\overline{\cos}$ 0.617 $\to$ 0.525. `reach_top_right` falls 757.2 $\to$ 517.9, and 4 of 10 seeds score near 0 on `reach_bottom_right`. `reach_top_left` stays strong (919.5 $\to$ 906.0) with much tighter latents ($\overline{\cos}$ 0.358 $\to$ 0.825).
- **Prior-anchored `OpTI-BFM` (`init: z_r`) lifts `walker` stability and removes sparse-maze drift `(post-hoc / descriptive)`:** Replacing the legacy T6.5 `init: prior, lam: 1.0` runs with `init: z_r, lam: 1000.0, sigma: 1.0` on `walker` eliminates the previous `walker/run` bimodality ($\hat{\sigma}_z$: 44.9 / 44.6 $\to$ 0.0 / 7.5) and delivers major domain-wide gains (`OpTI-BFM (UCB)` Mean 336.0 $\to$ 373.1, $\hat{\sigma}_z$ 30.9 $\to$ 3.5, $\overline{\cos}$ 0.884 $\to$ 0.991, and `OpTI-BFM (TS)` Mean 347.6 $\to$ 369.9, $\hat{\sigma}_z$ 30.2 $\to$ 16.7, $\overline{\cos}$ 0.896 $\to$ 0.990). On `point_mass_maze` (`init: z_r, lam: 10000.0, sigma: 1.0`), `reach_top_left` no longer collapses online (0/10 step-0 fallbacks vs. 10/10 previously, Mean 894.3 / 892.2 vs. 926.6 / 923.8 due to the post-12/10 reference-set RNG stream), while the 3 zero-start sparse tasks (`reach_top_right`, `reach_bottom_left`, `reach_bottom_right`) stay at 0.0 because zero observed rollout rewards keep the strongly regularized posterior anchored at the zero-return $z_r$ prior ($\overline{\cos} = 0.999\text{–}1.000$, $\hat{\sigma}_z = 0.0$).

---

## 1. Figures & Domain-Level Summary

> Note: `Secondary (Backbone Reference)` (`Soft FB (z_r)`) changes the pretrained backbone and is visually separated from Frozen-FB test-time inference (`Frozen FB (z_r)`, `BLS`) and online finetuning arms in all plots and tables.

> Implied-reward correlation is offline. Each latent's implied reward $B(s)^\top \Sigma_B^{-1} z$ is computed on one fixed set of 10,000 dataset states (`ref_seed 42`), not on rollout states.

![Stage A Variance Decomposition](figures/variance_decomposition.png)

*Figure 1: Blue bars ($\hat{\sigma}_z$) measure how much mean return varies across 10 independently produced latent vectors $z$ (data-subsample or finetune-seed variance), while orange bars ($\hat{\sigma}_e$) measure rollout noise across the 20 held-out environment seeds for the same fixed $z$. Lower is better for both. The vertical dashed line separates the Frozen-FB primary arms (left) from the `Soft FB (z_r)` backbone reference (right).*

![Stage A Per-Latent Return Spread](figures/per_z_return_spread.png)

*Figure 2: Per-latent mean return distributions across 10 independent latents per `(domain, task, method)` cell (each dot averages 20 held-out test episodes on seeds 25..44).*

### Domain: `walker`

| Group | Method | Mean | IQM | CVaR-20% | Min-z | IQR | $\hat{\sigma}_z$ | $\hat{\sigma}_e$ | `std_z_mean` | ICC | CV | $\overline{\cos}$ | Ang. Std (°) | Implied $r$ Corr |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Primary (Zero-shot / Offline) | Frozen FB (z_r) | 326.2 | 326.9 | 279.7 | 267.4 | 54.2 | 11.8 | 141.2 | 36.0 | 0.020 | 0.026 | 0.994 | 4.4 | 0.984 |
| Primary (Zero-shot / Offline) | BLS | 333.1 | 332.8 | 303.4 | 295.6 | 33.6 | 5.0 | 125.7 | 23.8 | 0.012 | 0.029 | 0.994 | 4.1 | 0.988 |
| Primary (Online Finetuned) | CMA-ES (z) | 610.3 | 614.2 | 551.9 | 540.1 | 48.1 | 26.4 | 139.0 | 41.0 | 0.036 | 0.044 | 0.564 | 38.8 | 0.427 |
| Primary (Online Finetuned) | ANFIS (sep-CMA-ES) | 542.5 | 546.9 | 482.4 | 469.0 | 56.1 | 33.9 | 103.4 | 41.8 | 0.129 | 0.075 | 0.686 | 31.1 | 0.698 |
| Primary (Online Finetuned) | LoLA (z) | 593.7 | 595.7 | 542.7 | 523.3 | 42.2 | 30.1 | 96.9 | 37.2 | 0.089 | 0.053 | 0.559 | 39.1 | 0.505 |
| Primary (Online Finetuned) | ReLA (z) | 597.6 | 605.7 | 510.7 | 498.9 | 66.2 | 49.4 | 98.4 | 56.3 | 0.166 | 0.082 | 0.607 | 36.5 | 0.619 |
| Primary (Online Finetuned) | OpTI-BFM (UCB) | 373.1 | 371.5 | 341.9 | 335.4 | 30.4 | 3.5 | 123.2 | 25.8 | 0.001 | 0.008 | 0.991 | 5.1 | 0.979 |
| Primary (Online Finetuned) | OpTI-BFM (TS) | 369.9 | 372.8 | 323.9 | 308.6 | 42.5 | 16.7 | 120.3 | 33.1 | 0.026 | 0.042 | 0.990 | 4.8 | 0.976 |
| Secondary (Backbone Reference) | Soft FB (z_r) | 377.0 | 380.0 | 323.1 | 310.2 | 43.2 | 9.9 | 161.3 | 37.2 | 0.003 | 0.023 | 0.996 | 3.4 | 0.988 |

### Domain: `quadruped`

| Group | Method | Mean | IQM | CVaR-20% | Min-z | IQR | $\hat{\sigma}_z$ | $\hat{\sigma}_e$ | `std_z_mean` | ICC | CV | $\overline{\cos}$ | Ang. Std (°) | Implied $r$ Corr |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Primary (Zero-shot / Offline) | Frozen FB (z_r) | 638.1 | 636.3 | 584.4 | 568.9 | 48.4 | 7.3 | 200.7 | 42.6 | 0.007 | 0.013 | 0.997 | 2.8 | 0.972 |
| Primary (Zero-shot / Offline) | BLS | 709.2 | 712.3 | 663.2 | 645.8 | 36.5 | 20.1 | 117.4 | 32.6 | 0.038 | 0.026 | 0.997 | 2.7 | 0.984 |
| Primary (Online Finetuned) | CMA-ES (z) | 759.9 | 762.3 | 719.5 | 712.0 | 32.7 | 9.6 | 114.2 | 27.5 | 0.016 | 0.013 | 0.595 | 37.2 | 0.281 |
| Primary (Online Finetuned) | ANFIS (sep-CMA-ES) | 738.8 | 740.0 | 700.6 | 690.4 | 22.4 | 7.3 | 118.1 | 27.3 | 0.007 | 0.008 | 0.926 | 14.9 | 0.917 |
| Primary (Online Finetuned) | LoLA (z) | 765.1 | 766.9 | 731.8 | 725.8 | 20.8 | 13.4 | 83.1 | 23.0 | 0.036 | 0.016 | 0.530 | 40.7 | 0.268 |
| Primary (Online Finetuned) | ReLA (z) | 413.3 | 416.8 | 324.2 | 292.2 | 87.0 | 28.6 | 257.7 | 66.6 | 0.020 | 0.057 | 0.466 | 44.1 | 0.464 |
| Primary (Online Finetuned) | OpTI-BFM (UCB) | 699.7 | 702.7 | 652.0 | 639.2 | 37.5 | 19.3 | 113.6 | 33.1 | 0.067 | 0.032 | 0.999 | 1.7 | 0.992 |
| Primary (Online Finetuned) | OpTI-BFM (TS) | 673.9 | 674.6 | 624.2 | 610.2 | 37.6 | 18.0 | 126.7 | 36.1 | 0.054 | 0.029 | 0.999 | 1.4 | 0.995 |
| Secondary (Backbone Reference) | Soft FB (z_r) | 538.7 | 547.6 | 421.4 | 399.2 | 94.5 | 51.7 | 267.1 | 79.6 | 0.038 | 0.097 | 0.996 | 3.4 | 0.974 |

### Domain: `point_mass_maze`

| Group | Method | Mean | IQM | CVaR-20% | Min-z | IQR | $\hat{\sigma}_z$ | $\hat{\sigma}_e$ | `std_z_mean` | ICC | CV | $\overline{\cos}$ | Ang. Std (°) | Implied $r$ Corr |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Primary (Zero-shot / Offline) | Frozen FB (z_r) | 230.3 | 230.3 | 225.3 | 223.2 | 2.8 | 3.8 | 9.0 | 4.3 | 0.122 | 1.038 | 0.964 | 10.2 | 0.932 |
| Primary (Zero-shot / Offline) | BLS | 5.4 | 0.6 | 0.0 | 0.0 | 1.7 | 13.6 | 1.2 | 13.6 | 0.323 | 2.410 | 0.937 | 13.8 | 0.821 |
| Primary (Online Finetuned) | CMA-ES (z) | 681.2 | 710.6 | 497.0 | 427.2 | 74.6 | 109.3 | 125.2 | 115.4 | 0.299 | 0.222 | 0.484 | 43.0 | 0.100 |
| Primary (Online Finetuned) | ANFIS (sep-CMA-ES) | 413.2 | 408.6 | 306.3 | 293.9 | 138.3 | 99.5 | 108.5 | 102.8 | 0.422 | 0.814 | 0.525 | 41.8 | 0.528 |
| Primary (Online Finetuned) | LoLA (z) | 468.5 | 438.5 | 433.3 | 432.4 | 10.6 | 69.0 | 42.5 | 70.7 | 0.218 | 0.716 | 0.551 | 39.7 | 0.418 |
| Primary (Online Finetuned) | ReLA (z) | 93.7 | 78.7 | 0.1 | 0.0 | 224.4 | 115.7 | 16.2 | 115.8 | 0.280 | 0.618 | 0.292 | 53.1 | 0.174 |
| Primary (Online Finetuned) | OpTI-BFM (UCB) | 223.6 | 223.7 | 221.2 | 221.1 | 2.9 | 1.2 | 5.8 | 1.8 | 0.010 | 0.005 | 1.000 | 0.0 | 1.000 |
| Primary (Online Finetuned) | OpTI-BFM (TS) | 223.0 | 222.9 | 220.7 | 219.4 | 2.0 | 1.3 | 6.4 | 1.9 | 0.017 | 0.006 | 0.999 | 1.0 | 0.987 |
| Secondary (Backbone Reference) | Soft FB (z_r) | 15.0 | 13.3 | 3.0 | 2.8 | 11.7 | 6.0 | 33.5 | 12.2 | 0.285 | 0.597 | 0.953 | 11.8 | 0.900 |

---

## Appendix A — Run Status, Operational Notes, and Stage A to Stage B Gate

### A.1 Run Status

All 9 arms completed 100% of planned evaluations (10 latents $\times$ 20 held-out test seeds 25..44 $\times$ 12 tasks = 2,400 episodes per arm; 21,600 episodes total).

The published 25..44 tables still include 8 legacy T6.5 Maze `LoLA (z)` checkpoints that fell back to the untrained step-0 latent (`reach_bottom_left` 7, `reach_bottom_right` 1). T6.5 ran at `601c1e0`, before `22d9b3d` excluded step 0 from best-checkpoint selection.

| Group | Arm | Finished (latents) | Running | Missing | Expected |
|---|---|---:|---:|---:|---:|
| Primary (Zero-shot / Offline) | `Frozen FB (z_r)` | 120 | 0 | 0 | 120 |
| Primary (Zero-shot / Offline) | `BLS` | 120 | 0 | 0 | 120 |
| Primary (Online Finetuned) | `CMA-ES (z)` | 120 | 0 | 0 | 120 |
| Primary (Online Finetuned) | `ANFIS (sep-CMA-ES)` | 120 | 0 | 0 | 120 |
| Primary (Online Finetuned) | `LoLA (z)` | 120 | 0 | 0 | 120 |
| Primary (Online Finetuned) | `ReLA (z)` | 120 | 0 | 0 | 120 |
| Primary (Online Finetuned) | `OpTI-BFM (UCB)` | 120 | 0 | 0 | 120 |
| Primary (Online Finetuned) | `OpTI-BFM (TS)` | 120 | 0 | 0 | 120 |
| Secondary (Backbone Reference) | `Soft FB (z_r)` | 120 | 0 | 0 | 120 |
| **Total** | **9 arms (3 domains $\times$ 4 tasks)** | **1,080** | **0** | **0** | **1,080** |

### A.2 Operational & Deviation Notes

1. **`CEM (z)` excluded:** T6.5 saved only summary CSVs (`baseline_table6.csv`, `table6.csv`, `config_resolved.yaml`) for `quadruped/cem_z` and `point_mass_maze/cem_z` without `.pt` checkpoints on `idlab1`; all 6 remaining online methods had 100% of `.pt` checkpoints present (240 per domain, 720 total).
2. **Sharded execution & merge:** `walker` (all 4 tasks) plus 76/90 latents of `quadruped/stand` ran sequentially on `idlab1` GPU0 at `c20c748`. To accelerate wall-clock completion without changing evaluation semantics (strict `M=1` on `idlab1` GPU0), the remaining `quadruped` tasks and `point_mass_maze` ran as 5 parallel task shards at `fbe8abf` and were merged + analyzed at `f6d4e8e` after updating `save_latents_bundle` / `load_latents_bundle` to store per-domain arrays (`Z__<domain>`) for heterogeneous latent dimensions (`walker` and `quadruped` use $d_z = 50$; `point_mass_maze` uses $d_z = 100$).
3. **Stage A $\to$ Stage B gate waived:** `Frozen FB (z_r)` exceeded the 30.0 threshold on only 1 of 12 tasks (`walker/stand`: $\hat{\sigma}_z = 44.39$), while the `walker` domain mean was 11.85 (and 0.00 / 3.00 / 0.00 on `walk / run / flip`, plus $< 30$ on all 8 `quadruped` and `point_mass_maze` tasks). Based on this evidence, the user approved waiving Stage B (Option A).
4. **2026-12-21 refresh (per-task tuned `BLS` + Soft FB S2):** Re-evaluated `BLS` on `walker` and `quadruped` (`point_mass_maze` unchanged) with per-task tuned hyperparameters (`target_cos / lr / top_frac`, `anchor=z_r`, `steps=500`) and `Soft FB (z_r)` with shared-hyperparameter S2 checkpoints (`q_aggregation=min`, `batch_size=512`, `uniform_volume`), merged into `artifacts/latent-z-stability/stage_a_s2_merged/`:
   - The S2 `Soft FB (z_r)` episodes of this bundle were evaluated with `eval_batch_size=10`, not the strict `M=1` of the other arms. New runs pass `--softfb-config configs/latent-z-stability/softfb_s2_checkpoints.json` and `--bls-config configs/latent-z-stability/bls_tuned_s2.json`, and evaluate at `M=1` by default, so they need not match these episodes one for one.
   - Tuned `BLS` (`walker`): `stand` 0.99/0.03/0.10, `walk` 0.995/0.03/0.05, `run` 0.995/0.003/0.20, `flip` 0.995/0.003/0.20.
   - Tuned `BLS` (`quadruped`): `stand` 0.99/0.03/0.20, `jump` 0.98/0.03/0.05, `roll` 0.99/0.03/0.20, `roll_fast` 0.98/0.003/0.05.
   - Soft FB S2 checkpoints: `walker` `artifacts/runs/soft_fb/walker-softfb-min-b512-s4/checkpoints/900000.pt` (sha256 `dbe0712a4613cea8...`), `quadruped` `artifacts/runs/soft_fb/quadruped-softfb-min-b512-s3/checkpoints/300000.pt` (sha256 `8afc04d8ec761ea3...`), `point_mass_maze` `artifacts/runs/soft_fb/point_mass_maze-softfb-min-b512-s3/checkpoints/820000.pt` (sha256 `d096e3d548b227ef...`).
5. **2026-12-24 refresh (`OpTI-BFM` `init: z_r` rerun):** Re-ran `OpTI-BFM (UCB)` and `OpTI-BFM (TS)` at commit `8bb4f95` on `walker` (20 runs on `idlab1`, `init: z_r`, `lam: 1000.0`, `sigma: 1.0`) and `point_mass_maze` (20 runs on DiCOS Slurm array 8842870, `init: z_r`, `lam: 10000.0`, `sigma: 1.0`, synced to `idlab1`; outputs in `artifacts/optibfm-zr-rerun/{walker,maze}/`), replacing legacy T6.5 `init: prior, lam: 1.0` runs that collapsed online or fell back to step 0. Incrementally evaluated 3,200 new inference episodes on `idlab1` GPU0 (eval seeds 25..44) and merged on top of `stage_a_s2_merged` into `artifacts/latent-z-stability/stage_a_s2_optibfm_merged/`. All other methods and all of `quadruped` are byte-for-byte unchanged.
6. **2026-12-28 refresh (`ANFIS (sep-CMA-ES)` with `constrained_bounded`, 3 terms per reward sensor):** Replaced all ANFIS latents (finetune seeds 1000..1090 on 12 tasks) with Stage 3 checkpoints of the [`anfis-mf-constraints` study](../anfis-mf-constraints/report.md) (`walker_4d_t3`, `quadruped_3d_t3`, `maze_2d_t3`, configs at `7858abc`, 800k steps, CUDA). Checkpoints were selected on eval seeds 5..24, disjoint from test seeds 25..44. They are listed in `configs/latent-z-stability/manifests/constrained_anfis_t3/`. The 2,400 re-evaluated episodes (seeds 25..44) were spliced over `stage_a_s2_optibfm_merged` with `--mode replace` into `artifacts/latent-z-stability/stage_a_s2_optibfm_anfis_merged/`. Every non-ANFIS table row is identical to the previous version.
    - **What changed against the legacy T6.5 ANFIS:** MF parameterization (unconstrained to bounded and ordered), rule grid and sensor set (36 rules per domain to 81 / 27 / 9), training device (CPU to CUDA), and the reference-set random stream (changed on 2026-12-10). The before and after numbers are therefore not an ablation of any single change.
    - **Deviation from the plan:** The plan takes online latents from T6.5 artifacts. The refreshed ANFIS arm does not come from them, and its configuration was chosen after seeing `anfis-mf-constraints` results (post-hoc). Its warm-start $z_r$ differs from the one behind the other T6.5 online arms, so ANFIS against direct-$z$ is no longer a same-start comparison.
7. **2026-12-28 refresh (`ReLA (z)` at 800k final checkpoints):** Replaced all 120 `ReLA (z)` latents (finetune seeds 1000..1090 on 12 tasks) with the `*_final.pt` checkpoints of the same T6.5 runs, listed in `configs/latent-z-stability/manifests/rela_final/` (`386d8f3`). The 2,400 re-evaluated episodes (seeds 25..44, `idlab1` GPU0) are in `artifacts/latent-z-stability/stage_a_rela_final_shard/`. They were spliced over `stage_a_s2_optibfm_anfis_merged` with `--mode replace` into `artifacts/latent-z-stability/stage_a_s2_optibfm_anfis_rela_merged/`. Every non-`ReLA (z)` table row is identical to the previous version.
    - **Why:** In the `*_best.pt` checkpoints, 49 of 120 latents equaled $z_r$ (maximum absolute difference below $10^{-5}$). None of the `*_final.pt` latents does.
    - **Catch (post-hoc):** The switch was made after seeing the `*_best.pt` results. `ReLA (z)` is now read at its last checkpoint, while `CMA-ES (z)`, `LoLA (z)` and ANFIS use selected best checkpoints.
8. **Backbone selection:** the Frozen FB backbones are selected checkpoints, not average pretraining runs. For `quadruped` (seed 3 at 220k) and `point_mass_maze` (seed 2 at 840k), T6.5 took the step with the highest 5-seed all-task IQM during pretraining and then the best seed at that step. `walker` uses the 660k checkpoint `zero-shot-rl-297`, inherited from T4.1.3.1.

### A.3 Stage A -> Stage B Gate (`Frozen FB (z_r)` on `walker` clean, threshold $\hat{\sigma}_z > 30.0$)

| Task | Mean Return | $\hat{\sigma}_z$ | $\hat{\sigma}_e$ | ICC | Threshold | Exceeds Gate? |
|---|---:|---:|---:|---:|---:|---|
| `stand` | 559.6 | 44.39 | 153.59 | 0.077 | 30.0 | YES |
| `walk` | 312.5 | 0.00 | 247.09 | 0.000 | 30.0 | NO |
| `run` | 116.6 | 3.00 | 84.50 | 0.001 | 30.0 | NO |
| `flip` | 316.0 | 0.00 | 79.46 | 0.000 | 30.0 | NO |

- Walker `Frozen FB (z_r)` mean $\hat{\sigma}_z = 11.85$, max $\hat{\sigma}_z = 44.39$ (any task > 30.0: **TRIGGERED**; domain mean > 30.0: **NOT TRIGGERED**).

## Appendix B — Per-Task Stability Breakdown

<details markdown="1">
<summary>Full 108-row per-task stability breakdown (3 domains × 9 methods × 4 tasks)</summary>

| Domain | Group | Method | Task | Mean | IQM | CVaR-20% | Min-z | $\hat{\sigma}_z$ | $\hat{\sigma}_e$ | ICC | $\overline{\cos}$ | Implied $r$ Corr |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `walker` | primary_offline | Frozen FB (z_r) | `stand` | 559.6 | 563.2 | 483.0 | 462.7 | 44.4 | 153.6 | 0.077 | 0.994 | 0.981 |
| `walker` | primary_offline | Frozen FB (z_r) | `walk` | 312.5 | 317.2 | 242.0 | 217.5 | 0.0 | 247.1 | 0.000 | 0.993 | 0.985 |
| `walker` | primary_offline | Frozen FB (z_r) | `run` | 116.6 | 114.9 | 94.7 | 92.3 | 3.0 | 84.5 | 0.001 | 0.994 | 0.982 |
| `walker` | primary_offline | Frozen FB (z_r) | `flip` | 316.0 | 312.4 | 299.1 | 297.0 | 0.0 | 79.5 | 0.000 | 0.994 | 0.986 |
| `walker` | primary_offline | BLS | `stand` | 618.1 | 618.4 | 586.7 | 582.6 | 0.0 | 121.7 | 0.000 | 0.995 | 0.989 |
| `walker` | primary_offline | BLS | `walk` | 269.3 | 266.8 | 228.8 | 212.2 | 0.0 | 245.6 | 0.000 | 0.994 | 0.987 |
| `walker` | primary_offline | BLS | `run` | 96.9 | 95.0 | 77.3 | 72.4 | 7.6 | 69.7 | 0.012 | 0.994 | 0.987 |
| `walker` | primary_offline | BLS | `flip` | 348.1 | 350.8 | 320.8 | 315.2 | 12.5 | 65.7 | 0.035 | 0.994 | 0.989 |
| `walker` | primary_online | CMA-ES (z) | `stand` | 844.9 | 837.1 | 792.5 | 788.4 | 28.1 | 186.4 | 0.022 | 0.534 | 0.358 |
| `walker` | primary_online | CMA-ES (z) | `walk` | 763.6 | 777.4 | 663.5 | 651.7 | 42.7 | 189.9 | 0.048 | 0.587 | 0.468 |
| `walker` | primary_online | CMA-ES (z) | `run` | 276.0 | 278.5 | 243.5 | 239.5 | 13.0 | 79.8 | 0.026 | 0.580 | 0.434 |
| `walker` | primary_online | CMA-ES (z) | `flip` | 556.8 | 563.7 | 508.3 | 481.0 | 22.0 | 99.9 | 0.046 | 0.556 | 0.448 |
| `walker` | primary_online | ANFIS (sep-CMA-ES) | `stand` | 798.1 | 805.4 | 745.0 | 730.1 | 19.5 | 119.6 | 0.026 | 0.917 | 0.918 |
| `walker` | primary_online | ANFIS (sep-CMA-ES) | `walk` | 649.7 | 656.9 | 542.7 | 528.8 | 63.7 | 182.2 | 0.109 | 0.653 | 0.732 |
| `walker` | primary_online | ANFIS (sep-CMA-ES) | `run` | 220.5 | 222.2 | 178.6 | 156.6 | 29.4 | 49.8 | 0.259 | 0.352 | 0.308 |
| `walker` | primary_online | ANFIS (sep-CMA-ES) | `flip` | 501.8 | 503.1 | 463.2 | 460.5 | 23.0 | 62.2 | 0.120 | 0.821 | 0.836 |
| `walker` | primary_online | LoLA (z) | `stand` | 801.5 | 802.9 | 745.9 | 733.2 | 32.8 | 108.2 | 0.084 | 0.535 | 0.485 |
| `walker` | primary_online | LoLA (z) | `walk` | 780.0 | 781.3 | 712.9 | 682.4 | 38.0 | 130.1 | 0.079 | 0.609 | 0.539 |
| `walker` | primary_online | LoLA (z) | `run` | 290.0 | 290.4 | 263.1 | 262.9 | 16.8 | 62.6 | 0.067 | 0.617 | 0.566 |
| `walker` | primary_online | LoLA (z) | `flip` | 503.4 | 508.1 | 448.9 | 414.8 | 32.9 | 86.6 | 0.126 | 0.474 | 0.429 |
| `walker` | primary_online | ReLA (z) | `stand` | 753.6 | 780.9 | 530.7 | 526.4 | 130.4 | 178.1 | 0.349 | 0.508 | 0.484 |
| `walker` | primary_online | ReLA (z) | `walk` | 864.3 | 867.0 | 837.5 | 828.5 | 3.6 | 77.3 | 0.002 | 0.659 | 0.682 |
| `walker` | primary_online | ReLA (z) | `run` | 273.1 | 274.2 | 249.9 | 238.5 | 13.9 | 41.0 | 0.103 | 0.651 | 0.667 |
| `walker` | primary_online | ReLA (z) | `flip` | 499.4 | 500.7 | 424.9 | 402.4 | 50.0 | 97.3 | 0.209 | 0.611 | 0.641 |
| `walker` | primary_online | OpTI-BFM (UCB) | `stand` | 512.5 | 511.7 | 463.3 | 442.7 | 0.0 | 194.8 | 0.000 | 0.984 | 0.954 |
| `walker` | primary_online | OpTI-BFM (UCB) | `walk` | 440.1 | 433.8 | 394.8 | 390.9 | 13.9 | 179.4 | 0.006 | 0.988 | 0.978 |
| `walker` | primary_online | OpTI-BFM (UCB) | `run` | 176.8 | 178.0 | 159.5 | 158.0 | 0.0 | 58.8 | 0.000 | 0.995 | 0.991 |
| `walker` | primary_online | OpTI-BFM (UCB) | `flip` | 363.1 | 362.5 | 349.9 | 349.8 | 0.0 | 59.7 | 0.000 | 0.996 | 0.994 |
| `walker` | primary_online | OpTI-BFM (TS) | `stand` | 484.1 | 498.9 | 375.1 | 330.1 | 55.9 | 187.3 | 0.082 | 0.973 | 0.926 |
| `walker` | primary_online | OpTI-BFM (TS) | `walk` | 447.6 | 448.2 | 402.0 | 388.4 | 0.0 | 184.4 | 0.000 | 0.995 | 0.989 |
| `walker` | primary_online | OpTI-BFM (TS) | `run` | 173.6 | 170.9 | 158.8 | 158.8 | 7.5 | 56.9 | 0.017 | 0.996 | 0.993 |
| `walker` | primary_online | OpTI-BFM (TS) | `flip` | 374.3 | 373.2 | 359.4 | 357.3 | 3.3 | 52.4 | 0.004 | 0.997 | 0.996 |
| `walker` | secondary_backbone | Soft FB (z_r) | `stand` | 623.1 | 619.4 | 546.5 | 530.4 | 20.3 | 267.6 | 0.006 | 0.997 | 0.986 |
| `walker` | secondary_backbone | Soft FB (z_r) | `walk` | 435.8 | 442.3 | 380.0 | 357.6 | 9.6 | 149.9 | 0.004 | 0.995 | 0.989 |
| `walker` | secondary_backbone | Soft FB (z_r) | `run` | 179.5 | 179.3 | 164.6 | 163.9 | 0.0 | 55.1 | 0.000 | 0.996 | 0.987 |
| `walker` | secondary_backbone | Soft FB (z_r) | `flip` | 269.5 | 279.1 | 201.1 | 189.0 | 9.9 | 172.5 | 0.003 | 0.996 | 0.988 |
| `quadruped` | primary_offline | Frozen FB (z_r) | `stand` | 764.2 | 760.0 | 700.7 | 691.5 | 0.0 | 240.5 | 0.000 | 0.997 | 0.972 |
| `quadruped` | primary_offline | Frozen FB (z_r) | `jump` | 578.8 | 576.8 | 516.5 | 493.8 | 29.4 | 177.3 | 0.027 | 0.997 | 0.972 |
| `quadruped` | primary_offline | Frozen FB (z_r) | `roll` | 747.6 | 746.9 | 689.9 | 672.4 | 0.0 | 240.1 | 0.000 | 0.997 | 0.972 |
| `quadruped` | primary_offline | Frozen FB (z_r) | `roll_fast` | 461.6 | 461.4 | 430.4 | 418.1 | 0.0 | 145.0 | 0.000 | 0.997 | 0.972 |
| `quadruped` | primary_offline | BLS | `stand` | 840.0 | 848.5 | 766.4 | 726.2 | 37.7 | 131.4 | 0.076 | 0.998 | 0.986 |
| `quadruped` | primary_offline | BLS | `jump` | 664.6 | 670.0 | 612.0 | 583.9 | 26.6 | 100.6 | 0.065 | 0.997 | 0.984 |
| `quadruped` | primary_offline | BLS | `roll` | 828.1 | 826.4 | 783.4 | 782.9 | 15.9 | 149.4 | 0.011 | 0.998 | 0.986 |
| `quadruped` | primary_offline | BLS | `roll_fast` | 504.2 | 504.1 | 491.1 | 490.1 | 0.0 | 88.2 | 0.000 | 0.997 | 0.982 |
| `quadruped` | primary_online | CMA-ES (z) | `stand` | 900.1 | 903.8 | 852.9 | 832.8 | 0.0 | 165.3 | 0.000 | 0.596 | 0.305 |
| `quadruped` | primary_online | CMA-ES (z) | `jump` | 704.1 | 706.8 | 657.6 | 655.5 | 20.6 | 96.8 | 0.043 | 0.530 | 0.249 |
| `quadruped` | primary_online | CMA-ES (z) | `roll` | 877.9 | 880.9 | 834.3 | 830.6 | 15.2 | 107.9 | 0.019 | 0.636 | 0.244 |
| `quadruped` | primary_online | CMA-ES (z) | `roll_fast` | 557.6 | 557.9 | 533.1 | 528.9 | 2.5 | 87.0 | 0.001 | 0.619 | 0.326 |
| `quadruped` | primary_online | ANFIS (sep-CMA-ES) | `stand` | 907.0 | 910.5 | 848.3 | 845.0 | 17.6 | 149.6 | 0.014 | 0.904 | 0.920 |
| `quadruped` | primary_online | ANFIS (sep-CMA-ES) | `jump` | 662.3 | 658.4 | 635.5 | 633.1 | 0.0 | 123.0 | 0.000 | 0.950 | 0.910 |
| `quadruped` | primary_online | ANFIS (sep-CMA-ES) | `roll` | 867.2 | 869.8 | 832.2 | 805.0 | 11.5 | 101.1 | 0.013 | 0.932 | 0.930 |
| `quadruped` | primary_online | ANFIS (sep-CMA-ES) | `roll_fast` | 518.7 | 521.3 | 486.3 | 478.4 | 0.0 | 98.7 | 0.000 | 0.920 | 0.906 |
| `quadruped` | primary_online | LoLA (z) | `stand` | 916.6 | 917.2 | 874.4 | 872.0 | 11.5 | 122.0 | 0.009 | 0.549 | 0.238 |
| `quadruped` | primary_online | LoLA (z) | `jump` | 708.3 | 705.2 | 676.6 | 674.0 | 20.2 | 77.8 | 0.063 | 0.509 | 0.284 |
| `quadruped` | primary_online | LoLA (z) | `roll` | 891.7 | 900.9 | 842.4 | 828.8 | 21.8 | 77.8 | 0.073 | 0.540 | 0.251 |
| `quadruped` | primary_online | LoLA (z) | `roll_fast` | 543.9 | 544.1 | 534.0 | 528.4 | 0.0 | 54.7 | 0.000 | 0.523 | 0.297 |
| `quadruped` | primary_online | ReLA (z) | `stand` | 542.9 | 554.2 | 392.7 | 320.2 | 77.9 | 287.0 | 0.069 | 0.571 | 0.596 |
| `quadruped` | primary_online | ReLA (z) | `jump` | 371.6 | 377.0 | 297.6 | 272.3 | 0.0 | 241.4 | 0.000 | 0.312 | 0.282 |
| `quadruped` | primary_online | ReLA (z) | `roll` | 436.6 | 437.2 | 340.8 | 317.3 | 36.7 | 318.8 | 0.013 | 0.421 | 0.406 |
| `quadruped` | primary_online | ReLA (z) | `roll_fast` | 301.9 | 299.0 | 265.6 | 259.1 | 0.0 | 183.4 | 0.000 | 0.560 | 0.573 |
| `quadruped` | primary_online | OpTI-BFM (UCB) | `stand` | 887.0 | 886.3 | 865.4 | 860.7 | 0.0 | 130.8 | 0.000 | 0.999 | 0.996 |
| `quadruped` | primary_online | OpTI-BFM (UCB) | `jump` | 627.0 | 636.4 | 535.3 | 524.8 | 56.7 | 100.2 | 0.242 | 0.998 | 0.983 |
| `quadruped` | primary_online | OpTI-BFM (UCB) | `roll` | 822.7 | 821.0 | 779.4 | 758.5 | 8.9 | 146.0 | 0.004 | 0.999 | 0.991 |
| `quadruped` | primary_online | OpTI-BFM (UCB) | `roll_fast` | 462.1 | 467.1 | 427.7 | 412.8 | 11.8 | 77.6 | 0.023 | 1.000 | 0.996 |
| `quadruped` | primary_online | OpTI-BFM (TS) | `stand` | 865.0 | 865.1 | 829.4 | 814.9 | 0.0 | 154.9 | 0.000 | 1.000 | 0.996 |
| `quadruped` | primary_online | OpTI-BFM (TS) | `jump` | 593.3 | 599.8 | 495.2 | 467.6 | 57.8 | 113.1 | 0.207 | 0.999 | 0.991 |
| `quadruped` | primary_online | OpTI-BFM (TS) | `roll` | 785.1 | 784.6 | 735.4 | 722.9 | 14.4 | 155.9 | 0.008 | 0.999 | 0.994 |
| `quadruped` | primary_online | OpTI-BFM (TS) | `roll_fast` | 452.3 | 449.0 | 436.8 | 435.4 | 0.0 | 82.9 | 0.000 | 1.000 | 0.997 |
| `quadruped` | secondary_backbone | Soft FB (z_r) | `stand` | 666.7 | 678.8 | 524.2 | 510.6 | 53.4 | 320.0 | 0.027 | 0.996 | 0.974 |
| `quadruped` | secondary_backbone | Soft FB (z_r) | `jump` | 476.0 | 489.6 | 347.5 | 345.1 | 68.3 | 248.8 | 0.070 | 0.996 | 0.974 |
| `quadruped` | secondary_backbone | Soft FB (z_r) | `roll` | 645.2 | 659.3 | 511.6 | 440.1 | 58.5 | 303.4 | 0.036 | 0.996 | 0.974 |
| `quadruped` | secondary_backbone | Soft FB (z_r) | `roll_fast` | 366.9 | 362.8 | 302.2 | 301.0 | 26.6 | 196.2 | 0.018 | 0.996 | 0.974 |
| `point_mass_maze` | primary_offline | Frozen FB (z_r) | `reach_top_left` | 917.6 | 919.6 | 901.2 | 892.6 | 8.9 | 24.3 | 0.117 | 0.976 | 0.960 |
| `point_mass_maze` | primary_offline | Frozen FB (z_r) | `reach_top_right` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 0.964 | 0.941 |
| `point_mass_maze` | primary_offline | Frozen FB (z_r) | `reach_bottom_left` | 1.1 | 0.7 | 0.0 | 0.0 | 1.1 | 3.8 | 0.072 | 0.970 | 0.937 |
| `point_mass_maze` | primary_offline | Frozen FB (z_r) | `reach_bottom_right` | 2.5 | 0.7 | 0.0 | 0.0 | 5.2 | 8.0 | 0.299 | 0.946 | 0.890 |
| `point_mass_maze` | primary_offline | BLS | `reach_top_left` | 21.3 | 2.6 | 0.0 | 0.0 | 53.8 | 3.2 | 0.997 | 0.944 | 0.916 |
| `point_mass_maze` | primary_offline | BLS | `reach_top_right` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 0.941 | 0.900 |
| `point_mass_maze` | primary_offline | BLS | `reach_bottom_left` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.242 | 0.932 | 0.883 |
| `point_mass_maze` | primary_offline | BLS | `reach_bottom_right` | 0.2 | 0.0 | 0.0 | 0.0 | 0.4 | 1.6 | 0.053 | 0.930 | 0.587 |
| `point_mass_maze` | primary_online | CMA-ES (z) | `reach_top_left` | 944.1 | 944.5 | 937.3 | 934.0 | 0.0 | 24.1 | 0.000 | 0.508 | -0.023 |
| `point_mass_maze` | primary_online | CMA-ES (z) | `reach_top_right` | 797.4 | 803.1 | 765.7 | 736.0 | 13.6 | 79.1 | 0.029 | 0.501 | 0.044 |
| `point_mass_maze` | primary_online | CMA-ES (z) | `reach_bottom_left` | 456.0 | 513.9 | 40.1 | 38.8 | 233.3 | 300.4 | 0.376 | 0.499 | 0.391 |
| `point_mass_maze` | primary_online | CMA-ES (z) | `reach_bottom_right` | 527.4 | 580.9 | 244.8 | 0.0 | 190.4 | 97.4 | 0.793 | 0.428 | -0.010 |
| `point_mass_maze` | primary_online | ANFIS (sep-CMA-ES) | `reach_top_left` | 906.0 | 915.1 | 845.6 | 819.9 | 32.7 | 69.6 | 0.180 | 0.825 | 0.852 |
| `point_mass_maze` | primary_online | ANFIS (sep-CMA-ES) | `reach_top_right` | 517.9 | 518.9 | 370.3 | 346.7 | 108.8 | 156.0 | 0.327 | 0.231 | 0.250 |
| `point_mass_maze` | primary_online | ANFIS (sep-CMA-ES) | `reach_bottom_left` | 41.1 | 13.6 | 9.4 | 9.1 | 86.5 | 77.9 | 0.552 | 0.863 | 0.905 |
| `point_mass_maze` | primary_online | ANFIS (sep-CMA-ES) | `reach_bottom_right` | 187.8 | 186.8 | 0.0 | 0.0 | 170.0 | 130.5 | 0.629 | 0.181 | 0.105 |
| `point_mass_maze` | primary_online | LoLA (z) | `reach_top_left` | 942.7 | 942.9 | 933.8 | 932.7 | 4.1 | 22.0 | 0.034 | 0.456 | 0.206 |
| `point_mass_maze` | primary_online | LoLA (z) | `reach_top_right` | 805.8 | 805.0 | 799.3 | 797.0 | 2.9 | 22.7 | 0.017 | 0.390 | 0.270 |
| `point_mass_maze` | primary_online | LoLA (z) | `reach_bottom_left` | 125.6 | 5.9 | 0.0 | 0.0 | 269.0 | 125.3 | 0.822 | 0.710 | 0.470 |
| `point_mass_maze` | primary_online | LoLA (z) | `reach_bottom_right` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 0.649 | 0.727 |
| `point_mass_maze` | primary_online | ReLA (z) | `reach_top_left` | 374.7 | 314.9 | 0.2 | 0.0 | 462.8 | 64.7 | 0.981 | 0.261 | 0.070 |
| `point_mass_maze` | primary_online | ReLA (z) | `reach_top_right` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 0.301 | 0.377 |
| `point_mass_maze` | primary_online | ReLA (z) | `reach_bottom_left` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 0.307 | 0.013 |
| `point_mass_maze` | primary_online | ReLA (z) | `reach_bottom_right` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.137 | 0.298 | 0.236 |
| `point_mass_maze` | primary_online | OpTI-BFM (UCB) | `reach_top_left` | 894.3 | 894.7 | 884.7 | 884.2 | 4.9 | 23.2 | 0.042 | 1.000 | 1.000 |
| `point_mass_maze` | primary_online | OpTI-BFM (UCB) | `reach_top_right` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 1.000 | 1.000 |
| `point_mass_maze` | primary_online | OpTI-BFM (UCB) | `reach_bottom_left` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 1.000 | 1.000 |
| `point_mass_maze` | primary_online | OpTI-BFM (UCB) | `reach_bottom_right` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 1.000 | 1.000 |
| `point_mass_maze` | primary_online | OpTI-BFM (TS) | `reach_top_left` | 892.2 | 891.8 | 882.6 | 877.6 | 5.1 | 25.6 | 0.039 | 0.998 | 0.967 |
| `point_mass_maze` | primary_online | OpTI-BFM (TS) | `reach_top_right` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 1.000 | 1.000 |
| `point_mass_maze` | primary_online | OpTI-BFM (TS) | `reach_bottom_left` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.028 | 0.999 | 0.981 |
| `point_mass_maze` | primary_online | OpTI-BFM (TS) | `reach_bottom_right` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 1.000 | 1.000 |
| `point_mass_maze` | secondary_backbone | Soft FB (z_r) | `reach_top_left` | 23.8 | 16.7 | 11.8 | 11.2 | 20.9 | 6.2 | 0.918 | 0.973 | 0.939 |
| `point_mass_maze` | secondary_backbone | Soft FB (z_r) | `reach_top_right` | 32.9 | 33.4 | 0.0 | 0.0 | 0.0 | 122.1 | 0.000 | 0.951 | 0.932 |
| `point_mass_maze` | secondary_backbone | Soft FB (z_r) | `reach_bottom_left` | 3.3 | 2.9 | 0.1 | 0.0 | 3.0 | 5.7 | 0.224 | 0.950 | 0.910 |
| `point_mass_maze` | secondary_backbone | Soft FB (z_r) | `reach_bottom_right` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 0.937 | 0.818 |

</details>

## Appendix C — Reproducible Commands

```bash
# Evaluate a domain or task shard on idlab1 GPU0 (strict M=1, held-out seeds 25..44).
# 118 of the 720 default-manifest *_best.pt entries hold the step-0 latent, so the CLI now refuses them;
# --allow-step0-best reproduces these legacy T6.5 arms.
MUJOCO_GL=egl uv run python -m zero_shot_rl.analysis.latent_z_stability \
    --mode eval \
    --domains walker \
    --ref-seeds 0 1 2 3 4 5 6 7 8 9 \
    --eval-seeds-start 25 --num-eval-seeds 20 \
    --device cuda:0 --allow-step0-best \
    --out-dir artifacts/latent-z-stability/stage_a \
    --resume

# ANFIS refresh: re-evaluate the constrained_t3 checkpoints, then splice them in
M=configs/latent-z-stability/manifests/constrained_anfis_t3
MUJOCO_GL=egl uv run python -m zero_shot_rl.analysis.latent_z_stability \
    --mode eval --methods "ANFIS (sep-CMA-ES)" \
    --domains walker quadruped point_mass_maze \
    --manifest-overrides walker=$M/walker_clean_fb.json \
        quadruped=$M/quadruped_clean_fb.json \
        point_mass_maze=$M/point_mass_maze_clean_fb.json \
    --eval-seeds-start 25 --num-eval-seeds 20 \
    --device cuda:0 \
    --out-dir artifacts/latent-z-stability/stage_a_constrained_anfis_t3_shard
uv run python -m zero_shot_rl.analysis.latent_z_stability \
    --mode replace \
    --base-dir artifacts/latent-z-stability/stage_a_s2_optibfm_merged \
    --override-dir artifacts/latent-z-stability/stage_a_constrained_anfis_t3_shard \
    --out-dir artifacts/latent-z-stability/stage_a_s2_optibfm_anfis_merged

# ReLA refresh: re-evaluate the 800k *_final.pt checkpoints on idlab1 GPU0, then splice them in
R=configs/latent-z-stability/manifests/rela_final
MUJOCO_GL=egl uv run python -m zero_shot_rl.analysis.latent_z_stability \
    --mode eval --device cuda:0 --methods "ReLA (z)" \
    --manifest-overrides walker=$R/walker_clean_fb.json \
        quadruped=$R/quadruped_clean_fb.json \
        point_mass_maze=$R/point_mass_maze_clean_fb.json \
    --out-dir artifacts/latent-z-stability/stage_a_rela_final_shard
uv run python -m zero_shot_rl.analysis.latent_z_stability \
    --mode replace \
    --base-dir artifacts/latent-z-stability/stage_a_s2_optibfm_anfis_merged \
    --override-dir artifacts/latent-z-stability/stage_a_rela_final_shard \
    --out-dir artifacts/latent-z-stability/stage_a_s2_optibfm_anfis_rela_merged

# Pure-CPU statistical analysis, tables, and figures (stage_a_s2_optibfm_anfis_rela_merged)
uv run python -m zero_shot_rl.analysis.latent_z_stability \
    --mode analyze \
    --in-dir artifacts/latent-z-stability/stage_a_s2_optibfm_anfis_rela_merged \
    --out-dir artifacts/latent-z-stability/stage_a_s2_optibfm_anfis_rela_merged/summary
```
