# Pre-registration: second-domain post-hoc ANFIS projection and physical gradients (Task 2.1, Quadruped)

- **Author:** Chih-Chung, Chang
- **Date:** 2026-12-23
- **Status:** Plan only (nothing launched). 2026-12-23 on `main` @ `c9cd346`.
- **Parent work:** [stage-a-report.md](stage-a-report.md), [stage-a-plan.md](stage-a-plan.md), and [stability-report.md](../latent-z-stability/stability-report.md) (all frozen, not edited).
- **Target branches:** `feat/posthoc-anfis-projection` (domain-generalized analysis code, currently at `e764563` in `.worktrees/posthoc-anfis-projection`) and `main` (docs and plan).

## 1. Task brief and delivery map

Verbatim task brief (Cross-Domain Physical Structure and Trade-off):

> - **Task 2.1: Second-Domain Post-Hoc Projection & Physical Gradients** *(inference only)*
>   - Extend `posthoc-anfis-projection` (RQ1 bounded-norm projection, RQ2A `basis_norm_limit`, and View B physical gradient plane) to `quadruped` or `point_mass_maze` to eliminate the Walker-only gap in Direction 2.
>   - Skip RQ2B top-$k$ rule transplant (already falsified on Walker).

| Sub-task / delivery | RQ | Method | Planned output |
|---|---|---|---|
| RQ1 bounded-norm projection | RQ1 | Scale-fixed trust-region Ridge across $\alpha$ grid, $\rho_{\text{task}}$, and $2\rho_{\text{task}}$ against 100 random-$z$ null vectors across 9 methods and 4 quadruped tasks | `rq1_summary.csv`, `rq1_rollouts.csv`, `linear_probe.csv`, `null_linear.csv`, `verdicts.json`, `quadruped_rq1_pareto.png` |
| RQ2A basis-norm reachability and dispersion | RQ2A | Project `LoLA (z)`, `ReLA (z)`, and `CMA-ES (z)` at $\rho_{\text{task}}$ in fixed quantile MF and each online ANFIS seed's learned MF basis, plus rollout 4-sensor 1D Wasserstein dispersion on `LoLA (z)` and `CMA-ES (z)` | `rq2a_reach.csv`, `rq2a_learned_rollouts.csv`, `rq2a_dispersion.csv`, `rq2a_dispersion_summary.csv`, `verdicts_rq2.json` |
| View B physical gradient plane | RQ3 (View B) | Standardized expected physical gradients $\bar{g}_d(\tilde{\theta})$ of all 9 methods (including `Soft FB (z_r)`) colored by true measured return $J(z_{\text{base}})$ | `view_b_gradients.csv`, `quadruped_view_b.png` |
| Excluded items | RQ2B, View A | Skipped by design (RQ2B falsified 0/4 on Walker, View A 9,000-episode grid not requested by Task 2.1) | Documented in scope and delivery checklist |

## 2. Scope and objective

Test whether the three structural findings from Walker Stage A generalize to a second continuous-control domain (`quadruped`), using frozen FB and Soft FB S2 latents with zero retraining.

**Concrete gap.** Stage A ([stage-a-report.md](stage-a-report.md)) established on Clean Walker that offline baselines (`Frozen FB (z_r)`, `BLS`, `Soft FB (z_r)`) and `ANFIS (sep-CMA-ES)` project cleanly inside the bounded-norm 4-sensor ANFIS basis, that direct-$z$ optimizers (`LoLA (z)`, `ReLA (z)`, `CMA-ES (z)`) fail bounded-norm projection, and that 10 of 10 significant gaps between direct-$z$ methods and online ANFIS are `basis_norm_limit`. All evidence so far is Walker-only.

**Why `quadruped` over `point_mass_maze`.** Both domains have all 9 methods across 4 tasks and 10 seeds in `artifacts/latent-z-stability/stage_a_s2_merged/`, and `/home/sam/zsrl-datasets/quadruped/rnd/dataset.npz` already exists on `idlab1`. On `quadruped`, all 9 methods have non-zero baseline returns (domain means 538.7 to 765.1), so RQ1 return retention ratios remain well-conditioned across every method. By contrast, `point_mass_maze` has near-zero `BLS` (mean 5.4) and `Soft FB (z_r)` (mean 15.0) returns that distort retention ratios, and only `CMA-ES (z)` consistently outperforms `ANFIS (sep-CMA-ES)` there. On `quadruped`, `LoLA (z)` (+29.3 to +94.4) and `CMA-ES (z)` (+24.5 to +90.2) beat `ANFIS (sep-CMA-ES)` on all 4 tasks across a 70-sensor against 4-sensor contrast. `ReLA (z)` trails `ANFIS (sep-CMA-ES)` on all 4 quadruped tasks with high cross-seed cosine (0.858 to 1.000), giving a natural within-domain contrast against `LoLA (z)` and `CMA-ES (z)`.

## 3. Mathematical formulation and domain adaptation

All equations, normalization conventions, solvers, and bootstrap settings match [stage-a-plan.md](stage-a-plan.md) verbatim, adapted only in the domain-specific basis and View B sensor axes.

**Shared physical ANFIS basis.** All 9 methods share one fixed-membership first-order Takagi-Sugeno ANFIS feature map $\Phi_{\text{quant}}(s) \in \mathbb{R}^{180}$ on the 4 quadruped reward sensors defined in `configs/anfis/quadruped.yaml` (`torso_upright`, `com_height`, `torso_vel_x`, `torso_speed`) with `term_counts = (2, 3, 3, 2)`, $K = 36$ rules, 5 linear terms per rule, `t_norm = product`, `temperature = 2.0`, and `normalize_inputs = True`. All 40 T6.5 online `ANFIS (sep-CMA-ES)` checkpoints on `quadruped` share this exact structure. Gaussian membership centers and widths are quantile-initialized once on the frozen 10k RND reference subset (`seed = 42`) and held fixed.

**Reference states and mapping matrices.** Sample 10k transitions from `/home/sam/zsrl-datasets/quadruped/rnd/dataset.npz` using `collect_reference_set` (`dataset_transitions = 100000`, `z_inference_steps = 10000`, `seed = 42`, `discount = 0.98`), then compute $B(s)$ from the frozen standard FB checkpoint and $B_{\text{soft}}(s)$ from the Soft FB S2 checkpoint on those identical 10k states. Because $z \in \mathbb{R}^{50}$ with $\|z\|_2 = \sqrt{50}$ on `quadruped`, the mapping matrix $M = \frac{1}{N} B^\top \Phi \in \mathbb{R}^{50 \times 180}$ and scale-fixed representative $\tilde{\theta} = \frac{\sqrt{50}}{\|M\theta\|_2}\theta$ have the exact same dimensions as Walker.

**RQ1 solvers and null control.** Solve the primary trust-region Ridge problem across $\alpha \in \{10^{-6}, 10^{-5}, 10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\}$ and at two scale-fixed norm budgets: primary $\rho = \rho_{\text{task}}$ (median $\|\tilde{\theta}_{\text{online}}\|_2$ of the 10 online ANFIS checkpoints in their own learned MF bases) and relaxed $2\rho_{\text{task}}$, plus reference $\alpha = 10^{-5}$. Pass 100 seeded random vectors on $S^{49}(\sqrt{50})$ per task through the identical solver grid. Log Pearson $r^2$, oracle OLS $r^2$ ceiling, mean-offset norm, and secondary Elastic-Net outputs.

**RQ2A reachability and seed dispersion.** Project `LoLA (z)`, `ReLA (z)`, and `CMA-ES (z)` at budget $\rho_{\text{task}}$ in both $\Phi_{\text{quant}}$ and each online ANFIS seed's learned MF basis $\Phi_{\text{learned}}$ (loaded from the 40 T6.5 manifests), and roll out on paired env seeds 25 to 34. Classify only `(task, target)` pairs whose paired baseline gap 95% bootstrap CI (10,000 draws) lies strictly above 0 (`target > ANFIS`). Pairs without a significant positive gap (expected for `ReLA (z)` on quadruped) are still rolled out and reported descriptively without inflating the reachability denominator. Measure within-method dispersion on `LoLA (z)` and `CMA-ES (z)` by comparing pairwise 50D $z$-cosine against pairwise rollout 1D Wasserstein distance averaged across the 4 quadruped ANFIS sensors, split by matched and unmatched return pairs.

**View B physical gradient plane.** Standardize each method's implied reward $r_{\tilde{\theta}}(s)$ at $\rho_{\text{task}}$ to unit variance on the 10k reference set, then compute the exact expected physical gradient

$$\bar{g}_d(\tilde{\theta}) = \mathbb{E}_{s \sim \text{ref}}\!\left[\frac{\partial r_{\tilde{\theta}}(s)}{\partial x_d}\right]$$

including both consequent slopes and membership-weight derivatives. Plot all 9 methods (including `Soft FB (z_r)`) colored by true measured return $J(z_{\text{base}})$ on the two primary physical axes matching each task's reward in `zero_shot_rl/envs/dmc_tasks/quadruped.py`: `com_height` against `torso_upright` for `stand` and `jump`, and `torso_speed` against `torso_upright` for `roll` and `roll_fast`. Save all 4 sensor gradients to `view_b_gradients.csv`.

## 4. Primary comparison

| Comparison | Treatment | Control or reference | Held fixed |
|---|---|---|---|
| RQ1 projection fidelity | Trust-region Ridge at $\rho_{\text{task}}$, $2\rho_{\text{task}}$, and $\alpha = 10^{-5}$ across all 9 quadruped methods | 100 random-$z$ null vectors per task, oracle OLS $r^2$ ceiling, unprojected $J(z_{\text{base}})$ from `stage_a_s2_merged` | Frozen FB and Soft FB S2 checkpoints, 10k seed-42 RND reference set, fixed quantile MFs, paired CRN env seeds 25 to 34 |
| RQ2A reachability and dispersion | $\rho_{\text{task}}$ projection of `LoLA (z)`, `ReLA (z)`, and `CMA-ES (z)` in fixed quantile MF and learned ANFIS MF, plus 4-sensor Wasserstein dispersion | Online `ANFIS (sep-CMA-ES)` and `Frozen FB (z_r)` | Scale-fixed norm budget $\rho_{\text{task}}$, paired CRN env seeds 25 to 34 |
| View B physical gradients | Standardized $\bar{g}_d(\tilde{\theta})$ scatter across all 9 methods (including `Soft FB (z_r)`) | True measured $J(z_{\text{base}})$ color scale and task reward sensor definitions | 10k seed-42 RND reference set, shared $\Phi_{\text{quant}}$ |

## 5. Frozen experiment protocol

| Factor | Value |
|---|---|
| Host and GPU | `idlab1` GPU0 (RTX 5090), inference only (no training) |
| Standard FB checkpoint | `artifacts/runs/fb/quadruped-T6.5-zsrl-155/checkpoints/220000.pt` (sha256 `968d13de2c8920dd...`, identical to `/home/sam/zsrl-artifacts/T6.5-more-env/quadruped_s3_220000.pt`) |
| Soft FB S2 checkpoint | `artifacts/runs/soft_fb/quadruped-softfb-min-b512-s3/checkpoints/300000.pt` (sha256 `8afc04d8ec761ea3...`, matching `stage_a_s2_merged`) |
| RND reference dataset | `/home/sam/zsrl-datasets/quadruped/rnd/dataset.npz` (10k subset, `dataset_transitions = 100000`, `seed = 42`, `discount = 0.98`) |
| Input latents and baseline returns | `artifacts/latent-z-stability/stage_a_s2_merged/latents.npz` (`Z__quadruped`, 360 latents, $d_z = 50$) and `eval_episodes.csv` (paired env seeds 25 to 34) |
| Online ANFIS checkpoints | 40 checkpoints (4 tasks times 10 seeds `ft1000` to `ft1090`) from `configs/latent-z-stability/manifests/quadruped_clean_fb.json`, `batch2/quadruped_clean_fb.json`, and `batch4/quadruped_clean_fb.json` |
| Methods (9) | Standard FB (8): `Frozen FB (z_r)`, `BLS`, `LoLA (z)`, `ReLA (z)`, `CMA-ES (z)`, `OpTI-BFM (TS)`, `OpTI-BFM (UCB)`, `ANFIS (sep-CMA-ES)`. Separate backbone (1): `Soft FB (z_r)` |
| Environment and tasks | Clean `quadruped`: `stand`, `jump`, `roll`, `roll_fast`, 1,000 steps per episode, paired CRN env seeds 25 to 34 |
| Compute budget | Linear stage ($< 5$ min) + RQ1 rollouts (360 latents times 3 Ridge points times 10 env seeds = 10,800 episodes) + RQ2A learned-MF (4 tasks times 3 targets times 10 seeds times 10 env seeds = 1,200 episodes) + RQ2A dispersion (4 tasks times 2 methods times 10 seeds times 10 env seeds = 800 episodes) + View B (0 extra episodes) = 12,800 total inference episodes (~25 to 35 min on RTX 5090) |
| Artifacts directory | `artifacts/posthoc-anfis-projection/quadruped/` (`manifest.json`, reference cache, linear and rollout CSVs, verdict JSONs, figures, git SHA) |
| Implementation order | Stage 0: generalize `zero_shot_rl/analysis/posthoc_anfis_projection/` on `feat/posthoc-anfis-projection` to accept `--domain {walker,quadruped}` with optional `--skip-rq2b` and `--skip-view-a`, keeping Walker defaults intact and passing `./scripts/verify.sh` + independent review. Stage 1: run linear pre-check on `idlab1` GPU0 and verify spectrum of $M$ and $\rho_{\text{task}}$. Stage 2: run RQ1, RQ2A, View B, and plots on `idlab1` GPU0. |

## 6. Decision criteria

All per-method and per-pair thresholds match Stage A verbatim so Walker and Quadruped verdicts are directly comparable.

- **RQ1 (three-way verdict at $\rho_{\text{task}}$ using primary trust-region Ridge):**
  - **Confirmed** if median cosine and Pearson $r^2$ exceed the 95th percentile of the 100-vector random-$z$ null distribution, and paired median return retention is $\ge 90\%$ of $J(z_{\text{base}})$ with 95% bootstrap CI lower bound $\ge 85\%$.
  - **Falsified (out-of-basis or ill-conditioned)** if median cosine falls below the null 95th percentile or median return retention is $< 75\%$ at $\rho_{\text{task}}$.
  - **Inconclusive** if cosine exceeds the null 95th percentile and return retention falls between 75% and 90%.
- **RQ2A (why online `ANFIS (sep-CMA-ES)` trails stronger direct-$z$ targets):**
  - On every `(task, target)` pair where the target significantly beats `ANFIS` (paired 95% bootstrap CI excludes 0), evaluate $\rho_{\text{task}}$-constrained projection in each seed's own learned MF basis.
  - Classify as **`optimization_limit`** if learned-MF projection recovers $\ge 75\%$ of the return gap, **`basis_norm_limit`** if it recovers $< 50\%$, and **`mixed`** if recovery lies between 50% and 75%.
- **View B (physical gradient separation):** Report exact standardized gradients and true $J(z_{\text{base}})$ for all 9 methods without overlaying undefined multi-method contours. Confirm physical alignment descriptively if higher-return methods on `jump`, `roll`, and `roll_fast` align with positive `com_height` (`jump`), positive `torso_speed` (`roll`, `roll_fast`), and positive `torso_upright` gradients.
- **Cross-domain conclusion rule:** Direction 2's Walker structural claim generalizes to `quadruped` if (1) offline baselines (`Frozen FB (z_r)`, `BLS`, `Soft FB (z_r)`) and `ANFIS (sep-CMA-ES)` beat the random-$z$ null on at least 3 of 4 tasks while empirically stronger direct-$z$ optimizers (`LoLA (z)`, `CMA-ES (z)`) fail RQ1 at $\rho_{\text{task}}$, and (2) at least 75% of significant `(task, target)` gaps in RQ2A classify as `basis_norm_limit`. If `quadruped` shows `optimization_limit` or clean bounded-norm projection for direct-$z$ methods, report the domain divergence directly and stop extending the Walker-only claim.

## Appendix A: Quadruped baseline returns and reward-to-axis mapping

Baseline returns from `artifacts/latent-z-stability/stage_a_s2_merged/summary/stability_per_task.csv` (10 latents times 20 env seeds 25 to 44, shown for pre-registration context):

| Task | `Frozen FB` | `BLS` | `Soft FB` | `ANFIS` | `OpTI-BFM (UCB)` | `OpTI-BFM (TS)` | `ReLA (z)` | `CMA-ES (z)` | `LoLA (z)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stand` | 764.2 | 840.0 | 666.7 | 875.6 | 887.0 | 865.0 | 806.9 | 900.1 | 916.6 |
| `jump` | 578.8 | 664.6 | 476.0 | 613.9 | 627.0 | 593.3 | 610.7 | 704.1 | 708.3 |
| `roll` | 747.6 | 828.1 | 645.2 | 835.1 | 822.7 | 785.1 | 732.7 | 877.9 | 891.7 |
| `roll_fast` | 461.6 | 504.2 | 366.9 | 514.6 | 462.1 | 452.3 | 466.0 | 557.6 | 543.9 |

Reward definitions from `zero_shot_rl/envs/dmc_tasks/quadruped.py` and corresponding View B primary axes:

| Task | DMC reward formula | View B x-axis | View B y-axis |
|---|---|---|---|
| `stand` | `_upright_reward(torso_upright)` | `com_height` | `torso_upright` |
| `jump` | `_upright_reward(torso_upright) * tolerance(com_height)` | `com_height` | `torso_upright` |
| `roll` | `_upright_reward(torso_upright) * tolerance(torso_speed, walk)` | `torso_speed` | `torso_upright` |
| `roll_fast` | `_upright_reward(torso_upright) * tolerance(torso_speed, run)` | `torso_speed` | `torso_upright` |
