# Pre-Registration: Post-Hoc ANFIS Policy-Gap Explanation and Return Landscapes (Stage A)

- **Author:** Chih-Chung, Chang
- **Date:** 2026-12-16
- **Status:** Plan only (nothing launched). 2026-12-16 · `main` @ 9231749 (revised after Opus review + CPU spectral probe).
- **Target code branch:** `feat/posthoc-anfis-projection` (docs on `main`)
- **Upstream artifacts:** `artifacts/latent-z-stability/stage_a_merged/latents.npz` (360 Walker latents), `artifacts/latent-z-stability/stage_a_merged/eval_episodes.csv` (baseline returns on env seeds `25..34`), `datasets/walker/rnd/dataset.npz` (10k RND subset matching `artifacts/anfis-semantic-viz/v2/reference_set.npz`, seed 42)

## 1. Scope and Objective

**Contribution.** Project already-computed latent vectors $z_{\text{base}}$ from existing frozen FB and Soft FB methods onto a shared, fixed-membership Takagi-Sugeno ANFIS basis under a common norm budget (with zero baseline retraining), test whether each method lies significantly closer to the low-norm ANFIS subspace than random directions, decompose why online `ANFIS (sep-CMA-ES)` trails direct-$z$ `LoLA (z)`, `ReLA (z)`, and `CMA-ES (z)`, causally test rule-level explanations via norm-matched top-$k$ rule transplant, and visualize all methods on 2D return landscapes.

**Concrete gap and CPU pre-probe.** Three prior results plus a CPU-only spectral probe of $M$ on Walker `walk` motivate this design:

1. In `latent-z-stability` ([stability-report.md](../latent-z-stability/stability-report.md)) and T6.5, Walker mean returns separate `CMA-ES (z)` (610), `LoLA (z)`, and `ReLA (z)` above `ANFIS (sep-CMA-ES)`, `Frozen FB (z_r)` (326.2), `OpTI-BFM` (336 to 348), and `BLS` (269.7), while direct-$z$ methods show much higher cross-seed dispersion $\hat{\sigma}_z$. We do not know which physical sensors or firing regions drive these gaps, or how much of the direct-$z$ gain lives outside a bounded-norm ANFIS subspace.
2. In `lola-anfis-diagnosis` ([stage-b-report.md](../lola-anfis-diagnosis/stage-b-report.md)) and our CPU probe of $M = \frac{1}{N} B^\top \Phi \in \mathbb{R}^{50 \times 180}$ on `walk`, $M$ has full rank 50 with condition number 2,227 ($\sigma_{\max} = 0.256$, $\sigma_{50} = 1.15 \times 10^{-4}$, $\sigma_{\max}^2 \approx 0.065$). At $\lambda = 10^{-4}$, `Frozen FB (z_r)` ($\cos = 0.997$, $\|\theta\|_2 = 55$), `ANFIS` ($0.997$, $49$), and `BLS` ($0.983$, $72$) project cleanly, whereas `LoLA (z)` reaches only $\cos = 0.817$ ($\|\theta\|_2 = 138$) and even at $\lambda = 10^{-6}$ reaches $\cos = 0.926$ ($\|\theta\|_2 = 1{,}396$), nearly indistinguishable from a random $z$ ($\cos = 0.895$, $\|\theta\|_2 = 1{,}943$).
3. Because $M$ is full rank, unconstrained projection can match any vector (even random noise) at huge $\|\theta\|_2$. Any meaningful post-hoc test must therefore compare methods at a **shared, scale-fixed norm budget** against a **random-$z$ null distribution**. Mid-episode suppression switching is already established in `anfis-semantic-viz` ([report.md](../anfis-semantic-viz/report.md)) and is not repeated here.

**Research questions (Stage A):**

- **RQ1 (Norm-constrained projection fidelity vs random-$z$ null):** Across all 9 methods (8 standard FB methods including `ANFIS (sep-CMA-ES)` self-projection, plus `Soft FB (z_r)` via its own $B_{\text{soft}}$), does each method achieve significantly higher cosine fidelity, Pearson $r^2$, and return retention than 100 random-$z$ null vectors at the same scale-fixed norm budget $\rho$?
- **RQ2 (Explaining policy gaps and causal verification via rule transplant):**
  - **RQ2A (Basis/norm reachability vs optimization limit, plus seed dispersion):** Why does online `ANFIS (sep-CMA-ES)` trail empirically stronger direct-$z$ methods (`LoLA (z)`, `ReLA (z)`, `CMA-ES (z)`)? Within the online ANFIS norm budget $\rho$, are those target latents reachable in (a) the shared fixed quantile MF basis and (b) each online ANFIS seed own learned MF basis? Separately, do divergent seeds of `LoLA (z)` and `CMA-ES (z)` exhibit distinct physical rollout sensor distributions (1D Wasserstein distance) or similar physical behavior?
  - **RQ2B (Causal rule-transplant test):** On eligible source-to-target pairs where the target outperforms the source (paired bootstrap 95 percent CI excludes 0), does transplanting the top-$k$ aligned rules ($k \in \{1, 3, 6\}$ out of 36, with both endpoints rescaled to $\|M\theta\|_2 = \sqrt{50}$) recover significantly more of the in-basis return gap than (i) uniform random-$k$, (ii) $\|\Delta u\|$-mass-matched random-$k$, and (iii) a matched-cosine non-rule SVD-subspace control?
- **RQ3 (Geometrically honest 2D return landscapes):** Can we visualize standard FB methods and rule-transplant paths on an origin-passing 2D great-circle slice of $S^{49}(\sqrt{50})$ (reporting per-point true $J$ and surface residual), and compare all 9 methods (including `Soft FB (z_r)`) on a shared 2D physical gradient plane $\mathbb{E}_{\text{ref}}[\partial r_\theta / \partial x_d]$ colored by measured return $J$?

## 2. Mathematical Formulation

### 2.1 Shared Physical ANFIS Basis and Soft FB Reference States

All 9 methods share one fixed-membership first-order Takagi-Sugeno ANFIS feature map $\Phi_{\text{quant}}(s) \in \mathbb{R}^{180}$ on the 4 Walker sensors (`torso_height`, `torso_upright`, `horizontal_velocity`, `angmomentum`) with `term_counts = (3, 2, 3, 2)` ($K = 36$ rules, 5 linear terms per rule). Gaussian membership centers and widths are quantile-initialized once on the frozen 10k RND reference subset (seed 42) and held fixed.

Because `artifacts/anfis-semantic-viz/v2/reference_set.npz` stores `sensors` and standard FB `backward` without raw observations, the script regenerates the exact 10k raw observations from `datasets/walker/rnd/dataset.npz` using the v2 manifest indices (seed 42), verifies exact agreement with `reference_set.npz` sensors and standard FB $B(s)$ (`max abs diff < 1e-6`), and computes $B_{\text{soft}}(s)$ on those identical 10k states.

For any consequent parameter vector $\theta \in \mathbb{R}^{180}$, the implied ANFIS reward and unnormalized latent are linear in $\theta$:

$$r_\theta(s) = \Phi(s)^\top \theta, \qquad u(\theta) = M \theta, \qquad M = \frac{1}{N} \sum_{n=1}^{N} B(s_n)\Phi(s_n)^\top \in \mathbb{R}^{50 \times 180}$$

The normalized latent is $z(\theta) = \sqrt{50} \, u(\theta) / \|u(\theta)\|_2$.

**Scale-fixed norm convention.** Because $z(\theta)$ is invariant to positive rescaling of $\theta$, any comparison of $\|\theta\|_2$ or rule-level transplant first rescales $\theta$ to the scale-fixed representative

$$\tilde{\theta} = \frac{\sqrt{50}}{\|M\theta\|_2}\,\theta \qquad \text{so that} \qquad \|M\tilde{\theta}\|_2 = \sqrt{50}$$

**Handling BLS and Soft FB.** `BLS` outputs a vector on the same frozen FB sphere $\|z\|_2 = \sqrt{50}$ and uses the exact same $M$. `Soft FB (z_r)` uses its own $M_{\text{soft}} = \frac{1}{N} B_{\text{soft}}^\top \Phi_{\text{quant}}$ on the identical physical basis $\Phi_{\text{quant}}$. Stored $z_{\text{soft}}$ has norm $\sqrt{50}$ and `SoftFB.act` applies `rescale_eval_z` internally, so projection matches direction on the sphere and passes normalized $z$ to `act`. Soft FB is excluded from View A ($z$-space) and compared with standard FB only in View B (shared physical gradient space).

### 2.2 Projection Solvers, Shared Norm Budget, and Null Control (RQ1)

**Primary solver (Ridge / trust-region, pre-registered).** Parameterize Ridge relative to the top squared singular value of $M$:

$$\hat{\theta}_{\text{L2}}(\alpha) = \big(M^\top M + \alpha\,\sigma_{\max}^2(M)\,I\big)^{-1} M^\top z_{\text{base}}, \qquad \alpha \in \{10^{-6}, 10^{-5}, 10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\}$$

Then rescale every solution to $\tilde{\theta}(\alpha)$ with $\|M\tilde{\theta}(\alpha)\|_2 = \sqrt{50}$.

**Shared norm-budget operating points.** Let $\rho_{\text{task}}$ be the median scale-fixed norm $\|\tilde{\theta}_{\text{online}}\|_2$ of the 10 online `ANFIS (sep-CMA-ES)` checkpoints on that task (computed in each checkpoint own learned MF basis, rescaled to $\|M_{\text{learned}}\tilde{\theta}\|_2 = \sqrt{50}$, with exact checkpoint paths logged from `configs/latent-z-stability/manifests/`). For every method and task, solve the common trust-region problem (via monotone bisection on $\lambda > 0$ along the Ridge path):

$$\tilde{\theta}(\rho) = \arg\max_{\|\tilde{\theta}\|_2 \le \rho,\; \|M\tilde{\theta}\|_2 = \sqrt{50}} \cos(M\tilde{\theta}, z_{\text{base}})$$

at two pre-registered budgets: **primary $\rho = \rho_{\text{task}}$** and **relaxed $2\rho_{\text{task}}$**, plus one weak-regularization reference ($\alpha = 10^{-5}$). There is no fallback to unregularized inversion. If a method fails the fidelity gate at $\rho_{\text{task}}$, it is recorded as not faithfully representable within the online ANFIS norm budget.

**Secondary solver (rule-level Group Lasso / Elastic-Net).** Standardize columns of $M$ to unit norm and solve coordinate-descent Elastic-Net (`fit_intercept=False`, tolerance $10^{-6}$, warm start, documenting any $1/(2N)$ factor if sklearn is called) or rule-level group lasso (grouping the 5 parameters per rule) at dimensionless $\beta = \lambda_1 / \|M^\top z_{\text{base}}\|_\infty \in \{0.01, 0.05, 0.1, 0.25\}$ with $\lambda_2 = 10^{-4} \sigma_{\max}^2(M)$. Elastic-Net is secondary and does not override Ridge in primary gates.

**Null distribution and $R^2$ definition.** Per task, draw 100 random vectors uniformly on $S^{49}(\sqrt{50})$ (seeded) and pass them through the exact same $\alpha$ grid and $\rho_{\text{task}}, 2\rho_{\text{task}}$ budgets. Measure reward-space faithfulness by **Pearson $r^2$** between $r_{\tilde{\theta}}(s)$ and $B(s)^\top z_{\text{base}}$ (using $B_{\text{soft}}^\top z_{\text{soft}}$ for Soft FB) on the 10k reference set, alongside the **oracle $r^2$ ceiling** obtained by OLS projection of $B(s)^\top z_{\text{base}}$ onto $\mathrm{span}(\Phi_{\text{quant}})$. Because $B$ is uncentered ($\|\mathbb{E}[B]\|_2 \approx 1.07$), an additive constant in $r$ shifts $z$, so both Pearson $r^2$ and mean-offset norm are logged.

### 2.3 Policy-Gap Attribution and Causal Rule Transplant (RQ2)

1. **Basis/norm reachability vs optimization limit (RQ2A):** For each empirically stronger target (`LoLA (z)`, `ReLA (z)`, `CMA-ES (z)`) vs online `ANFIS (sep-CMA-ES)`, solve the $\rho_{\text{task}}$-constrained projection of $z_{\text{target}}$ in both:
   - **(a) Shared fixed quantile MF basis** $\Phi_{\text{quant}}$
   - **(b) Each online ANFIS seed own learned MF basis** $\Phi_{\text{learned}}$ (loaded from the 10 T6.5 ANFIS checkpoints)
   Evaluate realized rollout return $J$ of both projected latents on paired env seeds `25..34`. Decompose the gap into unreached residual $J(z_{\text{target}}) - J(z_{\text{proj}}(\rho))$ and in-budget rule-choice gap $J(z_{\text{proj}}(\rho)) - J(z_{\text{source}})$, reporting percentage shares only when both terms share the same sign and the total paired gap 95 percent bootstrap CI excludes 0. `BLS` and `OpTI-BFM (TS/UCB)` are included in RQ2A descriptive sensor/rule comparisons against `Frozen FB (z_r)` without assuming positive return gain.
2. **Within-method seed dispersion (RQ2A):** To avoid circularity from ridge-filtered implied rewards, compare pairwise 50D $z$-cosine across the 10 seeds of each method against pairwise **rollout physical-sensor 1D Wasserstein distance** (averaged across the 4 Walker sensors on held-out eval rollouts), contrasted against pairs of seeds with matched return. Note explicitly that `Frozen FB (z_r)` has $\hat{\sigma}_z = 0$ (10 identical latents) on `walk` and `flip`.
3. **Causal rule transplant (RQ2B):** At the shared budget $\rho_{\text{task}}$ (both endpoints scale-fixed to $\|M\tilde{\theta}\|_2 = \sqrt{50}$), define $\Delta u = u(\tilde{\theta}_{\text{target}}) - u(\tilde{\theta}_{\text{source}})$ and per-rule difference $\Delta u^{(k)} = u^{(k)}(\tilde{\theta}_{\text{target}}) - u^{(k)}(\tilde{\theta}_{\text{source}})$. Rank rules by aligned projection score:
   $$s_k = \frac{\langle \Delta u^{(k)}, \Delta u \rangle}{\|\Delta u\|_2}$$
   For $k \in \{1, 3, 6\}$ out of 36, transplant the top-$k$ rules from target into source across **all 10 latent seeds** on eligible pairs (where the paired in-basis return gap 95 percent bootstrap CI excludes 0). Compare fractional return-gap recovery $\text{Rec}(k)$ against three controls:
   - **Uniform random-$k$:** 10 seeded draws of $k$ rules.
   - **Mass-matched random-$k$:** 5 seeded draws of rule subsets matching the top-$k$ total projected mass $\sum_{j \in S_k} s_j$ within 10 percent (or matched $|\sum s_j|$ if exact count varies).
   - **Non-rule SVD-subspace control:** Project $\Delta u$ onto the top singular-vector group of $M$ scaled to match the exact cosine progress $\cos(z_{\text{trans}}^{(k)}, z_{\text{target}})$ of top-$k$ rule transplant.
   Plot $\text{Rec}(k)$ against cosine progress to separate physical rule identity from generic proximity to the target.

### 2.4 Return-Surface Visualizations (RQ3)

1. **View A (Origin-passing 2D $z$-space great-circle slice, standard FB only):** Per task, construct an orthonormal 2D subspace passing through the origin spanned by the task centroids $\mathrm{span}\{\bar{z}_{\text{Frozen}}, \bar{z}_{\text{LoLA}}\}$ (plus a second panel $\mathrm{span}\{\bar{z}_{\text{ANFIS}}, \bar{z}_{\text{CMA-ES}}\}$ if the two planes differ by $> 20^\circ$), supplemented by a Karcher-mean tangent plane view via spherical $\log$-map. Evaluate true rollout return $J(z)$ on a $15 \times 15$ grid with **10 paired env seeds (`25..34`, 1,000 steps)** (reducing grid SE from ~60 to ~25 to 35, with an accompanying SE heatmap). Overlay all 8 standard FB methods (10-seed projections and centroids), annotate every centroid with its **true measured $J$** and interpolation residual, and plot the top-$k$ rule-transplant path ($k = 0, 1, 3, 6, 36$). `Soft FB (z_r)` is never plotted on View A.
2. **View B (Shared ANFIS physical gradient plane, all 9 methods including Soft FB):** Standardize each method's implied reward $r_{\tilde{\theta}}(s)$ to unit variance on the 10k reference set, then compute the exact expected physical gradient (including both consequent slopes and $\partial \bar{w}_k / \partial x_d \cdot f_k$):
   $$\bar{g}_d(\tilde{\theta}) = \mathbb{E}_{s \sim \text{ref}}\!\left[\frac{\partial r_{\tilde{\theta}}(s)}{\partial x_d}\right]$$
   Plot all 9 methods (including `Soft FB (z_r)`) on the task's two primary physical gradient axes (`stand`: `torso_height` vs `torso_upright`, `walk` and `run`: `horizontal_velocity` vs `torso_height`, `flip`: `angmomentum` vs `torso_upright`) as a scatter plot colored by **true measured return $J$** (avoiding undefined multi-method local contours, with an optional single-anchor slice around `Frozen FB (z_r)` clearly labeled as local if shown).

## 3. Primary Comparison

| Comparison | Treatment | Control / Reference | Held Fixed |
|---|---|---|---|
| RQ1 projection fidelity | Scale-fixed trust-region Ridge at $\rho_{\text{task}}$, $2\rho_{\text{task}}$, and $\alpha$ grid across all 9 methods (including `ANFIS` self-projection and `Soft FB`) | 100 random-$z$ null vectors per task, oracle OLS $r^2$ ceiling, unprojected $J(z_{\text{base}})$ (reused from `latent-z-stability`) | Frozen FB and Soft FB checkpoints, 10k RND reference states, fixed quantile MFs, paired CRN env seeds `25..34` |
| RQ2A reachability and dispersion | Norm-budget $\rho_{\text{task}}$ projection of `LoLA (z)`, `ReLA (z)`, `CMA-ES (z)` in fixed quantile MF vs learned ANFIS MF; rollout sensor Wasserstein distance | Online `ANFIS (sep-CMA-ES)` and `Frozen FB (z_r)` | Scale-fixed norm budget $\rho_{\text{task}}$, paired CRN env seeds `25..34` |
| RQ2B causal rule transplant | Top-$k$ aligned rules ($k \in \{1, 3, 6\}$) from empirically stronger target (`LoLA`, `ReLA`, `CMA-ES`) into source (`Frozen FB`, `ANFIS`) | Uniform random-$k$, mass-matched random-$k$, and matched-cosine non-rule SVD control | Scale-fixed $\|M\tilde{\theta}\|_2 = \sqrt{50}$, all 10 latent seeds, paired CRN env seeds `25..34` |
| RQ3 landscapes | Origin-passing great-circle $z$-slice (8 standard FB) and standardized physical gradient scatter (all 9 methods including `Soft FB`) | Per-point true measured $J$ and surface residual | Paired CRN env seeds `25..34` |

## 4. Frozen Experiment Protocol

| Factor | Value |
|---|---|
| Host and GPU | `idlab1` GPU0, inference only (no training) |
| Standard FB checkpoint | `artifacts/runs/fb/walker-T4.1.3.1-zsrl-297/checkpoints/660000.pt` |
| Soft FB checkpoint | `/home/sam/zsrl-artifacts/T6.5-more-env/softfb/walker_s4_580000.pt` |
| Reference set | 10k RND states regenerated from `datasets/walker/rnd/dataset.npz` (seed 42, verified against `artifacts/anfis-semantic-viz/v2/reference_set.npz`) |
| Input latents and baseline returns | `artifacts/latent-z-stability/stage_a_merged/latents.npz` (360 Walker latents) and `eval_episodes.csv` (reused for unprojected $J(z_{\text{base}})$ on env seeds `25..34`); online ANFIS learned-MF checkpoints loaded from `configs/latent-z-stability/manifests/` |
| Methods (9) | Standard FB (8): `Frozen FB (z_r)`, `BLS`, `LoLA (z)`, `ReLA (z)`, `CMA-ES (z)`, `OpTI-BFM (TS)`, `OpTI-BFM (UCB)`, `ANFIS (sep-CMA-ES)`. Separate backbone (1): `Soft FB (z_r)` |
| Environment and tasks | Walker clean: `stand`, `walk`, `run`, `flip`, 1,000 steps per episode, paired CRN env seeds `25..34` |
| RQ1 eval plan | Linear algebra (CPU/GPU, $< 5\text{ min}$): all 360 latents + 400 null vectors across 6 $\alpha$ values, $\rho_{\text{task}}$, $2\rho_{\text{task}}$, plus secondary EN. Rollout eval (10 env seeds `25..34`): 360 latents times 3 Ridge points ($\rho_{\text{task}}$, $2\rho_{\text{task}}$, $\alpha = 10^{-5}$) = 10,800 episodes, plus learned-MF target reachability (4 tasks times 3 targets times 10 seeds times 10 env) = 1,200 episodes |
| RQ2B eval plan | Primary source/target pairs: `Frozen FB (z_r)` and `ANFIS (sep-CMA-ES)` into `LoLA (z)`, `ReLA (z)`, `CMA-ES (z)` (only pairs where paired in-basis gap 95 percent CI excludes 0; all 10 latent seeds; $k \in \{1, 3, 6\}$ top-$k$ + 5 uniform random + 5 mass-matched random + 3 SVD controls) $\approx$ 12,000 to 15,000 episodes |
| RQ3 eval plan | View A: 4 tasks times $15 \times 15$ grid times 10 env seeds (`25..34`) = 9,000 episodes. View B: scatter uses already-evaluated $J$ (0 extra grid episodes) |
| Total compute budget | Roughly 33k to 36k inference episodes on `idlab1` GPU0 (about 65 to 85 minutes total; exact count logged after linear pre-check determines eligible RQ2B pairs) |
| Artifacts directory | `artifacts/posthoc-anfis-projection/stage-a/` (manifest, linear probe CSVs, rollout CSVs, bootstrap CIs, Wasserstein tables, NPZ grids, figures, git SHA) |
| Stage A to Stage B gate | Proceed to Stage B (per-iteration optimizer trajectories $z_t$, plus Quadruped and Point Mass Maze) only if RQ1 beats null on primary methods and RQ2B beats both random-$k$ and SVD controls on at least 3 of 4 tasks (or all eligible tasks if fewer than 4 are eligible) |

## 5. Decision Criteria

- **RQ1 (three-way verdict at shared budget $\rho_{\text{task}}$ using primary Ridge solver):**
  - **Confirmed** for a method if its median cosine and Pearson $r^2$ exceed the 95th percentile of the 100-vector random-$z$ null distribution, and paired median return retention is $\ge 90\%$ of $J(z_{\text{base}})$ (95 percent bootstrap CI lower bound $\ge 85\%$).
  - **Falsified (out-of-basis / ill-conditioned)** if median cosine falls within the random-$z$ null (below 95th percentile) or median return retention is $< 75\%$ at $\rho_{\text{task}}$ (even if $2\rho_{\text{task}}$ or $\alpha = 10^{-5}$ recovers return at high norm).
  - **Inconclusive** if cosine exceeds the null 95th percentile and return retention falls between 75 percent and 90 percent.
  All 9 methods (including `ANFIS` self-projection and `Soft FB`) are reported individually so we do not mask direct-$z$ failure behind `Frozen FB` / `BLS` success.
- **RQ2A diagnostic verdict (why `ANFIS` trails `LoLA`, `ReLA`, `CMA-ES`):**
  - If $\rho_{\text{task}}$-constrained projection in **each seed own learned MF basis** recovers $\ge 75\%$ of the return gap to the target, the gap is classified as an **optimization limit** (reachable rule weights missed by sep-CMA-ES).
  - If even learned-MF $\rho_{\text{task}}$-constrained projection recovers $< 50\%$ of the gap, the gap is classified as a **basis / norm-budget limit** (target exploits weak singular directions outside bounded-norm 4-sensor ANFIS).
  - Recovery between 50 percent and 75 percent is classified as **mixed**.
- **RQ2B causal verdict (primary pair: `Frozen FB (z_r)` $\to$ best eligible direct-$z$ target per task, plus secondary `ANFIS` $\to$ same target):**
  - **Confirmed** if top-$k$ rule transplant at $k = 6$ recovers $\ge 50\%$ of the in-basis return gap on at least 3 of 4 tasks (or all eligible tasks if $< 4$), and its paired bootstrap 95 percent CI lies strictly above both uniform random-$k$ and mass-matched random-$k$, and beats or matches the non-rule SVD control at equal cosine progress.
  - **Falsified** if top-$k$ fails to beat mass-matched random-$k$ or trails the non-rule SVD control, indicating that rule identity adds no causal value beyond moving closer in $z$-space.
- **RQ3 visual honesty gate:** Every View A contour reports its subspace definition, per-method off-plane distance, per-centroid true $J$ vs surface residual, and grid SE. View B reports exact standardized gradient definitions and never overlays undefined cross-method contours.
- **Stop / pivot rule:** If RQ1 falsifies direct-$z$ methods (`LoLA`, `ReLA`, `CMA-ES`) at $\rho_{\text{task}}$ while confirming `Frozen FB (z_r)` and `BLS`, that itself is a publishable structural finding explaining the direct-$z$ vs ANFIS return gap. Do not force Stage B linear $z$-projection on direct-$z$ methods. Instead pivot Stage B to either rollout-state reward distillation or expanding the physical sensor basis.
