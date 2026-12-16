# Pre-Registration: Post-Hoc ANFIS Projection, Instant Switching, and Return Landscapes (Stage A)

- **Author:** Chih-Chung, Chang
- **Date:** 2026-12-16
- **Status:** Plan only (nothing launched). 2026-12-16 · `main` @ `7586ca2`.
- **Target code branch:** `feat/posthoc-anfis-projection` (docs on `main`)
- **Upstream artifacts:** `artifacts/latent-z-stability/stage_a_merged/latents.npz` (360 saved Walker latents), `artifacts/anfis-semantic-viz/v2/reference_set.npz` (10k RND reference set)

## 1. Scope and Objective

**Contribution.** Project already-computed latent vectors $z_{\text{base}}$ from existing frozen FB and Soft FB methods onto a shared, fixed-membership Takagi-Sugeno ANFIS basis with zero baseline retraining, then test whether black-box baselines inherit rule interpretability, instant mid-episode switching, and comparable 2D return-landscape visualizations.

**Concrete gap.** Two prior experiments in this repo motivate this test and expose its central risk:

1. In `anfis-semantic-viz` ([report.md](../anfis-semantic-viz/report.md), commits `a07350f` and `a0db4a6`), channel zeroing (`channel_zero`) and physical firing-region rule zeroing (`rule_zero`) switched Walker behavior mid-episode in under 0.03 ms CUDA. Those levers were tested only on policies trained directly inside ANFIS.
2. In `lola-anfis-diagnosis` ([stage-b-report.md](../lola-anfis-diagnosis/stage-b-report.md)), the linear ANFIS-to-latent map $M = \frac{1}{N} B^\top \Phi \in \mathbb{R}^{50 \times 180}$ has full $\mathbb{R}^{50}$ span but poor conditioning. Unregularized or whitened inversion drove $\|\theta\|_2$ from 74.5 to 1,781 and collapsed reward-space $R^2$ from 0.649 to 0.039 via cancelling rule weights.

Exact latent matching ($M\theta = z_{\text{base}}$) is therefore not enough. A post-hoc projection is useful only if it sits on a favorable point of the return-vs-interpretability Pareto frontier and transfers safe mid-episode switching to non-ANFIS baselines.

**Research questions (Stage A):**

- **RQ1 (Post-hoc projection fidelity and Pareto frontier):** For 8 standard FB methods (including non-OLS `BLS` and online direct-$z$ methods `LoLA (z)`, `ReLA (z)`, `CMA-ES (z)`, `OpTI-BFM (TS)`, `OpTI-BFM (UCB)`) plus `Soft FB (z_r)` via its own $B_{\text{soft}}$, can regularized post-hoc projection retain baseline return while keeping $\|\hat{\theta}\|_2$ bounded and reward-space $R^2$ high?
- **RQ2 (Transfer of instant behavior switching):** When v2 `channel_zero` and O1 `rule_zero` are applied to post-hoc projected black-box baselines, do they suppress the target sensor mid-episode ($t = 250$) and keep Walker upright at under 0.05 ms CUDA latency?
- **RQ3 (Return-surface and semantic-plane visualization):** Can we compare all 8 standard FB methods on a 2D $z$-space PCA return surface of true rollout return $J(z)$, and compare all 9 methods (including `Soft FB (z_r)`) on a shared 2D ANFIS physical sensor-weight plane?

## 2. Mathematical Formulation

### 2.1 Shared Physical ANFIS Basis

All 9 methods share one fixed-membership first-order Takagi-Sugeno ANFIS feature map $\Phi(s) \in \mathbb{R}^{180}$ built on the 4 Walker physical sensors (`torso_height`, `torso_upright`, `horizontal_velocity`, `angmomentum`) with `term_counts = (3, 2, 3, 2)` ($K = 36$ rules, 5 linear terms per rule). Gaussian membership centers and widths are quantile-initialized once on the frozen 10k RND reference set (`artifacts/anfis-semantic-viz/v2/reference_set.npz`, seed 42) and held fixed. Fixed quantile memberships avoid the collapsed and non-monotonic terms observed under unconstrained CMA-ES in O1 and define one common coordinate system across all methods and backbones.

For any consequent parameter vector $\theta \in \mathbb{R}^{180}$, the implied ANFIS reward and unnormalized FB latent are linear in $\theta$:

$$r_\theta(s) = \Phi(s)^\top \theta, \qquad u(\theta) = M \theta, \qquad M = \frac{1}{N} \sum_{n=1}^{N} B(s_n)\Phi(s_n)^\top \in \mathbb{R}^{50 \times 180}$$

The normalized latent passed to the actor is $z(\theta) = c_{\text{norm}} \, u(\theta) / \|u(\theta)\|_2$, where $c_{\text{norm}} = \sqrt{50}$ for standard FB.

### 2.2 Handling BLS and Soft FB

- **BLS:** Although BLS finds $z_{\text{BLS}}$ via a non-OLS ranking loss rather than $B^\top r$, its output still lies on the exact same frozen FB sphere $\|z\|_2 = \sqrt{50}$ and drives the same actor. It uses the exact same $M$ as every other standard FB method.
- **Soft FB:** Soft FB trains a separate backward map $B_{\text{soft}}$ and actor, so $z_{\text{soft}}$ is incompatible with standard FB $z$-space. We build Soft FB its own dictionary $M_{\text{soft}} = \frac{1}{N} \sum_{n=1}^{N} B_{\text{soft}}(s_n)\Phi(s_n)^\top$ using the same physical basis $\Phi(s)$, solve the same projection problem against $z_{\text{soft}}$, and normalize with Soft FB `eval_z_norm`. Soft FB is excluded from the standard FB $z$-space PCA surface and compared with standard FB only in the shared physical sensor-weight space $\theta$.

### 2.3 Post-Hoc Projection Solvers and Operating Point

We compare two regularized linear inverse solvers with zero baseline retraining:

1. **Ridge ($L_2$):**
   $$\hat{\theta}_{\text{L2}}(\lambda) = (M^\top M + \lambda I)^{-1} M^\top z_{\text{base}}$$
   swept over $\lambda \in \{10^{-6}, 10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}, 1, 10\}$.
2. **Elastic-Net ($L_1 + L_2$):**
   $$\hat{\theta}_{\text{EN}}(\lambda_1, \lambda_2) = \arg\min_{\theta \in \mathbb{R}^{180}} \frac{1}{2} \|M\theta - z_{\text{base}}\|_2^2 + \lambda_1 \|\theta\|_1 + \frac{\lambda_2}{2} \|\theta\|_2^2$$
   with fixed $\lambda_2 = 10^{-3}$ and $\lambda_1 \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}, 1\}$, to test whether rule sparsity improves interpretability and switching without hurting return.

For every $(\text{method}, \text{task}, \text{seed}, \lambda)$, we measure:

- Cosine fidelity $\cos(z(\hat{\theta}), z_{\text{base}})$
- Parameter norm $\|\hat{\theta}\|_2$ and active-rule sparsity (fraction of rules with $\|W_k\|_2 + |b_k| > 10^{-3}$)
- Reward-space faithfulness $R^2$ between $r_{\hat{\theta}}(s)$ and the backbone implied reward $B(s)^\top z_{\text{base}}$ on the 10k reference set
- Realized rollout return $J(z(\hat{\theta}))$ vs baseline return $J(z_{\text{base}})$

**Frozen operating point $\lambda^*$ (for RQ2 and RQ3).** For each method and task, select the largest $\lambda$ (strongest regularization) whose median cosine across the 10 seeds satisfies $\cos(z(\hat{\theta}_\lambda), z_{\text{base}}) \ge 0.98$. If no $\lambda$ reaches 0.98, select the $\lambda$ with highest median cosine and flag it in the report. This rule is fixed before running rollouts and is not tuned post-hoc.

### 2.4 Instant Behavior Switching (RQ2)

Using the projected $\hat{\theta}(\lambda^*)$, we build the exact per-channel dictionary $\mathbf{Z}_{\text{chan}} \in \mathbb{R}^{50 \times 5}$ (v2) and per-rule dictionary $\mathbf{Z}_{\text{rule}} \in \mathbb{R}^{50 \times 36}$ (O1) and verify reconstruction error $< 10^{-6}$ against $u(\hat{\theta})$. Mid-episode switching runs at step $t = 250$ of 500 with the exact frozen v2/O1 predicates:

- `stand`: `torso_height` $> 0.8\text{ m}$
- `walk`: `horizontal_velocity` $> 0.5\text{ m/s}$
- `run`: `horizontal_velocity` $> 0.5\text{ m/s}$
- `flip`: `angmomentum` $> 5.0$

Arms per projected method: `full`, `channel_zero`, and `rule_zero`. We omit `rule_neg` as a primary arm because O1 already established that sign inversion causes falls on 3 of 4 tasks.

### 2.5 Return-Surface Visualizations (RQ3)

1. **View A ($z$-space PCA return surface, standard FB only):** Per task, fit 2D PCA on the 80 saved standard FB latents (8 methods times 10 seeds). Construct a $21 \times 21$ grid spanning the bounding box plus 20 percent margin, project every grid point onto $\|z\|_2 = \sqrt{50}$, and evaluate true rollout return $J(z)$ (mean over 3 env seeds, `25..27`). Overlay all 8 methods (10-seed points and centroids), the Ridge $\lambda$-sweep path for representative seeds, and the `channel_zero`/`rule_zero` jump vectors. Every figure caption reports the 2D PCA explained variance ratio and mean off-plane distance per method. `Soft FB (z_r)` is never placed on this surface.
2. **View B (ANFIS physical semantic-weight surface, all 9 methods including Soft FB):** Per task, choose the two primary physical sensors (`stand`: `torso_height` vs `torso_upright`, `walk` and `run`: `horizontal_velocity` vs `torso_height`, `flip`: `angmomentum` vs `torso_upright`). Plot each method at its active-weighted sensor sensitivity $\bar{c}_d(\hat{\theta}) = \sum_{k=0}^{35} \bar{w}_k^{\text{ref}} \hat{W}_{k,d}$, where $\bar{w}_k^{\text{ref}}$ is the mean firing weight of rule $k$ on the 10k reference set. Render side-by-side return contours ($15 \times 15$ grid, 3 env seeds) for standard FB ($J_{\text{FB}}$) and Soft FB ($J_{\text{soft}}$) holding non-plotted weights at each backbone reference.

## 3. Primary Comparison

| Comparison | Treatment | Control / Reference | Held Fixed |
|---|---|---|---|
| RQ1 projection fidelity | Post-hoc Ridge ($L_2$) and Elastic-Net ($L_1 + L_2$) projected $\hat{\theta}$ on 7 non-ANFIS standard FB methods and `Soft FB (z_r)` | Unprojected $z_{\text{base}}$ (return ceiling) and online `ANFIS (sep-CMA-ES)` (interpretability reference) | Frozen FB and Soft FB checkpoints, 10k RND reference set, fixed quantile MFs, env seeds `25..34` |
| RQ2 switching transfer | `channel_zero` and `rule_zero` on post-hoc projected black-box baselines at $\lambda^*$ | Unswitched `full` projected baseline and v2/O1 online ANFIS switching results | Switch at $t = 250$ of 500, v2/O1 sensor predicates, env seeds `25..34`, 5 jitter draws |
| RQ3 landscape comparison | All 8 standard FB methods on $z$-space PCA surface, plus all 9 methods on shared physical sensor-weight plane | `Frozen FB (z_r)` anchor and `ANFIS (sep-CMA-ES)` reference | Same grid seeds (`25..27`), deterministic policy |

## 4. Frozen Experiment Protocol

| Factor | Value |
|---|---|
| Host and GPU | `idlab1` GPU0, inference only (no training) |
| Standard FB checkpoint | `artifacts/runs/fb/walker-T4.1.3.1-zsrl-297/checkpoints/660000.pt` |
| Soft FB checkpoint | `/home/sam/zsrl-artifacts/T6.5-more-env/softfb/walker_s4_580000.pt` |
| Reference set | 10k RND transitions, `artifacts/anfis-semantic-viz/v2/reference_set.npz` (seed 42) |
| Input latents | `artifacts/latent-z-stability/stage_a_merged/latents.npz` (Walker: 9 methods times 4 tasks times 10 seeds = 360 latents) |
| Methods (9) | Standard FB (8): `Frozen FB (z_r)`, `BLS`, `LoLA (z)`, `ReLA (z)`, `CMA-ES (z)`, `OpTI-BFM (TS)`, `OpTI-BFM (UCB)`, `ANFIS (sep-CMA-ES)`. Separate backbone (1): `Soft FB (z_r)` |
| Environment and tasks | Walker clean: `stand`, `walk`, `run`, `flip` |
| RQ1 solver sweep | Ridge: 7 $\lambda$ values. Elastic-Net: 5 $\lambda_1$ values at $\lambda_2 = 10^{-3}$. CPU/GPU linear algebra on all 360 latents, then rollout eval on env seeds `25..34` (1,000 steps) for unprojected $z_{\text{base}}$ plus 3 representative regularizer points per solver (weak, operating $\lambda^*$, strong) |
| RQ2 switching eval | All 9 methods at $\lambda^*$ (1 median-return seed per method and task for full 500-step switching curves, plus 3-seed check across the 5 primary black-box methods), 10 env seeds (`25..34`), switch at $t = 250$, 5 jitter draws (1e-6 relative, seed base 1000), arms `full`, `channel_zero`, `rule_zero` |
| RQ3 landscape grids | View A: 4 tasks times $21 \times 21$ grid times 3 env seeds (`25..27`, 1,000 steps) = 5,292 episodes. View B: 4 tasks times 2 backbones times $15 \times 15$ grid times 3 env seeds = 5,400 episodes |
| Estimated compute budget | Linear projections: under 2 minutes. RQ1 + RQ2 + RQ3 inference rollouts: roughly 15k episodes total, about 35 to 50 minutes on `idlab1` GPU0 |
| Artifacts directory | `artifacts/posthoc-anfis-projection/stage-a/` (manifest, CSV tables, NPZ grids, figures, CUDA latency CSV, git SHA) |
| Stage A to Stage B gate | Proceed to Stage B (per-iteration optimizer trajectories $z_t$ for Adam/SGD-style paths, plus Quadruped and Point Mass Maze) only if both RQ1 and RQ2 pass on at least 3 of 4 Walker tasks |

## 5. Decision Criteria

- **RQ1 confirmed** if, at the pre-registered operating point $\lambda^*$ (for either Ridge or Elastic-Net), the 7 non-ANFIS standard FB methods achieve:
  1. Median return retention $\ge 95\%$ of unprojected $J(z_{\text{base}})$ across tasks.
  2. Median reward-space faithfulness $R^2 \ge 0.50$ against $B(s)^\top z_{\text{base}}$.
  3. Median parameter norm $\|\hat{\theta}\|_2 \le 3\times$ the online `ANFIS (sep-CMA-ES)` norm (ruling out the ill-conditioned cancellation regime found in `lola-anfis-diagnosis`).
  If return retention $\ge 95\%$ is reached only when $R^2 < 0.30$ or $\|\hat{\theta}\|_2 > 5\times$ the online ANFIS norm, RQ1 is falsified and post-hoc projection is judged unfaithful.
- **RQ2 confirmed** if at least one post-hoc lever (`channel_zero` or `rule_zero`) reduces the post-switch (`[300, 500]`) target sensor by $\ge 40\%$ relative to `[200, 250]` on at least 3 of 4 tasks across the primary black-box baselines (`Frozen FB (z_r)`, `BLS`, `LoLA (z)`, `ReLA (z)`, `OpTI-BFM (UCB)`), while keeping `walk` and `run` upright (`torso_height >= 0.85 m`, `torso_upright >= 0.50`) and switching latency under 0.05 ms CUDA. `Soft FB (z_r)` is evaluated on the same criteria and reported separately.
- **RQ3 visual honesty gate:** Every $z$-space PCA contour must display its 2D explained variance ratio and mean off-plane distance. If 2D PCA explains $< 40\%$ of variance on a task, the report must explicitly label that contour as a local slice rather than a global landscape.
- **Stop / pivot rule:** If RQ1 fails on `BLS` or direct-$z$ methods (`LoLA (z)`, `ReLA (z)`) while passing on `Frozen FB (z_r)`, do not expand to Stage B with linear $z$-space projection alone. Pivot instead to testing whether adding rollout-state reward/Q alignment rescues non-OLS latents.
