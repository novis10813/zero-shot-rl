# Pre-Registration: Post-Hoc ANFIS Policy-Gap Explanation and Return Landscapes (Stage A)

- **Author:** Chih-Chung, Chang
- **Date:** 2026-12-16
- **Status:** Plan only (nothing launched). 2026-12-16 · `main` @ `7586ca2`.
- **Target code branch:** `feat/posthoc-anfis-projection` (docs on `main`)
- **Upstream artifacts:** `artifacts/latent-z-stability/stage_a_merged/latents.npz` (360 saved Walker latents), `artifacts/anfis-semantic-viz/v2/reference_set.npz` (10k RND reference set)

## 1. Scope and Objective

**Contribution.** Project already-computed latent vectors $z_{\text{base}}$ from existing frozen FB and Soft FB methods onto one shared, fixed-membership Takagi-Sugeno ANFIS basis with zero baseline retraining, then use that shared rule space to explain why policies differ in return and seed stability, causally verify those explanations via top-$k$ rule transplant, and visualize all methods on 2D return landscapes.

**Concrete gap.** Three prior findings in this repo leave a direct explanatory gap:

1. In `latent-z-stability` ([stability-report.md](../latent-z-stability/stability-report.md)) and T6.5, `LoLA (z)`, `ReLA (z)`, `BLS`, `OpTI-BFM`, `ANFIS (sep-CMA-ES)`, and `Soft FB (z_r)` achieve distinct returns and cross-seed variance ($\hat{\sigma}_z$), and online `ANFIS` consistently trails direct-$z$ `LoLA` and `ReLA` by a small margin. We know those gaps exist in return and 50D cosine angle, but we do not know which physical sensors or firing regions drive them.
2. In `lola-anfis-diagnosis` ([stage-b-report.md](../lola-anfis-diagnosis/stage-b-report.md)), the linear ANFIS-to-latent map $M = \frac{1}{N} B^\top \Phi \in \mathbb{R}^{50 \times 180}$ has full $\mathbb{R}^{50}$ span but poor conditioning. Unregularized or whitened inversion drove $\|\theta\|_2$ from 74.5 to 1,781 and collapsed reward-space $R^2$ from 0.649 to 0.039 via cancelling rule weights.
3. Mid-episode suppression switching (`channel_zero` and `rule_zero`) is already established in `anfis-semantic-viz` ([report.md](../anfis-semantic-viz/report.md)) and is not repeated here. Instead, we use ANFIS editability as a causal test of policy-gap explanations.

**Research questions (Stage A):**

- **RQ1 (Faithful post-hoc projection and Pareto frontier):** Across 8 standard FB methods (`Frozen FB (z_r)`, `BLS`, `LoLA (z)`, `ReLA (z)`, `CMA-ES (z)`, `OpTI-BFM (TS)`, `OpTI-BFM (UCB)`, `ANFIS (sep-CMA-ES)`) plus `Soft FB (z_r)` via its own $B_{\text{soft}}$, can regularized post-hoc projection retain baseline return while keeping $\|\hat{\theta}\|_2$ bounded and reward-space $R^2$ high?
- **RQ2 (Explaining policy gaps and causal verification via rule transplant):**
  - **RQ2A (Physical attribution of cross-method and cross-seed gaps):** In the shared ANFIS rule space, which physical sensors and firing regions separate stronger baselines (`BLS`, `LoLA (z)`, `ReLA (z)`, `OpTI-BFM`, `Soft FB`) from `Frozen FB (z_r)`? Why does online `ANFIS (sep-CMA-ES)` trail `LoLA (z)` and `ReLA (z)` (basis residual outside regularized ANFIS vs missed rule weights inside ANFIS)? Do divergent seeds of `LoLA (z)` and `CMA-ES (z)` represent distinct physical strategies or equivalent rewards in different latent directions?
  - **RQ2B (Causal rule-transplant test):** Starting from a weaker source policy (`Frozen FB (z_r)` or projected `ANFIS (sep-CMA-ES)`), does transplanting only the top-$k$ differing rules ($k \in \{1, 3, 6\}$ out of 36) from a stronger target (`LoLA (z)`, `ReLA (z)`, or `BLS`) recover a substantially larger fraction of the return and physical-behavior gap than transplanting $k$ random rules?
- **RQ3 (Return-surface and semantic-plane visualization):** Can we visualize all 8 standard FB methods, their 10-seed dispersion, and top-$k$ rule-transplant trajectories on a 2D $z$-space PCA return surface of true rollout return $J(z)$, and compare all 9 methods (including `Soft FB (z_r)`) on a shared 2D ANFIS physical sensor-weight plane?

## 2. Mathematical Formulation

### 2.1 Shared Physical ANFIS Basis

All 9 methods share one fixed-membership first-order Takagi-Sugeno ANFIS feature map $\Phi(s) \in \mathbb{R}^{180}$ on the 4 Walker physical sensors (`torso_height`, `torso_upright`, `horizontal_velocity`, `angmomentum`) with `term_counts = (3, 2, 3, 2)` ($K = 36$ rules, 5 linear terms per rule). Gaussian membership centers and widths are quantile-initialized once on the frozen 10k RND reference set (`artifacts/anfis-semantic-viz/v2/reference_set.npz`, seed 42) and held fixed. Fixed monotonic memberships avoid the collapsed terms seen under unconstrained CMA-ES in O1 and put every method and backbone into one shared physical coordinate system.

For any consequent parameter vector $\theta \in \mathbb{R}^{180}$, the implied ANFIS reward and unnormalized FB latent are linear in $\theta$:

$$r_\theta(s) = \Phi(s)^\top \theta, \qquad u(\theta) = M \theta, \qquad M = \frac{1}{N} \sum_{n=1}^{N} B(s_n)\Phi(s_n)^\top \in \mathbb{R}^{50 \times 180}$$

The normalized latent passed to the actor is $z(\theta) = c_{\text{norm}} \, u(\theta) / \|u(\theta)\|_2$, where $c_{\text{norm}} = \sqrt{50}$ for standard FB.

### 2.2 Handling BLS and Soft FB

- **BLS:** Although BLS finds $z_{\text{BLS}}$ with a non-OLS ranking loss rather than $B^\top r$, its output lies on the same frozen FB sphere $\|z\|_2 = \sqrt{50}$ and drives the same actor. It uses the exact same $M$ as every other standard FB method.
- **Soft FB:** Soft FB trains its own backward map $B_{\text{soft}}$ and actor, so $z_{\text{soft}}$ cannot share standard FB $z$-space. We build $M_{\text{soft}} = \frac{1}{N} \sum_{n=1}^{N} B_{\text{soft}}(s_n)\Phi(s_n)^\top$ on the same physical basis $\Phi(s)$, solve the same projection against $z_{\text{soft}}$, and normalize with Soft FB `eval_z_norm`. Soft FB is excluded from the standard FB $z$-space PCA surface and compared with standard FB only in the shared physical sensor-weight space $\theta$.

### 2.3 Post-Hoc Projection Solvers and Operating Point (RQ1)

We compare two regularized linear inverse solvers with zero baseline retraining:

1. **Ridge ($L_2$):**
   $$\hat{\theta}_{\text{L2}}(\lambda) = (M^\top M + \lambda I)^{-1} M^\top z_{\text{base}}$$
   swept over $\lambda \in \{10^{-6}, 10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}, 1, 10\}$.
2. **Elastic-Net ($L_1 + L_2$):**
   $$\hat{\theta}_{\text{EN}}(\lambda_1, \lambda_2) = \arg\min_{\theta \in \mathbb{R}^{180}} \frac{1}{2} \|M\theta - z_{\text{base}}\|_2^2 + \lambda_1 \|\theta\|_1 + \frac{\lambda_2}{2} \|\theta\|_2^2$$
   with fixed $\lambda_2 = 10^{-3}$ and $\lambda_1 \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}, 1\}$.

For every $(\text{method}, \text{task}, \text{seed}, \lambda)$, we record cosine fidelity $\cos(z(\hat{\theta}), z_{\text{base}})$, parameter norm $\|\hat{\theta}\|_2$, active-rule sparsity, reward-space $R^2$ between $r_{\hat{\theta}}(s)$ and $B(s)^\top z_{\text{base}}$ on the 10k reference set, and realized rollout return $J(z(\hat{\theta}))$.

**Frozen operating point $\lambda^*$.** For each method and task, pick the largest $\lambda$ (strongest regularization) whose median cosine across the 10 seeds satisfies $\cos(z(\hat{\theta}_\lambda), z_{\text{base}}) \ge 0.98$. If no $\lambda$ reaches 0.98, pick the $\lambda$ with highest median cosine and flag it in the report.

### 2.4 Policy-Gap Attribution and Top-$k$ Rule Transplant (RQ2)

At the frozen operating point $\lambda^*$, each rule $k \in \{0, \dots, 35\}$ contributes a latent component $u^{(k)}(\hat{\theta}) = M_k \hat{\theta}_k \in \mathbb{R}^{50}$ and a physical firing center $\bar{x}_k$ on the 10k reference set.

1. **Gap decomposition (RQ2A):** For every pair $(\text{source}, \text{target})$ where source is `Frozen FB (z_r)` or `ANFIS (sep-CMA-ES)` and target is a stronger method, decompose the total return gap into two measurable pieces:
   $$\Delta J_{\text{total}} = \underbrace{\big(J(z_{\text{target}}) - J(z(\hat{\theta}_{\text{target}}))\big)}_{\text{basis / regularization residual}} + \underbrace{\big(J(z(\hat{\theta}_{\text{target}})) - J(z(\hat{\theta}_{\text{source}}))\big)}_{\text{in-basis rule-choice gap}}$$
   Rank rules by their latent-contribution difference $\delta_k = \|u^{(k)}(\hat{\theta}_{\text{target}}) - u^{(k)}(\hat{\theta}_{\text{source}})\|_2$ and report each top rule physical firing center $\bar{x}_k$ and sensor-weight shift $\Delta \hat{W}_{k,d}$. For within-method seed dispersion, compare pairwise cosine similarity in 50D $z$-space against pairwise correlation of implied ANFIS rewards $r_{\hat{\theta}}(s)$ across the 10 seeds.
2. **Causal rule transplant (RQ2B):** Let $S_k$ be the indices of the top-$k$ rules ranked by $\delta_k$ for $k \in \{1, 3, 6\}$ (out of 36). Form the transplanted parameter vector $\hat{\theta}_{\text{src} \to \text{tgt}}^{(k)}$ by copying $\hat{\theta}_{\text{target}, j}$ for $j \in S_k$ and keeping $\hat{\theta}_{\text{source}, j}$ for $j \notin S_k$. Because $u$ is linear in $\theta$, the transplanted latent is one vector update:
   $$u_{\text{trans}}^{(k)} = u(\hat{\theta}_{\text{source}}) + \sum_{j \in S_k} \big(u^{(j)}(\hat{\theta}_{\text{target}}) - u^{(j)}(\hat{\theta}_{\text{source}})\big)$$
   Compare the fractional return-gap recovery
   $$\text{Rec}(k) = \frac{J(z_{\text{trans}}^{(k)}) - J(z(\hat{\theta}_{\text{source}}))}{J(z(\hat{\theta}_{\text{target}})) - J(z(\hat{\theta}_{\text{source}}))}$$
   against 10 random-$k$ rule-transplant draws (same $k$, seeded) on pairs where the in-basis gap exceeds 20 return points.

### 2.5 Return-Surface Visualizations (RQ3)

1. **View A ($z$-space PCA return surface, standard FB only):** Per task, fit 2D PCA on the 80 saved standard FB latents (8 methods times 10 seeds). Evaluate true rollout return $J(z)$ on a $21 \times 21$ grid spanning the bounding box plus 20 percent margin, projected onto $\|z\|_2 = \sqrt{50}$ (mean over 3 env seeds, `25..27`). Overlay all 8 methods (10-seed clouds and centroids), the Ridge $\lambda$-sweep path, and the top-$k$ rule-transplant trajectory ($k = 0, 1, 3, 6, 36$) from `Frozen FB (z_r)` and `ANFIS` toward `LoLA (z)` / `ReLA (z)` / `BLS`. Every caption reports 2D PCA explained variance ratio and per-method mean off-plane distance. `Soft FB (z_r)` is never plotted on this surface.
2. **View B (ANFIS physical sensor-weight plane, all 9 methods including Soft FB):** Per task, pick the two primary physical sensors (`stand`: `torso_height` vs `torso_upright`, `walk` and `run`: `horizontal_velocity` vs `torso_height`, `flip`: `angmomentum` vs `torso_upright`). Plot all 9 methods at their active-weighted sensor sensitivity $\bar{c}_d(\hat{\theta}) = \sum_{k=0}^{35} \bar{w}_k^{\text{ref}} \hat{W}_{k,d}$, with side-by-side return contours ($15 \times 15$ grid, 3 env seeds) for standard FB ($J_{\text{FB}}$) and Soft FB ($J_{\text{soft}}$).

## 3. Primary Comparison

| Comparison | Treatment | Control / Reference | Held Fixed |
|---|---|---|---|
| RQ1 projection fidelity | Post-hoc Ridge ($L_2$) and Elastic-Net ($L_1 + L_2$) projected $\hat{\theta}$ across 8 standard FB methods and `Soft FB (z_r)` | Unprojected $z_{\text{base}}$ (return ceiling) and online `ANFIS (sep-CMA-ES)` (norm and $R^2$ reference) | Frozen FB and Soft FB checkpoints, 10k RND reference set, fixed quantile MFs, env seeds `25..34` |
| RQ2A gap attribution | $\Delta \hat{\theta}$ and basis-vs-optimization gap split for `BLS`, `LoLA (z)`, `ReLA (z)`, `CMA-ES (z)`, `OpTI-BFM`, `Soft FB` | `Frozen FB (z_r)` and `ANFIS (sep-CMA-ES)` | Shared fixed $\Phi(s)$ basis, operating point $\lambda^*$ |
| RQ2B causal rule transplant | Top-$k$ differing rules ($k \in \{1, 3, 6\}$) transplanted from target (`LoLA (z)`, `ReLA (z)`, `BLS`) into source (`Frozen FB (z_r)`, `ANFIS`) | 10 random-$k$ rule-transplant draws (same $k$) and unedited source | Frozen FB checkpoint, env seeds `25..34`, 1,000 steps |
| RQ3 landscape comparison | 8 standard FB methods on $z$-space PCA surface, plus all 9 methods on shared physical sensor-weight plane | `Frozen FB (z_r)` anchor and `ANFIS (sep-CMA-ES)` reference | Same grid seeds (`25..27`), deterministic policy |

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
| RQ1 solver sweep | Ridge: 7 $\lambda$ values. Elastic-Net: 5 $\lambda_1$ values at $\lambda_2 = 10^{-3}$. Linear projections on all 360 latents, then rollout eval on env seeds `25..34` (1,000 steps) for unprojected $z_{\text{base}}$ plus 3 representative regularizer points per solver (weak, operating $\lambda^*$, strong) |
| RQ2B rule-transplant eval | Source in {`Frozen FB (z_r)`, `ANFIS (sep-CMA-ES)`}, target in {`LoLA (z)`, `ReLA (z)`, `BLS`}, evaluated on median-return seed per task where in-basis gap $> 20$ return points, $k \in \{1, 3, 6\}$, top-$k$ vs 10 random-$k$ controls, 10 env seeds (`25..34`), 1,000 steps |
| RQ3 landscape grids | View A: 4 tasks times $21 \times 21$ grid times 3 env seeds (`25..27`, 1,000 steps) = 5,292 episodes. View B: 4 tasks times 2 backbones times $15 \times 15$ grid times 3 env seeds = 5,400 episodes |
| Estimated compute budget | Linear projections: under 2 minutes. RQ1 + RQ2B + RQ3 inference rollouts: roughly 16k episodes total, about 35 to 55 minutes on `idlab1` GPU0 |
| Artifacts directory | `artifacts/posthoc-anfis-projection/stage-a/` (manifest, CSV tables, NPZ grids, rule-diff tables, figures, git SHA) |
| Stage A to Stage B gate | Proceed to Stage B (per-iteration optimizer trajectories $z_t$ for Adam/SGD-style paths, plus Quadruped and Point Mass Maze) only if RQ1 passes and RQ2B beats random-$k$ transplant on at least 3 of 4 Walker tasks |

## 5. Decision Criteria

- **RQ1 confirmed** if, at the pre-registered operating point $\lambda^*$ (for either Ridge or Elastic-Net), the 7 non-ANFIS standard FB methods achieve:
  1. Median return retention $\ge 95\%$ of unprojected $J(z_{\text{base}})$ across tasks.
  2. Median reward-space faithfulness $R^2 \ge 0.50$ against $B(s)^\top z_{\text{base}}$.
  3. Median parameter norm $\|\hat{\theta}\|_2 \le 3\times$ the online `ANFIS (sep-CMA-ES)` norm (ruling out the ill-conditioned cancellation regime found in `lola-anfis-diagnosis`).
  If return retention $\ge 95\%$ is reached only when $R^2 < 0.30$ or $\|\hat{\theta}\|_2 > 5\times$ the online ANFIS norm, RQ1 is falsified and post-hoc projection is judged unfaithful.
- **RQ2A diagnostic verdict (why `ANFIS` trails `LoLA` and `ReLA`):** Report the exact split between basis residual and in-basis rule-choice gap on every task. If basis residual accounts for $> 50\%$ of the gap, the limitation is the 4-sensor ANFIS basis itself. If in-basis rule-choice gap accounts for $> 50\%$, online ANFIS optimization missed reachable rule weights.
- **RQ2B confirmed** if top-$k$ rule transplant at $k = 6$ (one-sixth of all 36 rules) recovers $\ge 50\%$ of the in-basis return gap on at least 3 of 4 eligible tasks and exceeds the mean of 10 random-$k$ controls by at least 20 percentage points. If top-$k$ does not beat random-$k$, the post-hoc rule-level explanation is not causally faithful.
- **RQ3 visual honesty gate:** Every $z$-space PCA contour must display its 2D explained variance ratio and mean off-plane distance. If 2D PCA explains $< 40\%$ of variance on a task, the report must explicitly label that contour as a local slice rather than a global landscape.
- **Stop / pivot rule:** If RQ1 fails on `BLS` or direct-$z$ methods (`LoLA (z)`, `ReLA (z)`) while passing on `Frozen FB (z_r)`, do not expand to Stage B with linear $z$-space projection alone. Pivot instead to testing whether rollout-state reward/Q alignment rescues non-OLS latents.
