# Pre-Registration: Diagnosing and Fixing `LoLA + ANFIS`

Status: Plan only (nothing launched). 2026-12-08 · `main` @ `7f1f59c`.

## 1. Scope & Objective

**Contribution:** Diagnose why `LoLA + ANFIS (4s)` underperforms `LoLA (z)` and degrades late in training despite full-rank coverage of $\mathbb{R}^{50}$ and isotropic $z$-space sampling, then test targeted fixes on clean Walker and quantify the return-vs.-interpretability tradeoff.

**Gap:**

- T6.3 showed 4-sensor Cartesian ANFIS (`36` rules, `180` columns) spans $\mathbb{R}^{50}$ (`45/50` singular values $> 10^{-3}\sigma_1$, LS residual $< 10^{-14}$), with raw $\kappa(\mathbf{Z}_{\text{dict}}) = 1{,}982$ (top 10 directions carry 98% of $\sigma_i^2$ variance).
- In T6.2 (perturbed dynamics), `LoLA + ANFIS (4s)` trailed `LoLA (z)` by 120–160 IQM points and dropped 30–67 pts late in training (`select -> final`, vs 0 pts for `LoLA z`). Clean-environment performance has not yet been measured.
- Code audit of `zero_shot_rl/finetune/anfis_updaters.py` (`LolaUpdater`) and `zero_shot_rl/latent/anfis.py` (`weighted_z`) identifies one prerequisite bug (`LolaUpdater` currently ignores `param_scope` and always updates all parameters) and three candidate mechanisms:
  1. **Residual ill-conditioning:** `weighted_z` L2-normalizes $u = \mathbf{Z}_{\text{dict}}\theta / N$ onto the $\sqrt{d}$-sphere, so the true Jacobian is $\frac{\sqrt{d}}{\|u\|}(I - \hat{z}\hat{z}^\top)\frac{\mathbf{Z}_{\text{dict}}}{N}$, while Adam diagonally preconditions columns. Only ill-conditioning surviving both tangent projection and column normalization can distort updates.
  2. **Membership drift instability:** Updating membership centers/widths at `lr=0.01` every 1,000 steps mutates $\mathbf{Z}_{\text{dict}}$ nonlinearly on noisy RLOO gradients.
  3. **Effective $z$-step / `lr` mismatch:** Baseline uses $\theta$-space `lr=0.01` vs $z$-space `lr=0.05` (with `std_lr=0.05`), and the $1/\|u\|$ factor shrinks effective $z$-steps as $\|\theta\|$ grows.

## 2. Primary Comparison (Two-Stage)

### Stage A — Low-Cost Diagnosis (Clean Walker)

*Prerequisite (0 runs):* Wire `param_scope` into `LolaUpdater` (with unit test verifying membership `grad is None` under `consequent`), verify step-0 parity (`ANFIS` = $z_r$), and compute **column-normalized tangent-space** $\kappa$.

1. **SVD Truncation Rollouts (zero training):** Project T6.5 clean `LoLA (z)` (`816.8 / 805.3 / 300.6 / 514.8`) and `CMA-ES (z)` (`912.6 / 811.0 / 295.3 / 568.2`) endpoints $z^*$ onto $\mathbf{Z}_{\text{dict}}$ singular vectors. Evaluate clean rollout returns of truncated projections $\hat{z}_r(k)$ for $k \in \{5, 10, 20, 35, 50\}$ (re-projected to the sphere) against a **$k$-dim random-subspace control**, and record scale-fixed $\|\theta^*\|_2$ (at $\|u\| = \sqrt{d}$).
2. **$\theta^*$-Init Stability Test (3 seeds `1000, 1010, 1020`, 12 runs):** Initialize ANFIS at the T6.5 `LoLA (z)` solution $\theta^*$ and run baseline `LoLA + ANFIS (all, lr=0.01)` for 800k steps. Degrading from an optimal start directly confirms optimization instability (mechanisms 2–3) independent of reachability.
3. **Clean `all` vs `consequent-only` (3 seeds `1000, 1010, 1020`, 24 runs + 4-run 1-seed `LoLA z` ref):** Directly tests membership freezing causally on clean Walker (800k steps), logging three focused metrics: effective $z$-step $\|\Delta\mu_z\|$ & $\|u\|_2$, 50-dim `sigma` (min/max/clamp rate), and tangent-projected update alignment vs `LoLA (z)`. Also project finished ANFIS endpoints onto the SVD basis.

### Stage B — Targeted Remedies (Clean Walker, 10 seeds)

All arms share the frozen Walker RND `660k` FB backbone, clean Walker (`stand, walk, run, flip`), 800k env steps, and identical LoLA rollout settings (`m=2, k=5, horizon=100, γ=0.98, σ_0=0.5, std_lr=0.05`). Hyperparameters (`lr`, $\lambda$) are selected strictly on val seeds `5..24`; held-out test seeds `25..44` are evaluated once per selected arm.

| Arm | Parameterization / Update Rule | Primary Contrast & Hypothesis |
|---|---|---|
| **Control 1 (Upper Ref)** | `LoLA (z)` (T6.5 clean 10-seed ref; verify commit/eval parity) | Free-$z$ ceiling under identical LoLA budget |
| **Control 2 (lr-tuned Baseline)** | `LoLA + ANFIS (all)` with `lr ∈ {0.003, 0.01, 0.03, 0.1}` selected on val seeds | Eliminates `lr` / step-size mismatch confound |
| **Treatment 1 (`consequent-only`, lr-tuned)** | Freeze memberships (`param_scope=consequent`), same val `lr` sweep | **vs Control 2:** isolates membership drift instability |
| **Treatment 2 (`SVD-whitened consequent`)** | Freeze memberships; $\theta = V(\Sigma^2 + \lambda\sigma_1^2 I)^{-1/2}\tilde{\theta}$, scale-relative $\lambda \in \{10^{-4}, 10^{-2}, 10^{-1}\}$ on val seeds | **vs Treatment 1:** isolates ill-conditioning and traces return vs. interpretability |
| **Treatment 3 (`decoupled ridge projection`)** | Freeze memberships; update $\mu_z'$ in $z$-space (`lr=0.05`), project $\theta \leftarrow \arg\min_\theta \|\mathbf{Z}_{\text{dict}}\theta - \mu_z'\|^2 + \lambda\sigma_1^2\|\theta\|^2$, **feed projected $\theta$ into next-step $\mu_z$**, log residual | **vs Treatment 1 & Control 1:** separates $z$-space RL from ANFIS projection |

## 3. Frozen Protocol

| Factor | Value |
|---|---|
| Host & GPU | `idlab1` GPU0 (Stage A); DiCOS or `idlab1` GPU0 (Stage B, pending approval) |
| Domain & Backbone | `walker / clean`, frozen FB RND `660k`, 4-sensor Cartesian ANFIS (36 rules) |
| Tasks | `stand, walk, run, flip` |
| Budget & Eval | 800k env steps/task; val eval every 40k steps (`seeds 5..24`); final test eval once (`seeds 25..44`) |
| Seeds & Runs | **Stage A:** 0 runs (prereq/SVD) + 12 runs ($\theta^*$-init) + 24 runs (`all` vs `consequent`) + 4 runs (1-seed `LoLA z`) = 40 runs. **Stage B:** 3-seed val `lr`/`λ` selection, then 10 seeds (`1000..1090`) × 4 tasks × selected arms (up to 4 new arms = 160 runs). |
| Metrics | Held-out test IQM (`seeds 25..44`), `select - final` stability gap (compared against `LoLA z` baseline), and interpretability metrics aligned with `anfis-semantic-viz` (implied-reward $R^2$, scale-fixed $\|\theta\|_2$ at $\|u\| = \sqrt{d}$, top-5 rule $\Delta z$-attribution concentration, sensor-space smoothness). |
| Stage A → Stage B Gate | Advance to Stage B only if Stage A confirms a clean-env gap `LoLA (z) - LoLA (ANFIS, all, lr=0.01) > 50` IQM on ≥ 2/4 tasks. Route arms by evidence: (i) `consequent-only` closes ≥ 30% of gap or removes late drop → **T1**; (ii) $\|\Delta\mu_z\|$ differs > 2× from `LoLA (z)` or $\theta^*$-init degrades → **lr sweep on Control 2 & T1**; (iii) column-normalized tangent $\kappa > 100$ and $k=10$ truncated-SVD loses > 20% of `LoLA (z)` gain (beyond random-subspace control) → **T2 & T3**. |

## 4. Decision Criteria

- **Confirms ill-conditioning as primary cause & fixable:** Relative to lr-tuned T1, T2 or T3 recovers **≥ 75%** of the clean-env gap, eliminates late degradation (`select - final` within 15 pts of `LoLA z`), and preserves interpretability metrics within 20% of T1/warm-start.
- **Confirms membership drift or `lr` mismatch as primary cause:** lr-tuned Control 2 or T1 alone recovers **≥ 75%** of the gap and removes late degradation without whitening or decoupled projection.
- **Reveals return-vs.-interpretability frontier:** ≥ 75% recovery occurs only at small $\lambda$ where scale-fixed $\|\theta\|_2$, smoothness, or rule concentration degrades severely, establishing a quantified Pareto frontier.
- **Partial recovery (30%–75%):** Mechanism is real but incomplete; inspect Stage A/B residuals before proposing follow-up remedies.
- **Falsifies / stops direction (< 30%):** None of `lr` tuning, membership freezing, SVD whitening ($\lambda = 10^{-4}$), or decoupled projection closes ≥ 30% of the clean-env gap on clean Walker.
