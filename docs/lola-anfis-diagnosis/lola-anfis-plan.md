# Pre-Registration: Diagnosing and Fixing `LoLA + ANFIS`

Status: Plan only (nothing launched). 2026-12-08 · `main` @ `5166a7f`.

## 1. Scope & Objective

**Contribution:** Diagnose why `LoLA + ANFIS` degrades relative to `LoLA (z)` despite full-rank 4-sensor coverage of $\mathbb{R}^{50}$ and isotropic $z$-space sampling, then test targeted optimization fixes on clean environments and quantify the resulting performance-vs.-interpretability tradeoff.

**Gap:**

- T6.3 showed that 4-sensor Cartesian ANFIS (`36` rules, `180` dictionary columns) has full span over $\mathbb{R}^{50}$ (`45/50` singular values $> 10^{-3}\sigma_1$, zero least-squares residual $< 10^{-14}$ for all 4 Walker tasks), yet suffers from severe ill-conditioning ($\kappa(\mathbf{Z}_{\text{dict}}) = 1{,}982$; top 10 singular directions carry 98% of $\sigma_i^2$ variance).
- Inspecting `zero_shot_rl/finetune/anfis_updaters.py` (`LolaUpdater`) reveals a critical asymmetry with CMA-ES/CEM: **`LolaUpdater` already samples `z_samples = mu_z + sigma * eps` isotropically in $\mathbb{R}^{50}$**, then backpropagates the RLOO score-function gradient $g_z = \nabla_{\mu_z} J$ through `mu_z = weighted_z(ANFIS(Phi), B)` into **all** ANFIS parameters (`param_scope="all"`, Adam `lr=0.01`, `grad_clip=1.0`, `std_lr=0.05`).
- In T6.2, `LoLA + ANFIS (4s)` trailed `LoLA (z)` by 120–160 IQM points and degraded late in training (`select -> final` drop of 30–67 pts vs 0 pts for `LoLA z`). Three concrete failure mechanisms remain untested on clean environments:
  1. **Ill-conditioned gradient pullback:** $\nabla_\theta J = \mathbf{Z}_{\text{dict}}^\top g_z$ suppresses weak singular directions by $\sim 10^{-3}$, distorting the realized step $\Delta \mu_z$ away from $g_z$.
  2. **Membership drift instability:** Updating membership centers/widths at `lr=0.01` every 1,000 env steps mutates $\mathbf{Z}_{\text{dict}}$ nonlinearly on every noisy RLOO step.
  3. **Effective $z$-step / `std_lr` mismatch:** `lr=0.01` in $\theta$-space plus `grad_clip=1.0` produces mis-scaled $\|\Delta \mu_z\|$ relative to `log_std` updates (`std_lr=0.05`).

## 2. Primary Comparison (Two-Stage)

### Stage A — Low-Cost Diagnosis (Clean Walker)

1. **Zero-GPU SVD Projection (resolving T6.3 §6):** Project T6.5 clean `LoLA (z)` (`816.8 / 805.3 / 300.6 / 514.8`) and `CMA-ES (z)` (`912.6 / 811.0 / 295.3 / 568.2`) displacements $\Delta z = z^* - z_r$ onto the singular vectors of 4-sensor $\mathbf{Z}_{\text{dict}}$. Measure: (a) fraction of $\|\Delta z\|^2$ in top-10 vs middle-15 vs bottom-25 singular directions; (b) least-squares norm $\|\theta^*\| = \|\mathbf{Z}_{\text{dict}}^+ z^*\|$; and (c) clean-env rollout return of truncated-SVD projections $\hat{z}_r(k)$ for $k \in \{5, 10, 20, 35, 50\}$.
2. **Clean `LoLA + ANFIS` Telemetry (3 seeds `1000, 1010, 1020`, clean Walker):** Run baseline `LoLA + ANFIS (4s)` on clean Walker (800k steps) with per-step logging of $\cos(\Delta \mu_z, g_z)$, $\|\Delta \mu_z\|$, `grad_clip` trigger rate, membership drift $\|\Delta \theta_{\text{mem}}\|$, and `sigma_mean`, directly compared against `LoLA (z)` telemetry on the same 3 seeds.

### Stage B — Targeted Remedies (Clean Walker, 10 seeds)

All arms share the frozen Walker RND `660k` FB backbone, clean Walker (`stand, walk, run, flip`), 800k env steps, and identical LoLA rollout hyperparameters (`m=2, k=5, horizon=100, γ=0.98, σ_0=0.5, std_lr=0.05`).

| Arm | Parameterization / Update Rule | Hypothesis Tested |
|---|---|---|
| **Control 1 (Upper Ref)** | `LoLA (z)` (T6.5 clean reference, 10 seeds) | Free-$z$ ceiling under identical LoLA rollout budget |
| **Control 2 (Baseline)** | `LoLA + ANFIS (4s, param_scope=all, lr=0.01)` | Unmodified baseline on clean Walker |
| **Treatment 1** | `LoLA + ANFIS (consequent-only)` — freeze memberships (`param_scope=consequent`) | Isolates whether membership drift causes instability / late degradation |
| **Treatment 2** | `LoLA + ANFIS (SVD-whitened consequent)` — reparameterize $\theta = V(\Sigma^2 + \lambda I)^{-1/2}\tilde{\theta}$, sweep $\lambda \in \{10^{-4}, 10^{-2}, 10^{-1}\}$ | Eliminates Jacobian ill-conditioning ($\kappa \to 1$ as $\lambda \to 0$) and traces the **return vs. $\|\theta\|$ interpretability tradeoff** |
| **Treatment 3** | `LoLA + ANFIS (decoupled ridge projection)` — update $\mu_z'$ cleanly in $z$-space with LoLA (`lr=0.05`), then project $\theta \leftarrow \arg\min_\theta \|\mathbf{Z}_{\text{dict}}\theta - \mu_z'\|^2 + \lambda\|\theta\|^2$ | Separates $z$-space RL optimization from ANFIS projection |

## 3. Frozen Protocol

| Factor | Value |
|---|---|
| Host & GPU | `idlab1` GPU0 (Stage A); DiCOS or `idlab1` GPU0 (Stage B, pending user approval) |
| Domain & Backbone | `walker / clean`, frozen FB RND `660k`, 4-sensor Cartesian ANFIS (36 rules) |
| Tasks | `stand, walk, run, flip` |
| Budget & Eval Points | 800,000 env steps/task; eval every 40,000 steps on val seeds `5..24`; final uniform re-eval on held-out test seeds `25..44` |
| Seeds & Run Count | **Stage A:** 0 runs (SVD projection) + 3 seeds × 4 tasks × 2 arms (`LoLA+ANFIS` + telemetry `LoLA z`) = 24 runs (or 12 if `LoLA z` telemetry is run on 1 seed). **Stage B:** 10 seeds (`1000..1090`) × 4 tasks × up to 5 treatment/control arms (selected after Stage A gate). |
| Metrics | Per-task held-out test IQM (`seeds 25..44`), `select - final` stability gap, $\cos(\Delta \mu_z, g_z)$, consequent norm $\|\theta\|_2$, and ANFIS implied-reward $R^2$ (T6.3 template) |
| Stage A → Stage B Gate | Proceed to Stage B only if Stage A confirms a clean-env gap `LoLA (z) - LoLA (ANFIS) > 50` IQM points on ≥2/4 tasks **and** identifies at least one active mechanism: (i) $> 20\%$ of `LoLA (z)` gain lives in weak singular directions (rank $> 10$), (ii) mean $\cos(\Delta \mu_z, g_z) < 0.5$, or (iii) significant membership drift correlating with late-stage return drop. Only arms addressing confirmed mechanisms advance to Stage B. |

## 4. Decision Criteria

- **Confirms ill-conditioning as primary cause & fixable:** `SVD-whitened` or `decoupled projection` recovers ≥ 75% of the `LoLA (z) - LoLA (ANFIS)` gap on clean Walker while eliminating late-stage degradation (`select - final < 15` pts).
- **Reveals fundamental return-vs.-interpretability frontier:** Recovery occurs only at small $\lambda$ where $\|\theta\|_2$ explodes and the resulting ANFIS reward loses physical smoothness / `IF...THEN...` interpretability (measured via the `anfis-semantic-viz` metrics), establishing a quantified Pareto frontier rather than a free lunch.
- **Falsifies / stops direction:** Neither membership freezing, SVD whitening ($\lambda = 10^{-4}$), nor decoupled projection closes ≥ 30% of the gap on clean Walker, indicating a structural mismatch outside dictionary conditioning and membership drift.
