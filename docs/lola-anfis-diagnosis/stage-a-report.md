# Stage A Results: Diagnosing `LoLA + ANFIS` on Clean Walker

- **Date:** 2026-12-08
- **Plan:** [lola-anfis-plan.md](lola-anfis-plan.md) (`97154d9`)
- **Commits:** `5f3da44` (A0 conditioning & A1 SVD rollouts), `ed04042` (Stage A2/A3 configs & training runs)
- **Provenance:** All numbers come from saved outputs on `idlab1` under `artifacts/lola-anfis-diagnosis/{stage_a_conditioning,stage_a_rollout,stage_a2_theta_star_init,stage_a3_all,stage_a3_consequent,stage_a3_lola_z}/` (each run directory records `provenance.txt` with commit SHA and exact command).

## 0. Answer in Brief (BLUF)

**Core question:** Why does `LoLA + ANFIS (4s)` underperform `LoLA (z)` and degrade late in training on clean Walker despite full-rank coverage of $\mathbb{R}^{50}$?

**Verdict: Ill-conditioning of $\mathbf{Z}_{\text{dict}}$ is the primary bottleneck limiting peak return, while membership drift causes late-stage degradation—and Stage A cleanly passes the gate into Stage B.**

- **RQ1 — Does Adam absorb dictionary ill-conditioning? `[pre-registered]` No.** Column-normalized tangent-space $\kappa = 1{,}424\text{--}1{,}840$ (vs raw $2{,}137$), and realized tangent alignment drops **3×** from `0.403` (`LoLA z`) to `0.138` (`ANFIS all`) / `0.135` (`ANFIS consequent`).
- **RQ2 — Do weak singular directions ($k > 10$) carry the finetuning gain? `[pre-registered]` Yes, overwhelmingly.** Truncating T6.5 `LoLA (z)` endpoints to the top-10 SVD directions of $\mathbf{Z}_{\text{dict}}$ loses **81%–100%** of the finetuning gain across all 4 tasks (and 42%–62% lives in the bottom 15 directions $k=36\text{..}50$).
- **RQ3 — Does freezing memberships (`consequent-only`) fix the gap? `[pre-registered]` Stability yes, ceiling no.** `consequent-only` cuts `walk` late-stage drop from `282.6` to `57.8` pts (`Final`: `593.9` vs `383.6`), but peak `Best` scores stay identical (`651.7` vs `666.2`, still ~170 pts below `LoLA z`).
- **RQ4 — Is an optimal ANFIS solution $\theta^*$ dynamically stable under `LoLA + ANFIS`? `[pre-registered]` No.** Initializing at T6.5 `LoLA (z)`'s least-squares $\theta^*$ ($\|\theta^*\|_2 \approx 9{,}034$, `Step0 = 811/804/291/521`) collapses on all 4 tasks (`-109 / -309 / -145 / -218` pts) as broken nullspace cancellation explodes pre-normalization $\|u\|_2$ from `7.07` to `78.2`.
- **RQ5 — Is effective $z$-step / `sigma` miscalibrated? `[pre-registered]` No.** `anfis_all` (`0.086`) and `anfis_cons` (`0.077`) already match `LoLA (z)` (`0.079`) in `delta_mu_z_norm`, with `< 0.2%` `sigma` clamping.

## 1. Run Status & Provenance

| Arm | Finished | Running | Missing | Expected | Notes |
|---|---:|---:|---:|---:|---|
| A0 — Conditioning & step-0 parity (CPU) | 4 tasks | 0 | 0 | 4 tasks | `stage_a_conditioning/conditioning_summary.json` |
| A1 — SVD truncation rollouts (`LoLA z` & `CMA-ES z`, 10 seeds) | 80 seeds | 0 | 0 | 80 seeds | `stage_a_rollout/rollout_svd_summary.json` (`seeds 25..44`) |
| A2 — $\theta^*$-init stability (`all`, `lr=0.01`, 3 seeds) | 12 runs | 0 | 0 | 12 runs | `stage_a2_theta_star_init/ft{1000,1010,1020}` |
| A3 — `anfis_all` (`lr=0.01`, 3 seeds) | 12 runs | 0 | 0 | 12 runs | `stage_a3_all/ft{1000,1010,1020}` |
| A3 — `anfis_cons` (`consequent`, `lr=0.01`, 3 seeds) | 12 runs | 0 | 0 | 12 runs | `stage_a3_consequent/ft{1000,1010,1020}` |
| A3 — `lola_z` telemetry ref (`lr=0.05`, 1 seed) | 4 runs | 0 | 0 | 4 runs | `stage_a3_lola_z/ft1000` |

*Operational deviation:* Launching 4 concurrent `anfis_z.py` processes on `idlab1` GPU0 (31.3 GiB VRAM) caused pre-training CUDA OOM (~8.35 GiB peak during 100k dataset loading) on 7/10 jobs; those 7 jobs were automatically resubmitted at concurrency 2 and completed cleanly (exit 0).

## 2. Evidence

### 2.1 Conditioning & Step-0 Parity `[pre-registered]`

Raw $\kappa(\mathbf{Z}_{\text{dict}}) = 2{,}136.97$ (`50 × 180`, effective rank `14.31`); column-normalized $\kappa(\tilde{\mathbf{Z}}_{\text{dict}}) = 1{,}855.37$ (only 13% lower, confirming ill-conditioning stems from overlapping rule collinearity rather than sensor scale).

| Task | Tangent $\kappa$ | LS $\|z - z_r\|_2$ | WS $\|z - z_r\|_2$ | WS $\cos(z, z_r)$ | Scale-fixed $\|\theta_r\|_2$ | T6.5 `LoLA (z)` $\|\theta^*\|_2$ |
|---|---:|---:|---:|---:|---:|---:|
| `stand` | 1840.12 | 5.56e-6 | 1.57e-2 | 0.999998 | 115.4 | 11,610 ± 4,129 |
| `walk` | 1642.17 | 1.50e-5 | 6.09e-2 | 0.999963 | 272.9 | 12,092 ± 2,266 |
| `run` | 1822.21 | 7.75e-6 | 3.85e-2 | 0.999985 | 124.8 | 11,965 ± 3,528 |
| `flip` | 1423.96 | 8.10e-6 | 6.21e-2 | 0.999961 | 1128.5 | 12,465 ± 2,801 |

### 2.2 SVD Truncation Rollouts vs Random-Subspace Control `[pre-registered]`

Held-out clean Walker test IQM (`seeds 25..44`, 10 finetune seeds). Top-10 SVD directions capture the baseline manifold (strongly outperforming `Rand k=10`), but **81%–100%** of the finetuning gain (`k=50 - z_r`) resides in weak singular directions ($k > 10$).

| Method | Task | $z_r$ | SVD $k=10$ | SVD $k=20$ | SVD $k=35$ | Full $k=50$ | Rand $k=10$ | Gain lost at $k=10$ | Gain lost at $k=35$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lola` | `stand` | 592.5 | 636.7 | 696.1 | 719.1 | 820.0 | 332.5 | **80.6%** | 44.4% |
| `lola` | `walk` | 326.6 | 368.6 | 432.9 | 598.8 | 799.7 | 152.6 | **91.1%** | 42.5% |
| `lola` | `run` | 148.2 | 145.8 | 156.9 | 220.1 | 302.9 | 68.1 | **100.0%** | 53.5% |
| `lola` | `flip` | 347.6 | 285.1 | 375.0 | 411.1 | 515.9 | 144.6 | **100.0%** | 62.3% |
| `cmaes` | `stand` | 592.5 | 630.2 | 636.0 | 721.0 | 913.3 | 341.8 | **88.2%** | 60.0% |
| `cmaes` | `walk` | 326.6 | 407.6 | 460.1 | 578.7 | 808.9 | 147.1 | **83.2%** | 47.7% |
| `cmaes` | `run` | 148.2 | 114.6 | 142.9 | 186.6 | 298.9 | 72.2 | **100.0%** | 74.5% |
| `cmaes` | `flip` | 347.6 | 316.3 | 379.5 | 435.2 | 570.2 | 138.7 | **100.0%** | 60.7% |

### 2.3 Clean Walker Training Curves & $\theta^*$-Init Stability `[pre-registered]`

Validation IQM (`seeds 5..24`, averaged over finetune seeds; 800k steps). T6.5 10-seed clean `LoLA (z)` reference: `816.8 / 805.3 / 300.6 / 514.8`.

| Arm | Task | Step 0 | Best | Final | Drop (`Best - Final`) | Last-3 Mean |
|---|---|---:|---:|---:|---:|---:|
| `lola_z` (1s) | `stand` / `walk` / `run` / `flip` | 578.9 / 339.0 / 140.2 / 348.6 | 817.2 / 833.9 / 318.6 / 501.9 | 616.6 / 332.7 / 311.7 / 468.8 | 200.7 / 501.2 / 6.9 / 33.1 | 702.5 / 559.1 / 275.8 / 467.8 |
| `anfis_all` (3s) | `stand` / `walk` / `run` / `flip` | 570.9 / 455.7 / 155.9 / 335.0 | 776.6 / 666.2 / 223.1 / 462.0 | 768.0 / 383.6 / 172.6 / 312.2 | 8.6 / **282.6** / 50.6 / 149.8 | 757.2 / 364.6 / 195.1 / 299.0 |
| `anfis_cons` (3s) | `stand` / `walk` / `run` / `flip` | 570.9 / 455.7 / 155.9 / 335.0 | 755.8 / 651.7 / 220.9 / 476.8 | 744.0 / **593.9** / 177.5 / 349.0 | 11.8 / **57.8** / 43.3 / 127.8 | 714.9 / 560.2 / 179.4 / 360.6 |
| `theta*_init` (3s) | `stand` / `walk` / `run` / `flip` | **811.4 / 803.8 / 291.0 / 521.2** | 822.0 / 803.8 / 291.0 / 521.2 | **702.3 / 494.4 / 145.8 / 303.4** | **119.7 / 309.4 / 145.2 / 217.8** | 685.2 / 471.9 / 152.3 / 352.4 |

### 2.4 Step Telemetry `[pre-registered]`

Mean across all 4 tasks and finetune seeds (Q1 = first 25% steps, Q4 = last 25% steps).

| Arm | `delta_mu_z_norm` (Q1 → Q4) | `u_norm` (Q1 → Q4) | `theta_norm` | `sigma_mean` (Q1 → Q4) | `sigma_clamp_frac` | `tangent_align` |
|---|---:|---:|---:|---:|---:|---:|
| `lola_z` (1s) | 0.079 (0.087 → 0.076) | — | 7.07 | 0.395 (0.476 → 0.325) | 0.0004 | **0.403** |
| `anfis_all` (3s) | 0.086 (0.123 → 0.072) | 0.569 (0.418 → 0.685) | 8.24 | 0.443 (0.504 → 0.384) | 0.0015 | **0.138** |
| `anfis_cons` (3s) | 0.077 (0.114 → 0.057) | 0.553 (0.407 → 0.680) | 5.35 | 0.441 (0.509 → 0.363) | 0.0008 | **0.135** |
| `theta*_init` (3s) | 0.130 (**0.239** → 0.075) | **55.79 (32.26 → 78.20)** | **9,033.7** | 0.465 (0.520 → 0.402) | 0.0038 | **0.126** |

**Mechanism of $\theta^*$-init collapse:** Reaching $z^*$ requires $\|\theta^*\|_2 \approx 9{,}034$ cancelling down to $\|u\|_0 = \sqrt{50} = 7.07$. Any small membership or parameter perturbation breaks this near-nullspace cancellation, exploding $\|u\|_2$ by 11× (`7.07 → 78.2`) and spiking Q1 $z$-steps to `0.239` (3× `LoLA z`), throwing $\mu_z$ out of the weak directions and back toward $z_r$.

## 3. Stage A → Stage B Gate Verdict

All pre-registered gate conditions are satisfied:

1. **Clean-env gap > 50 IQM on ≥ 2/4 tasks:** `walk` (~168 pts at Best, ~422 pts at Final) and `run` (~95 pts at Best, ~128 pts at Final) clearly exceed the threshold.
2. **Routing to Stage B:**
   - **T1 (`consequent-only` + val `lr` check):** Confirmed to stabilize late-stage training (`walk` drop `282.6 → 57.8`).
   - **T2 (`SVD-whitened consequent`) & T3 (`decoupled ridge projection`):** Strongly justified by tangent $\kappa = 1{,}424\text{--}1{,}840$, 81%–100% gain loss at $k=10$, and 3× drop in `tangent_align` (`0.403 → 0.135`).
