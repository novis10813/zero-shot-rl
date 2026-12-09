# Stage B Results: Remedies & Return-vs.-Interpretability Frontier for `LoLA + ANFIS`

- **Date:** 2026-12-09
- **Plan:** [lola-anfis-plan.md](lola-anfis-plan.md) (`97154d9`) · **Stage A:** [stage-a-report.md](stage-a-report.md) (`f0aba8e`)
- **Commits:** `7c3292a` (Stage B T2/T3 & interpretability), `18ded71` (Phase B1 configs), `5de79cb` (interpretability script fix)
- **Provenance:** All training outputs, held-out test evaluations (`seeds 25..44`), and 10-seed interpretability summaries live on `idlab1` under `artifacts/lola-anfis-diagnosis/{stage_b1,stage_a3_consequent,stage_b2_eval,stage_b2_interpretability}/` (each run records `provenance.txt` with commit SHA and exact command).

## 0. Answer in Brief (BLUF)

**Core question:** Can membership freezing (`T1`), SVD-whitened consequent reparameterization (`T2`), or decoupled ridge projection (`T3`) close the clean Walker `LoLA + ANFIS` gap—and at what cost to ANFIS interpretability?

**Verdict: SVD whitening (`T2`, $\lambda = 10^{-4}$) eliminates late-stage degradation (`Drop = 4.2` pts) and recovers 86.0% of the held-out `Final` gap (78.1% vs `T1`), but only partially closes the `Best` ceiling (39.3%)—and does so at a severe, quantified interpretability cost (implied-reward $R^2: 0.649 \to 0.039$, $\|\theta\|_{\text{fixed}}: 74.5 \to 1{,}781$), confirming a fundamental return-vs.-interpretability Pareto frontier rather than a free lunch.**

- **RQ1 — Does `lr` tuning (`Control 2`) or membership freezing (`T1`) alone close the gap? `[pre-registered]` No.** On 10-seed held-out test (`seeds 25..44`), `lr`-tuned `Control 2` (`lr=0.03`) reaches `494.1 / 393.4` (`Best / Final`, `Drop = 100.7`) and `T1` (`lr=0.01`) reaches `513.4 / 450.0` (`Drop = 63.4`) vs `LoLA (z)` `594.4 / 551.6` (`Drop = 42.9`). Both stay stuck at `tangent_align ≈ 0.135`.
- **RQ2 — Does SVD whitening (`T2`) fix ill-conditioning and late-stage instability? `[pre-registered]` Stability & `Final`: yes (≥ 75% recovery); `Best` peak: partial (39.3%).** `T2 (λ=1e-4)` restores `tangent_align` to `0.368`, cuts held-out `Best - Final` drop to **`4.2` pts** (10× more stable than `LoLA z`), and recovers **86.0%** of the `Final` gap vs `Control 2` (**78.1%** vs `T1`), reaching `533.5 / 529.3` (`stand` `777.8` and `flip` `480.7` nearly match `LoLA z`, while `walk` `643.5` and `run` `232.0` still trail).
- **RQ3 — Does decoupled ridge projection (`T3`) work? `[pre-registered]` No (eliminated in Phase B1).** Feeding the ridge-projected $\mu_z(\theta)$ back into each step compounds shrinkage exponentially over 800 steps, causing `T3` to underperform `T2` at every $\lambda$ (`523.6 / 492.9` at $\lambda=10^{-4}$; collapsing to `401.3 / 254.6` at $\lambda=10^{-2}$).
- **RQ4 — Is there a free lunch for interpretability? `[pre-registered]` No — sharp Pareto frontier.** Moving from `T1` → `T2 (λ=1e-2)` → `T2 (λ=1e-4)` lifts held-out `Final` IQM monotonically (`450.0 → 512.7 → 529.3`), while implied-reward $R^2$ collapses (`0.649 → 0.221 → 0.039`), scale-fixed $\|\theta\|_2$ explodes 24× (`74.5 → 355.8 → 1,780.6`), and sensor roughness rises 63% (`2.14 → 2.91 → 3.49`).

## 1. Run Status & Provenance

| Phase / Arm | Finished | Running | Missing | Expected | Provenance |
|---|---:|---:|---:|---:|---|
| Phase B1 — Val `lr`/`λ` sweep (12 new configs × 3 seeds `1000..1020`) | 144 runs | 0 | 0 | 144 runs | `stage_b1/<arm>/ft{1000..1020}` (`seeds 5..24`) |
| Phase B2 — 10-seed completion (`ctrl2_lr0.03`, `t1_lr0.01`, `t2_1e-2`, `t2_1e-4`, `1030..1090`) | 112 runs | 0 | 0 | 112 runs | `stage_b1/` & `stage_a3_consequent/` (`1000..1090`) |
| Held-out test eval (`seeds 25..44`, 5 arms incl. T6.5 `LoLA z` × 10 seeds × `best`/`final`) | 400 evals | 0 | 0 | 400 evals | `stage_b2_eval/heldout_test_results.json` |
| 10-seed interpretability eval (4 ANFIS arms × 10 seeds × 4 tasks, `best` ckpt) | 160 ckpts | 0 | 0 | 160 ckpts | `stage_b2_interpretability/interpretability_summary.json` |

*Selection hygiene:* All `lr` and $\lambda$ choices were made strictly on 3-seed validation (`seeds 5..24`) in Phase B1; held-out test (`seeds 25..44`) was evaluated once per selected 10-seed arm. `Control 1 (LoLA z)` checkpoints come directly from T6.5 (`artifacts/T6.5-more-env/dicos-zsrl-t65/runs/lola_z_walker_clean_ft{1000..1090}`) and were re-evaluated in the same batched test script for exact parity.

## 2. Evidence

### 2.1 Phase B1: Validation Hyperparameter Selection `[pre-registered]`

3-seed (`1000, 1010, 1020`) clean Walker validation IQM (`seeds 5..24`, 800k steps). `lr=0.01` rows reuse Stage A3 runs.

| Arm | Mean Best | Mean Final | Drop (`B - F`) | `tangent_align` | `delta_mu_z_norm` | `\|\|θ\|\|` | Selected for B2? |
|---|---:|---:|---:|---:|---:|---:|---|
| `ctrl2_all (lr=0.003)` | 500.3 | 462.6 | 37.6 | 0.135 | 0.042 | 7.6 | No |
| `ctrl2_all (lr=0.01)` | 532.0 | 409.1 | 122.9 | 0.138 | 0.086 | 8.2 | No |
| **`ctrl2_all (lr=0.03)`** | **545.2** | **477.6** | 67.7 | 0.135 | 0.125 | 11.5 | **Yes (Control 2)** |
| `ctrl2_all (lr=0.1)` | 483.6 | 410.2 | 73.4 | 0.117 | 0.160 | 22.6 | No |
| `t1_cons (lr=0.003)` | 493.8 | 459.4 | 34.4 | 0.137 | 0.040 | 4.3 | No |
| **`t1_cons (lr=0.01)`** | **526.3** | **466.1** | 60.2 | 0.135 | 0.077 | 5.3 | **Yes (T1)** |
| `t1_cons (lr=0.03)` | 521.9 | 435.2 | 86.7 | 0.139 | 0.107 | 10.1 | No |
| `t1_cons (lr=0.1)` | 500.4 | 416.8 | 83.6 | 0.134 | 0.120 | 27.9 | No |
| **`t2_whiten (λ=1e-4)`** | **580.4** | **570.7** | **9.7** | **0.368** | 0.051 | 1,977.7 | **Yes (T2 peak)** |
| **`t2_whiten (λ=1e-2)`** | **567.9** | **536.5** | 31.5 | 0.280 | 0.039 | 310.8 | **Yes (T2 mid)** |
| `t2_whiten (λ=1e-1)` | 526.7 | 495.6 | 31.1 | 0.226 | 0.031 | 129.9 | No |
| `t3_ridge (λ=1e-4)` | 523.6 | 492.9 | 30.6 | 0.396 | 0.046 | 58.5 | No (`proj_res=0.06`) |
| `t3_ridge (λ=1e-2)` | 401.3 | 254.6 | 146.6 | 0.383 | 0.027 | 25.5 | No (`proj_res=0.08`) |
| `t3_ridge (λ=1e-1)` | 380.3 | 165.0 | 215.3 | 0.382 | 0.024 | 21.7 | No (`proj_res=0.09`) |

### 2.2 Phase B2: 10-Seed Held-Out Test Performance (`seeds 25..44`) `[pre-registered]`

Per-task held-out test IQM over 10 finetune seeds (`1000..1090`), 20 test episodes per seed (`seeds 25..44`).

| Arm | `stand` (B / F) | `walk` (B / F) | `run` (B / F) | `flip` (B / F) | Mean Best | Mean Final | Drop (`B - F`) | Final Gap Recovery vs Ctrl2 / T1 | Best Gap Recovery vs Ctrl2 / T1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`lola_z` (Control 1, T6.5)** | 794.8 / 751.6 | 793.3 / 721.4 | 284.3 / 252.1 | 505.3 / 481.1 | **594.4** | **551.6** | 42.9 | — | — |
| `ctrl2_all (lr=0.03)` | 722.5 / 634.2 | 596.9 / 433.6 | 216.9 / 166.8 | 440.0 / 338.9 | 494.1 | 393.4 | 100.7 | 0% / — | 0% / — |
| `t1_cons (lr=0.01)` | 754.0 / 680.9 | 630.5 / 505.3 | 221.7 / 202.2 | 447.2 / 411.5 | 513.4 | 450.0 | 63.4 | 35.8% / 0% | 19.2% / 0% |
| `t2_whiten (λ=1e-2)` | 771.8 / 753.3 | 659.1 / 624.3 | 218.8 / 218.6 | 462.6 / 454.4 | 528.1 | 512.7 | 15.4 | 75.4% / 61.7% | 33.9% / 18.2% |
| **`t2_whiten (λ=1e-4)`** | **777.8 / 764.5** | **643.5 / 654.6** | **232.0 / 232.5** | **480.7 / 465.8** | **533.5** | **529.3** | **4.2** | **86.0% / 78.1%** | **39.3% / 24.9%** |

### 2.3 Phase B2: 10-Seed Interpretability Frontier (`best` ckpt) `[pre-registered]`

Mean ± std across 10 seeds × 4 tasks (`160` checkpoints) on the 100k Walker RND reference set.

| Arm | Held-Out `Final` IQM | Implied-Reward $R^2$ | Scale-Fixed $\|\theta\|_2$ | Sensor Roughness ($\mathbb{E}[\|\nabla_s \hat{r}\|_2]$) | Top-5 Rule Conc. | $\cos(z, z_r)$ |
|---|---:|---:|---:|---:|---:|---:|
| `ctrl2_all (lr=0.03)` | 393.4 | **0.625 ± 0.134** | **47.8 ± 8.8** | 2.27 ± 0.31 | 0.435 ± 0.105 | 0.545 ± 0.188 |
| `t1_cons (lr=0.01)` | 450.0 | **0.649 ± 0.143** | **74.5 ± 15.7** | **2.14 ± 0.33** | 0.308 ± 0.046 | 0.493 ± 0.164 |
| `t2_whiten (λ=1e-2)` | 512.7 | 0.221 ± 0.132 | 355.8 ± 95.2 | 2.91 ± 0.37 | 0.334 ± 0.066 | 0.760 ± 0.076 |
| **`t2_whiten (λ=1e-4)`** | **529.3** | **0.039 ± 0.037** | **1,780.6 ± 624.0** | **3.49 ± 0.38** | 0.328 ± 0.058 | 0.695 ± 0.108 |

## 3. Decision & Takeaway

- **Primary pre-registered verdict:** **Reveals a fundamental return-vs.-interpretability Pareto frontier** (combined with **partial recovery on `Best` ceiling** and **full recovery on `Final` return & stability**).
- **Why this happens:** Stage A1 proved that 81%–100% of `LoLA (z)`'s finetuning gain lives in the weak singular tail ($k > 10$) of the 4-sensor dictionary $\mathbf{Z}_{\text{dict}}$. SVD whitening (`T2`, $\lambda = 10^{-4}$) successfully unlocks those directions and makes `LoLA + ANFIS` rock-solid (`Drop = 4.2` pts, `Final = 529.3`), but reaching those weak singular directions mathematically requires large, cancelling consequent weights ($\|\theta\|_{\text{fixed}} \approx 1{,}781$), turning $r_\phi(s)$ into a high-frequency numerical weighting over $B(s)$ with near-zero correlation to the true reward ($R^2 = 0.039$).
- **Practical takeaway:** If the goal is **interpretable fuzzy reward shaping**, stay in the regularized regime (`T1` or `T2` with $\lambda \in [10^{-2}, 10^{-1}]$), accepting a ~60–80 pt clean-env return gap vs free-$z$ `LoLA (z)`; if the goal is **maximum return under `LoLA`**, free-$z$ `LoLA (z)` remains simpler and stronger (`Best = 594.4`, `Final = 551.6`) without sacrificing interpretability illusions.
