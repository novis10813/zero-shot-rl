# Pre-Registration: Stability of Zero-Shot vs. Finetuned Latent $z$

Status: Plan only (nothing launched). 2026-12-08 · `main` @ `5166a7f`.

## 1. Scope & Objective

**Contribution:** Quantify and decompose the stability (return variance and latent/semantic dispersion) of zero-shot inferred $z_r$, offline BLS, and online-finetuned latents $z$ on clean DMC/ExORL environments, separating data-subsampling variance, finetuning-seed variance, and within-$z$ rollout variance.

**Gap:** Prior evaluations (T6.5, `be46979` / `5166a7f`) report per-task held-out test IQM (`seeds 25..44`) for each method on clean `walker`, `quadruped`, and `point_mass_maze` (e.g., Walker clean `Frozen FB z_r`: `592.5 / 326.6 / 148.2 / 347.6`; `CMA-ES z`: `912.6 / 811.0 / 295.3 / 568.2`; `LoLA z`: `816.8 / 805.3 / 300.6 / 514.8`; `ANFIS sep-CMA-ES`: `808.6 / 706.3 / 230.4 / 475.3`), but:

1. Aggregating to a single IQM hides **between-$z$ variance** across independently produced latents of the same method.
2. Zero-shot $z_r$ and BLS were computed using a single fixed 10k subsample (`ref_seed=42`) from the 100k dataset, yielding only one $z$ and zero observable inference variance.
3. Comparing `BLS` (test-time inference on frozen FB) directly against `Soft FB` (pretraining-time backbone change) conflates test-time latent search with backbone training; they must be separated.

## 2. Primary Comparison

All primary arms share the **same frozen FB backbone per domain** (clean environments only; no OOD dynamics) and are evaluated on the **same 20 held-out test seeds (`25..44`, 1 episode/seed)** on a single uniform device (`idlab1` GPU0) to eliminate cross-device FP32 drift noted in T6.3/T6.5.

| Group | Arm | Source of $z$ Variation ($M=10$ latents/task) | Held Fixed | What Changes |
|---|---|---|---|---|
| **Primary (Zero-shot / Offline)** | `Frozen FB (z_r)` | 10 independent 10k subsamples (`ref_seed ∈ {0..9}`) from 100k dataset | Frozen FB ckpt, clean env, eval seeds `25..44` | 10k reference subset |
| **Primary (Zero-shot / Offline)** | `BLS` | 10 independent 10k subsamples (`ref_seed ∈ {0..9}`) | Frozen FB ckpt, clean env, eval seeds `25..44` | Offline BLS inference + 10k subset |
| **Primary (Online Finetuned)** | `CMA-ES (z)`, `CEM (z)`*, `LoLA (z)`, `ReLA (z)`, `OpTI-BFM (UCB/TS)`, `ANFIS (sep-CMA-ES)` | 10 finetune seeds (`1000..1090`, fixed `ref_seed=42`) from T6.5 artifacts | Frozen FB ckpt, clean env, `ref_seed=42`, eval seeds `25..44` | Online latent adaptation algorithm & search space |
| **Secondary (Backbone Reference)** | `Soft FB (z_r)` | 10 independent 10k subsamples (`ref_seed ∈ {0..9}`) on selected T6.5 Soft FB ckpt | Clean env, OLS $z_r$ inference, eval seeds `25..44` | Pretrained backbone (not directly pooled with BLS) |

*\*`CEM (z)` is included on `quadruped` and `point_mass_maze` where T6.5 artifacts exist.*

## 3. Frozen Protocol

| Factor | Value |
|---|---|
| Host & GPU | `idlab1` GPU0 (uniform single-device re-evaluation for all arms) |
| Domains & Backbones | `walker` (FB RND `660k`), `quadruped` (T6.5 FB `s3_220k`), `point_mass_maze` (T6.5 FB `s2_840k`); Soft FB reference ckpts from T6.5 |
| Tasks (12 total) | Walker: `stand, walk, run, flip`; Quadruped: `stand, jump, roll, roll_fast`; Maze: `reach_top_left, reach_top_right, reach_bottom_left, reach_bottom_right` |
| Number of Latents per (Method, Task) | $M = 10$ (`ref_seed ∈ {0..9}` for zero-shot/BLS/Soft FB; finetune seeds `1000..1090` for online methods) |
| Evaluation Split | Held-out test env seeds `25..44` ($E = 20$ episodes per latent; 200 episodes per method/task) |
| New Compute Budget (Stage A) | Inference + eval only (0 training steps): 3 domains × 3 zero-shot/offline arms (`z_r`, `BLS`, `Soft FB z_r`) × 10 `ref_seeds` + uniform GPU0 re-eval of existing T6.5 finetuned checkpoints (minute-scale on GPU0) |
| Primary Stability Metrics | (1) **Variance decomposition** of return $R_{i,e}$ (latent $i \in \{1..10\}$, eval seed $e \in \{1..20\}$): between-$z$ std $\hat{\sigma}_z$, within-$z$ std $\hat{\sigma}_e$, and intraclass correlation $\text{ICC} = \hat{\sigma}_z^2 / (\hat{\sigma}_z^2 + \hat{\sigma}_e^2)$; (2) **Tail robustness**: per-$z$ mean return IQR, min-seed return, and CVaR-20% across the 10 latents; (3) **Latent geometry**: mean pairwise cosine similarity $\overline{\cos}(z_i, z_j)$ and angular std to Fréchet mean on the $\sqrt{d_z}$-sphere; (4) **Semantic consistency**: mean pairwise Pearson correlation of implied rewards $r_{z_i}(s) = B(s)^\top \Sigma_B^{-1} z_i$ on a fixed 10k reference set |
| Stage A → Stage B Gate | **Stage B (Paired Data-Seed Finetuning)** is triggered *only if* Stage A shows `Frozen FB z_r` has substantial data-seed std ($\hat{\sigma}_z > 30$ return points on Walker clean). If triggered, run 10 paired `ref_seed ∈ {0..9}` × 1 finetune seed on `walker / clean` for `CMA-ES (z)` and `ANFIS (sep-CMA-ES)` (20 runs, 800k steps each; requires separate user approval) to test whether finetuning shrinks or amplifies initial data-sampling variance. |

## 4. Decision Criteria

- **Confirms higher stability of finetuned $z$:** On ≥2 of 3 clean domains, top online finetuning arms (`CMA-ES z`, `LoLA z`, or `ANFIS sep-CMA-ES`) achieve strictly lower between-$z$ return std $\hat{\sigma}_z$ (or lower coefficient of variation $\hat{\sigma}_z / \mu$ alongside higher CVaR-20%) **and** higher within-$z$ rollout consistency than `Frozen FB z_r` across 10 `ref_seeds`.
- **Falsifies higher stability:** Online finetuning improves mean/IQM return but *increases* between-$z$ return variance $\hat{\sigma}_z$ and/or lowers pairwise latent cosine similarity relative to `Frozen FB z_r` (indicating multi-modal local optima across finetune seeds).
- **ANFIS vs. direct-$z$ secondary check:** Even if `ANFIS (sep-CMA-ES)` trails `CMA-ES (z)` in mean return, check whether ANFIS exhibits strictly tighter latent/implied-reward consistency (higher $\overline{\cos}(z_i, z_j)$ and lower $\hat{\sigma}_z$) than direct-$z$ search.
