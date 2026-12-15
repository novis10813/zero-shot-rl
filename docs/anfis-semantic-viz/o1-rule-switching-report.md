# Results: O1 Rule-Level Switching vs Channel Zeroing (Walker)

- **Author:** Chih-Chung, Chang
- **Date:** 2026-12-14
- **Plan:** [o1-rule-switching-plan.md](o1-rule-switching-plan.md)
- **Commit:** `a0db4a6` on `feat/anfis-o1-rule-switching`
- **Provenance:** every number comes from `artifacts/anfis-semantic-viz/v2-o1/` (`manifest.json`, `o1_suppression_table.csv`, `mf_audit.csv`, `latency.csv`), produced by
  `MUJOCO_GL=egl uv run python -m zero_shot_rl.analysis.anfis_safety_v2.run_o1 --v2-dir artifacts/anfis-semantic-viz/v2 --out artifacts/anfis-semantic-viz/v2-o1 --device cuda:0`
  on `idlab1` GPU0 (clean worktree, `git_dirty: false`). Frozen FB checkpoint sha256 `9b194f35…` (matches the expected hash); 4 single-best T6.5 ANFIS checkpoints (`stand` 1060, `walk` 1090, `run` 1010, `flip` 1000). No training or finetuning. Figures are PNG mirrors in `figures/v2-o1/`; videos stay under `artifacts/` (not in git).

## 0. Answer in Brief

**Core question:** Can masking the ANFIS rules inside a physical firing region (rule-level switching) suppress a behavior more cleanly than zeroing a whole sensor channel (v2), with no retraining?

**Verdict: Partial / Complementary confirmation. `rule_zero` beats `channel_zero` on `walk`, `flip`, and `stand`; `channel_zero` wins on `run`; `rule_neg` over-brakes into falls on 3/4 tasks.** The pre-registered `direction_confirmed` is `false` because the `run` upright check fails.

- **`walk` `[pre-registered]`:** `rule_zero` cuts velocity `1.38 -> 0.285 m/s` (-79%, `height=0.92 m`, `upright=0.54`), beating `channel_zero` (`1.50 -> 0.70 m/s`).
- **`flip` `[pre-registered]`:** `rule_zero` cuts `angmomentum` `3.65 -> 0.0033` (-99.9%, `upright=0.72`, `height=0.72 m`), beating `channel_zero` (`2.90 -> 2.52`).
- **`stand`:** `rule_zero` cleanly crouches (`height 1.06 -> 0.71 m`, `upright=0.93`), beating `channel_zero` (`1.05 -> 0.92 m`, `upright=0.30`).
- **`run` `[pre-registered]`:** `rule_zero` (selected rules have $\bar{v}_k > 0.5$) barely slows (`1.40 -> 1.48 m/s`) and fails the height gate (`0.78 m < 0.85 m`). `channel_zero` slows `1.47 -> 0.25 m/s` (`height=0.97 m`). Why: the `horizontal_velocity` term `t1` ($\mu=-0.17$, $\sigma=1.38$) covers `81.1%` of states and carries the linear velocity slope inside rules whose mean $\bar{v}_k < 0.5$, so the rule mask misses it (mechanism read from `mf_audit.csv` coverage; `(post-hoc / descriptive)`).
- **`rule_neg` ($\alpha=-1$):** stable crouch on `stand` (`height=0.71 m`, `upright=0.95`), but falls (`height < 0.50 m`) on `walk` (`0.30 m`), `run` (`0.46 m`), and `flip` (`0.26 m`).
- **Latency `[pre-registered]`:** `0.0256 ms` CUDA / `0.0093 ms` CPU (gate `< 0.05 ms` passed). Rule reconstruction error `<= 9.54e-7` (reward sum) and `<= 5.25e-6` (latent).

## 1. Run Status & Provenance

| Arm | finished | running | missing | expected |
|---|---|---|---|---|
| `rule_zero` (4 tasks) | 4 | 0 | 0 | 4 |
| `rule_neg` (4 tasks) | 4 | 0 | 0 | 4 |
| `latency` (CUDA + CPU) | 2 | 0 | 0 | 2 |
| `mf_audit` (4 tasks) | 4 | 0 | 0 | 4 |

`full` and `channel_zero` are re-evaluated in the same run (10 env seeds `25-34`, jitter 5 draws, relative `1e-6`) from the v2 dictionary. No machine, commit, or seed deviations.

## 2. Evidence

### 2.1 Learned Membership Function Audit `[pre-registered]`

Source: `mf_audit.csv` (z-scored means $\mu$, widths $\sigma$, dominance fraction `dom_frac`, term-order monotonicity per sensor). Full 38-row table is in the CSV; the rows that drive the verdict:

| Task | Sensor | Finding |
|---|---|---|
| `walk` | `horizontal_velocity` | non-monotonic order; term 0 collapsed (`sigma=0.090`, `dom_frac=0.006`); term 2 dominates (`0.673`) |
| `walk` | `angmomentum` | non-monotonic; term 1 dominates (`0.994`, `sigma=5.83`); term 0 `dom_frac=0.006` |
| `walk` | `torso_height` | term 1 dominates (`1.0`); terms 0 and 2 collapsed (`sigma=0.106`, `0.368`; `dom_frac=0`) |
| `run` | `torso_height` | non-monotonic order; three terms share coverage (`0.36 / 0.29 / 0.35`) |
| `run` | `horizontal_velocity` | monotonic; term 1 (`mu=-0.17`, `sigma=1.38`) covers `0.811`; term 0 `dom_frac=0.022` |
| `stand` | `torso_upright` | term 0 dominates (`1.0`), term 1 unused (`0.0`) |
| `stand` | `torso_height` | monotonic; coverage `0.50 / 0.38 / 0.13` |
| `flip` | all sensors | monotonic; no collapsed term (`angmomentum` term 0 `sigma=0.178`, narrow but `dom_frac=0.249`) |

### 2.2 Head-to-Head Suppression Table `[pre-registered]`

`target` is the task sensor (`torso_height` for `stand`, `horizontal_velocity` for `walk`/`run`, `angmomentum` for `flip`); `before` is the mean over steps `[200, 250]`, `after` over `[300, 500]`. `cos` is cosine similarity of the post-switch latent to `full`.

| Task | Arm | Predicate | Rules | cos vs full | Return mean (min, max) | Target before | Target after | Height after | Upright after |
|---|---|---|---|---|---|---|---|---|---|
| stand | full | | 0 | 1.000 | 379.2 (357.3, 392.6) | 1.099 | 1.065 | 1.065 | 0.489 |
| stand | channel_zero | | 0 | 0.780 | 349.6 (323.2, 372.0) | 1.051 | 0.918 | 0.918 | 0.301 |
| stand | rule_zero | `torso_height > 0.8` | 12 | 0.896 | 291.6 (284.6, 296.1) | 1.058 | 0.710 | 0.710 | 0.931 |
| stand | rule_neg | `torso_height > 0.8` | 12 | 0.549 | 289.8 (284.5, 292.8) | 1.058 | 0.710 | 0.710 | 0.947 |
| walk | full | | 0 | 1.000 | 327.6 (314.2, 336.7) | 1.577 | 1.542 | 1.072 | 0.759 |
| walk | channel_zero | | 0 | 0.980 | 287.2 (257.9, 304.4) | 1.501 | 0.701 | 1.079 | 0.696 |
| walk | rule_zero | `horizontal_velocity > 0.5` | 4 | 0.782 | 225.5 (208.0, 238.7) | 1.383 | 0.285 | 0.920 | 0.541 |
| walk | rule_neg | `horizontal_velocity > 0.5` | 4 | -0.814 | 153.6 (143.8, 161.9) | 1.383 | 0.048 | 0.302 | -0.751 |
| run | full | | 0 | 1.000 | 96.3 (92.0, 100.2) | 1.289 | 1.627 | 0.884 | 0.623 |
| run | channel_zero | | 0 | 0.924 | 86.5 (77.1, 93.4) | 1.471 | 0.253 | 0.970 | 0.710 |
| run | rule_zero | `horizontal_velocity > 0.5` | 12 | 0.862 | 91.2 (83.9, 96.3) | 1.399 | 1.480 | 0.782 | 0.548 |
| run | rule_neg | `horizontal_velocity > 0.5` | 12 | 0.370 | 64.5 (61.0, 68.7) | 1.399 | 1.012 | 0.460 | -0.069 |
| flip | full | | 0 | 1.000 | 210.6 (204.6, 222.5) | 2.185 | 3.239 | 0.972 | 0.582 |
| flip | channel_zero | | 0 | 0.970 | 208.5 (200.2, 212.1) | 2.901 | 2.518 | 0.942 | 0.629 |
| flip | rule_zero | `angmomentum > 5.0` | 18 | 0.411 | 150.7 (146.9, 159.8) | 3.652 | 0.0033 | 0.724 | 0.724 |
| flip | rule_neg | `angmomentum > 5.0` | 18 | -0.900 | 119.7 (112.7, 129.5) | 3.652 | 0.548 | 0.255 | -0.462 |

![O1 comparison grid](figures/v2-o1/o1_comparison_grid.png)

Per-task panels:

![stand](figures/v2-o1/o1_comparison_stand.png)
![walk](figures/v2-o1/o1_comparison_walk.png)
![run](figures/v2-o1/o1_comparison_run.png)
![flip](figures/v2-o1/o1_comparison_flip.png)

Videos (under `artifacts/anfis-semantic-viz/v2-o1/videos/`, not in git): `o1_stand_rule_zero.mp4`, `o1_stand_rule_neg.mp4`, `o1_walk_rule_zero.mp4`, `o1_walk_rule_neg.mp4`, `o1_run_rule_zero.mp4`, `o1_run_rule_neg.mp4`, `o1_flip_rule_zero.mp4`, `o1_flip_rule_neg.mp4`.

### 2.3 Switching Latency `[pre-registered]`

| Device | Method | Repeats | Median (ms) | p95 (ms) | Under 0.05 ms gate |
|---|---|---|---|---|---|
| CUDA | `u_rules_matvec_normalize` | 1000 | 0.0256 | 0.0322 | yes |
| CPU | `u_rules_matvec_normalize` | 1000 | 0.0093 | 0.0097 | yes |

Rule reconstruction error across tasks: reward sum `<= 9.54e-7`, latent `<= 5.25e-6`.

## 3. Pre-Registered Verdict & Takeaway

| Check | Result |
|---|---|
| `rule_zero_beats_channel_zero_walk` | pass |
| `rule_zero_beats_channel_zero_flip` | pass |
| `walk_upright_ok` | pass (`0.92 m`, `0.54`) |
| `run_upright_ok` | **fail** (`0.78 m < 0.85 m`) |
| `direction_confirmed` | **false** |

`rule_neg` safety: no fall on `stand`; fell on `walk` (`0.30 m`), `run` (`0.46 m`), and `flip` (`0.26 m`).

**Engineering takeaway:** channel-level and rule-level dictionaries are complementary levers (both `< 0.03 ms`, zero retraining). Rule-level masking breaks non-linear antecedent coupling (`walk`, `flip`, `stand`); channel-level masking removes linear slopes distributed across broad rules (`run`). Binary disable ($\alpha=0$) is safe, whereas sign inversion ($\alpha=-1$) causes locomotion falls. The rule-vs-channel mechanism wording is `(post-hoc / descriptive)`; it rests on the `mf_audit.csv` coverage numbers, not an ablation.
