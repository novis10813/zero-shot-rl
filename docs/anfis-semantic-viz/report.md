# Results: Semantic-Dynamical Dictionary and Free Fuzzy Successor Features (v2, Stage A)

- **Author:** Chih-Chung, Chang
- **Date:** 2026-12-14
- **Plan:** [viz-plan.md](viz-plan.md) (the v1 rule-table report is kept as [report-v1.md](report-v1.md))
- **Commit:** `a07350f` on `feat/anfis-semantic-viz-v2`
- **Provenance:** every number comes from `artifacts/anfis-semantic-viz/v2/` (`manifest.json`, `1a/suppression_table.csv`, `1c/latency.csv`, `2a/calibration.csv`, `2b/lead_time.csv`), produced by
  `MUJOCO_GL=egl uv run python -m zero_shot_rl.analysis.anfis_safety_v2.run_stage_a --out artifacts/anfis-semantic-viz/v2 --device cuda:0`
  on `idlab1` GPU0. Frozen FB checkpoint sha256 `9b194f35…` (matches the expected hash); 4 single-best T6.5 `cmaes_anfis` checkpoints (`stand` 1060, `walk` 1090, `run` 1010, `flip` 1000). No training or finetuning. Figures are PNG mirrors in `figures/v2/`; videos stay under `artifacts/` (not in git).

## 0. Answer in Brief

**Core question:** Can the 4-sensor ANFIS on a frozen FB model be split exactly into per-sensor channels so that behavior switches instantly and the total and per-sensor Q come for free?

**Verdict: conditional / partial pass. Stage A gate 2A failed, so Stage B (`point_mass_maze`) is held.**

- **RQ1 (dictionary switching and behavior suppression, 1A/1C) `[pre-registered]`: conditional yes.** Zeroing `horizontal_velocity` at $t=250$ cuts speed by 83% in `run` (`1.47 -> 0.25 m/s`) and 53% in `walk` (`1.50 -> 0.70 m/s`), with `height >= 0.97 m` and `upright >= 0.70` (`run`) / `0.696` (`walk`). `stand` height drops modestly (`1.05 -> 0.92 m`) but `upright` falls to `0.30`. `flip` barely changes (`angmomentum 2.90 -> 2.52`, return `-1.0%`). Switching takes `0.025 ms` on CUDA (`145.8x` faster than the 100k RND scan) and `0.0086 ms` on CPU (`9,081x`).
- **RQ2 (free Q and per-sensor Q, 2A/2B) `[pre-registered]`: no on the 2A calibration gate; yes on the exact decomposition.** The per-sensor split sums to the total Q to `8.53e-14` (gate `<1e-5`, passed). But Spearman $\rho \ge 0.60$ holds only for `run` ($\rho=0.622$, $r=0.724$); `flip` (`0.543`), `walk` (`0.433`) and `stand` (`0.297`) fail. Clean-Walker falls are few and mostly early, so the early-warning evidence is thin (6 of 31 fall events show a predicted drop before the breach).

Per `viz-plan.md` §7, **Stage B is held pending a user decision.**

## 1. Run Status & Provenance

| Arm | finished | running | missing | expected |
|---|---|---|---|---|
| 1A (suppression, 4 tasks) | 4 | 0 | 0 | 4 |
| 1C (latency, CUDA + CPU) | 2 | 0 | 0 | 2 |
| 2A (calibration, 4 tasks) | 4 | 0 | 0 | 4 |
| 2B (Q decomposition, 4 tasks) | 4 | 0 | 0 | 4 |
| Stage B (`point_mass_maze`) | 0 | 0 | 0 | held |

Operational notes:

- One run, one commit (`a07350f`, `git_dirty: false`), `idlab1` GPU0 as planned; no resumes or cancellations.
- 1B (optional safety sweep) was **not run**; it does not gate Stage B.
- v1 artifacts under `artifacts/anfis-semantic-viz/` are untouched. In `docs/`, the v1 report moved to `report-v1.md` so this file could hold the v2 report.
- The plan does not freeze a numeric threshold for "clear" 1A suppression; the verdicts below are read from the numbers.

## 2. Evidence

### 2.1 Experiment 1A: Mid-Episode Zero-Shot Behavior Suppression `[pre-registered]`

Suppression works for the velocity tasks and not for `flip`. 10 episodes (`env_seeds 25..34`) x 5 jitter draws; "range" is min..max of the jitter-draw means. Target sensor: mean before $[200,250)$ vs after $[300,500]$.

| Task | Suppressed channel(s) | Full return (range) | Suppressed return (range) | Δ return | Target before -> after | Height / upright after |
|---|---|---|---|---|---|---|
| `stand` | `torso_height` | 379.2 (357.3–392.6) | 349.6 (323.2–372.0) | -7.8% | height `1.051 -> 0.918` | `0.918` / `0.301` |
| `walk` | `horizontal_velocity` | 327.6 (314.2–336.7) | 287.2 (257.9–304.4) | -12.3% | vel `1.501 -> 0.701` | `1.079` / `0.696` |
| `run` | `horizontal_velocity` | 96.3 (92.0–100.2) | 86.5 (77.1–93.4) | -10.1% | vel `1.471 -> 0.253` | `0.970` / `0.710` |
| `flip` | `torso_upright` + `angmomentum` | 210.6 (204.6–222.5) | 208.5 (200.2–212.1) | -1.0% | angmom `2.901 -> 2.518` | `0.942` / `0.629` |

- `walk` and `run` slow down and stay up, as pre-registered. The `walk` `upright` of `0.696` is just under `0.70`.
- `stand` loses height only 13% but tilts to `upright 0.30`: the posture degrades more than the target sensor suggests.
- `flip` ranges overlap (`204.6–222.5` vs `200.2–212.1`), so the `-1.0%` return change is not separable from jitter. The plan suppresses `torso_upright` and `angmomentum` together, yet the measured drop in `angmomentum` is only `13%`. A likely reason is that the `flip` rule relies on height and bias rather than on a linear `angmomentum` term (not tested; `(post-hoc / descriptive)`).

![1A suppression grid](figures/v2/1a_suppression_grid.png)

Per-task timelines: `figures/v2/1a_suppression_{stand,walk,run,flip}.png`. Videos (full -> suppressed at $t=250$, not in git):

- `artifacts/anfis-semantic-viz/v2/1a/videos/1a_stand_mid_episode.mp4`
- `artifacts/anfis-semantic-viz/v2/1a/videos/1a_walk_mid_episode.mp4`
- `artifacts/anfis-semantic-viz/v2/1a/videos/1a_run_mid_episode.mp4`
- `artifacts/anfis-semantic-viz/v2/1a/videos/1a_flip_mid_episode.mp4`

### 2.2 Experiment 1C: Switching Latency `[pre-registered]`

One $\mathbf{Z}_{\text{dict}}\mathbf{w}$ multiply + L2 normalize is 2 to 4 orders of magnitude cheaper than re-scanning 100k RND transitions.

| Device | Method | Repeats | Median (ms) | p95 (ms) | Speedup |
|---|---|---|---|---|---|
| CUDA | full RND scan + $B(s)$ | 50 | 3.624 | 3.648 | 1x |
| CUDA | $\mathbf{Z}_{\text{dict}}\mathbf{w}$ + normalize | 1000 | 0.0249 | 0.0261 | 145.8x |
| CPU | full RND scan + $B(s)$ | 5 | 78.46 | 82.50 | 1x |
| CPU | $\mathbf{Z}_{\text{dict}}\mathbf{w}$ + normalize | 1000 | 0.00864 | 0.00932 | 9,081x |

This is latency only. The CPU baseline has just 5 repeats.

### 2.3 Experiment 2A: Free Q & Per-Sensor Q Calibration `[pre-registered]`

The gate fails: only `run` clears $\rho \ge 0.60$ on $(\hat Q_{\text{total}}, G_{\text{total}})$, and no task passes on its primary sensor channel. 20 held-out episodes (`env_seeds 25..44`), 20,000 steps per task.

| Task | $\rho$ total vs $G_{\text{total}}$ | $r$ | $\rho$ total vs $G_{\text{true}}$ | Primary channel | $\rho$ primary | Gate |
|---|---|---|---|---|---|---|
| `stand` | 0.297 | 0.504 | 0.314 | `torso_height` | 0.165 | fail |
| `walk` | 0.433 | 0.517 | 0.383 | `horizontal_velocity` | 0.426 | fail |
| `run` | 0.622 | 0.724 | 0.592 | `horizontal_velocity` | 0.556 | fail (primary) |
| `flip` | 0.543 | 0.676 | 0.479 | `angmomentum` | -0.103 | fail |

Primary channel: the suppressed target sensor of 1A (`flip` uses `angmomentum`, as in the manifest). `run` passes on total but fails on its primary channel, so the 2A gate fails overall.

![2A scatter summary](figures/v2/2a_scatter_summary.png)

Per-task scatters: `figures/v2/2a_scatter_{stand,walk,run,flip}.png`.

**(post-hoc / descriptive)** Excluding the finite-horizon tail (keeping steps `[0:750]`) does not rescue `stand` (`0.297 -> 0.261`) or `walk` (`0.433 -> 0.473`). That points to critic approximation noise on steady-state plateaus rather than boundary truncation. This check was run ad hoc and is not saved in `calibration.csv`.

### 2.4 Experiment 2B: Episode Q Prediction & Sensor-Sum Q Decomposition `[pre-registered]`

The exact decomposition holds: `max_decomp_err = 8.53e-14` over all logged steps (gate `<1e-5`; per-episode errors `1.1e-14` to `8.5e-14`). Timelines show $\hat Q^{(\text{horizontal\_velocity})}$ dropping at $t=250$ in `run` and `walk`.

| `run` | `walk` |
|---|---|
| ![2B run](figures/v2/2b_q_decomp_run.png) | ![2B walk](figures/v2/2b_q_decomp_walk.png) |
| `stand` | `flip` |
| ![2B stand](figures/v2/2b_q_decomp_stand.png) | ![2B flip](figures/v2/2b_q_decomp_flip.png) |

Early warning (fall = `torso_height < 0.5` or `torso_upright < 0.3`; 20 episodes per task, from `lead_time.csv`):

| Task | Already down at burn-in (excluded) | Fall events | Predicted drop before breach | Lead time (steps) |
|---|---|---|---|---|
| `stand` | 14 | 6 | 1 | 50 |
| `walk` | 11 | 9 | 1 | 26 |
| `run` | 11 | 9 | 1 | 50 |
| `flip` | 13 | 7 | 3 | 50, 39, 5 |

Most fall events breach within roughly the first 20–75 steps and have no predicted drop recorded; 11 to 14 of the 20 episodes per task start already down at burn-in and are excluded. With 1 to 3 detections per task, no early-warning claim is supported (`(post-hoc / descriptive)`).

![2B early warning](figures/v2/2b_early_warning.png)

## 3. Stage A Gate Verdict & Limits

| Gate | Criterion | Result | Verdict |
|---|---|---|---|
| 2A | $\rho \ge 0.60$ on total and primary channel | only `run` total passes (`0.622`); no primary channel passes | **fail** |
| 1A | clear return and target suppression, `walk`/`run` upright | `walk`, `run` yes; `stand` partial; `flip` weak | pass (descriptive; "clear" not frozen numerically) |
| 2B | decomposition error `<1e-5` | `8.53e-14` | **pass** |
| 1C | latency only | `145.8x` CUDA, `9,081x` CPU | descriptive |

Stage A requires all three gates; 2A fails, so Stage B is held.

Limits:

- One best seed per task (chosen by `best_iqm`), never pooled; no seed-variance estimate.
- `flip`: channel suppression barely changes behavior, and the primary-channel $\rho$ is negative, so the `angmomentum` channel is not a usable handle for this task.
- Clean-Walker falls are few and early; the early-warning result is anecdotal.
- The 2A tail-exclusion check is not saved in the artifacts.
- 1B was not run.

## 4. Delivery Checklist

| Sub-task / delivery | Status | Where |
|---|---|---|
| 1A suppression table, figures, videos | done | §2.1; `artifacts/anfis-semantic-viz/v2/1a/` |
| 1C latency | done | §2.2; `1c/latency.csv` |
| 2A calibration | done, gate failed | §2.3; `2a/calibration.csv` |
| 2B decomposition and lead time | done | §2.4; `2b/lead_time.csv` |
| 1B safety sweep | not run (optional) | n/a |
| Stage B | held | §0 |
