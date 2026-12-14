# Pre-Registration: Semantic-Dynamical Dictionary and Free Fuzzy Successor Features (v2)

Status: Plan only (nothing launched). 2026-12-14 · main @ 9c1e098. This plan supersedes the v1 plan and [report.md](report.md) (descriptive rule tables). v1 files and videos under `artifacts/anfis-semantic-viz/` stay untouched; all v2 outputs go to `artifacts/anfis-semantic-viz/v2/`.

## 1. Scope & Objective

**Contribution.** Show that the 4-sensor Cartesian ANFIS, built on a frozen FB model, gives two things useful for Safety / Constrained RL:

1. **Semantic-Dynamical Dictionary & Instant Switching.** The ANFIS output splits exactly into per-sensor channels plus a bias channel. Each channel maps to a latent direction $u^{(d)}$, so changing behavior (for example, suppressing one sensor's drive) is one matrix-vector product $\mathbf{Z}_{\text{dict}}\mathbf{w}$, not a new reward-inference pass.
2. **Free Fuzzy Successor Features / Exact Per-Sensor Q Decomposition.** The FB forward head gives the total Q and, with no extra training, an exact per-sensor split of it, so one can plot which sensor drives the predicted return over an episode.

**Gap.** v1 only described the rules (IF-THEN tables, ALE/ICE views). It did not use them to change behavior or to predict return. The existing `walk` ablation video suggests that removing the speed rule slows the robot, but it has no timeline, no noise band and no numbers.

**Not-Doing.**

- No retraining or finetuning of FB or ANFIS.
- No multi-seed pooling: exactly one best seed per task.
- No v1-style three-layer duplicated IF-THEN tables.
- No deletion or edit of v1 files in `artifacts/anfis-semantic-viz/`.
- No jobs on `local`; no GPU job beyond assigned `idlab1` GPU0.

## 2. Primary Comparison

| Group | Arm | Compared against | Held fixed |
|---|---|---|---|
| Contribution 1 (1A) | Suppressed arm: $z_w=\sqrt{d_z}\,\mathbf{Z}_{\text{dict}}\mathbf{w}/\lVert\mathbf{Z}_{\text{dict}}\mathbf{w}\rVert_2$ with target channel weights set to 0 at $t=250$ | Same episode with unedited $\mathbf{w}=\mathbf{1}$ | FB checkpoint, ANFIS checkpoint, env seeds |
| Contribution 1 (1C) | $\mathbf{Z}_{\text{dict}}\mathbf{w}$ multiply + L2 normalize | Full 100k RND scan + $B(s)$ pass | Hardware, warm-up |
| Contribution 2 (2A, 2B) | $\hat Q_{\text{total}}$ and $\hat Q^{(d)}$ | Realized discounted $G_{\text{total}}$, $G_{\text{true}}$, $G^{(d)}$ | FB checkpoint, ANFIS checkpoint, $z$, policy |

## 3. Definitions

- $B(s)$: backward embedding of the frozen FB model. $\tilde x$: normalized sensor input; $D$ sensors; $R$ rules; $\bar w_k$ normalized firing strength.
- **Exact channel decomposition.** First-order ANFIS is $r_\phi(x)=\sum_{k=1}^R\bar w_k(\tilde x)\big(\sum_{d=1}^D W_{k,d}\tilde x_d+b_k\big)$. It splits identically into per-sensor channels plus bias:

$$r^{(d)}(x)=\sum_{k=1}^R\bar w_k(\tilde x)W_{k,d}\tilde x_d,\qquad r^{(\text{bias})}(x)=\sum_{k=1}^R\bar w_k(\tilde x)b_k,\qquad r_\phi(x)=\sum_{d=1}^D r^{(d)}(x)+r^{(\text{bias})}(x)$$

- **Dictionary columns (unnormalized).** Projecting onto frozen $B(s)$ over $N=10{,}000$ RND transitions (seed 42, as in T6.5):

$$u^{(d)}=\frac1N\sum_{i=1}^N r^{(d)}(x_i)B(s_i),\qquad u^{(\text{bias})}=\frac1N\sum_{i=1}^N r^{(\text{bias})}(x_i)B(s_i),\qquad u_{\text{task}}=\sum_{d=1}^D u^{(d)}+u^{(\text{bias})}$$

- **Instant switching (Contribution 1).** $\mathbf{Z}_{\text{dict}}=[u^{(1)},\dots,u^{(D)},u^{(\text{bias})}]$, $\;z_w=\sqrt{d_z}\,\dfrac{\mathbf{Z}_{\text{dict}}\mathbf{w}}{\lVert\mathbf{Z}_{\text{dict}}\mathbf{w}\rVert_2}$.
- **Free Fuzzy Successor Features / Exact Per-Sensor Q Decomposition (Contribution 2).** With $\bar F(s_t,a_t,z)=\tfrac12(F_1+F_2)$ (twin forward heads):

$$\hat Q_{\text{total}}(s_t,a_t)=\bar F(s_t,a_t,z)^\top u_{\text{task}}=\sum_{d=1}^D\underbrace{\bar F(s_t,a_t,z)^\top u^{(d)}}_{\hat Q^{(d)}(s_t,a_t)}+\hat Q^{(\text{bias})}(s_t,a_t)$$

  This holds identically to floating-point precision ($<10^{-5}$).
- **Ground-truth discounted targets** ($\gamma=0.98$, $H$ = episode length):

$$G_{\text{total}}(t)=\sum_{m=0}^{H-1-t}\gamma^m r_\phi(s_{t+1+m}),\quad G^{(d)}(t)=\sum_{m=0}^{H-1-t}\gamma^m r^{(d)}(s_{t+1+m}),\quad G_{\text{true}}(t)=\sum_{m=0}^{H-1-t}\gamma^m r_{\text{true}}(s_{t+1+m})$$

## 4. Experiments

### Contribution 1: Dictionary & Instant Switching

**1A. Mid-episode zero-shot behavior suppression (Primary, all 4 Walker tasks).**
- Tasks and best seeds: `stand` (1060), `walk` (1090), `run` (1010), `flip` (1000).
- Protocol: 500-step episodes, `env_seeds = 25..34` (10 episodes plus a 5-jitter noise band with $10^{-6}$ relative jitter on $u$). The baseline runs unedited $\mathbf{w}=\mathbf{1}$ for $t\in[0,500]$. The suppressed arm switches at $t=250$ by setting the target channel weights to 0 in $\mathbf{Z}_{\text{dict}}\mathbf{w}$:
    - `walk`, `run`: suppress `horizontal_velocity` ($w_{\text{vel}}=0$): stop moving forward while staying upright.
    - `stand`: suppress `torso_height` ($w_{\text{height}}=0$): stop standing tall.
    - `flip`: suppress `torso_upright` and `angmomentum` ($w_{\text{upright}}=w_{\text{angmom}}=0$): stop flipping.
- Paper table: 4 rows (`stand`, `walk`, `run`, `flip`) comparing `Full ANFIS` return vs `Suppressed ANFIS` return (50-episode mean and jitter range), plus the target sensor mean before $[200,250)$ vs after $[300,500]$ (and post-switch `torso_height` / `torso_upright` for `walk` and `run`).
- Figures and videos: 4 task timelines, a 2×2 grid figure, and 4 mid-episode videos ($t=0..250$ full, then $t=250..500$ suppressed).

**1C. Switching latency benchmark (Primary).**
- Warmed-up CUDA and CPU wall-clock latency (median and p95 ms, speedup) of the full 100k RND scan + $B(s)$ pass vs one $\mathbf{Z}_{\text{dict}}\mathbf{w}$ multiply + L2 normalize. Latency only, not behavior quality.

**1B. Continuous safety-constraint sweep (Optional / Exploratory, NOT a Stage A gate).**
- Run only if 1A succeeds cleanly. Test $u(\lambda)=u_{\text{task}}-\lambda\,u_{\text{unsafe}}$ with a pure non-negative fuzzy safety basis $\psi_{\text{unsafe}}\in[0,1]$, which avoids first-order consequent leakage onto other sensors. Any result is tagged `(post-hoc / descriptive)`.

### Contribution 2: Free Fuzzy Successor Features

**2A. Free Q & per-sensor Q calibration (Primary, Stage A gate).**
- 20 held-out episodes (`env_seeds = 25..44`, 1000 steps) per Walker task (`stand, walk, run, flip`).
- Measure Spearman $\rho$ and Pearson $r$ between $(\hat Q_{\text{total}},G_{\text{total}})$, $(\hat Q_{\text{total}},G_{\text{true}})$, and each $(\hat Q^{(d)},G^{(d)})$.

**2B. Episode Q prediction & sensor-sum Q timeline / predictive monitor (Primary).**
- Within-episode timeline plots: (top) $\hat Q_{\text{total}}(s_t,a_t)$ vs realized $G_{\text{total}}(t)$ (and $G_{\text{true}}(t)$); (bottom) per-sensor curves $\hat Q^{(d)}(s_t,a_t)$ (`height`, `upright`, `vel`, `angmom`, `bias`) and their exact sum $\sum_d\hat Q^{(d)}+\hat Q^{(\text{bias})}=\hat Q_{\text{total}}$.
- Evaluated on (i) the 1A mid-episode switch episodes ($t=250$) and (ii) failure/fall trajectories from 2A. Fall threshold locked as `torso_height < 0.5` or `torso_upright < 0.3`; report lead time in steps before the breach.

## 5. Frozen Protocol

| Factor | Value |
|---|---|
| Host & GPU | `idlab1`, GPU0 (inference only; analysis on CPU) |
| Repo | `/mnt/train-data-1-hdd/sam/zero-shot-rl`, `main` @ `9c1e098` |
| Output | `artifacts/anfis-semantic-viz/v2/` (isolated from v1) |
| Seed rule | 1 best T6.5 `cmaes_anfis` checkpoint per task, chosen by `meta["best_iqm"]` over seeds `1000..1090`; never pooled |
| Held-out env seeds | 1A, 1B: `25..34`; 2A: `25..44` |
| Noise band | 5 jitters, $10^{-6}$ relative jitter on $u$ |
| $\gamma$ | 0.98 |
| Training / finetuning | None |
| Stage gate | A passes → run Stage B (see §7) |

**Stage A: `walker / clean` (local on `idlab1`)**

| Item | Value |
|---|---|
| FB checkpoint | `artifacts/runs/fb/walker-T4.1.3.1-zsrl-297/checkpoints/660000.pt`, sha256 `9b194f35…` |
| RND dataset | `datasets/walker/rnd/dataset.npz` (100k transitions; 10k sampled, seed 42, as in T6.5) |
| ANFIS path | `artifacts/T6.5-more-env/dicos-zsrl-t65/runs/cmaes_anfis_walker_clean_ft<seed>/out/cmaes_anfis_walker_clean_ft<seed>/models/<task>_best.pt` |

| Task | Seed | `best_iqm` |
|---|---|---|
| `stand` | 1060 | 842.51 |
| `walk` | 1090 | 726.21 |
| `run` | 1010 | 259.13 |
| `flip` | 1000 | 503.57 |

**Stage B: `point_mass_maze / clean` (gated on Stage A; optional; first sync `point_mass_maze/rnd/dataset.npz` from DiCOS to `idlab1`)**

| Item | Value |
|---|---|
| FB checkpoint | `artifacts/runs/fb/point_mass_maze-T6.5-zsrl-159/checkpoints/840000.pt`, sha256 `e008cbd9…` |

| Task | Seed | `best_iqm` |
|---|---|---|
| `reach_top_left` | 1020 | 948.77 |
| `reach_top_right` | 1000 | 787.94 |
| `reach_bottom_right` | 1070 | 654.89 |

`reach_bottom_left` (`best_iqm = 21.20`) is excluded.

## 6. Planned Outputs

All paths are under `artifacts/anfis-semantic-viz/v2/`.

| Path | Schema / content |
|---|---|
| `manifest.json` | git SHA, FB sha256, ANFIS paths and sha256, env seeds, exact command |
| `1a/suppression_table.csv`, `1a/suppression_table.md` | `task, seed, suppressed_channels, full_return_mean, full_return_min, full_return_max, suppressed_return_mean, suppressed_return_min, suppressed_return_max, target_sensor, target_before_200_250, target_after_300_500, height_after_300_500, upright_after_300_500` |
| `1a/figures/1a_suppression_<task>.png` (4 files), `1a/figures/1a_suppression_grid.png` | per-task timeline; 2×2 grid |
| `1a/videos/1a_<task>_mid_episode.mp4` (4 files) | full → suppressed at $t=250$ |
| `1c/latency.csv`, `1c/latency.md` | `device, method, n_repeats, median_ms, p95_ms, speedup_x` |
| `2a/calibration.csv` | `task, seed, channel, target, spearman_rho, pearson_r, n_steps` |
| `2a/figures/2a_scatter_<task>.png` (4 files), `2a/figures/2a_scatter_summary.png` | scatter with $\rho$, $r$ |
| `2b/lead_time.csv` | `task, env_seed, event_type, breach_step, predicted_drop_step, lead_time_steps, max_decomp_err` |
| `2b/figures/2b_q_decomp_<task>.png` (4 files), `2b/figures/2b_early_warning.png` | total vs sensor-sum Q timelines; early warning |

Selected paper figures are mirrored to `docs/anfis-semantic-viz/figures/` when the v2 report is written. 1B outputs (optional) go under `1b/` only if run. Every figure gets a reproducible command recorded in `manifest.json`.

## 7. Decision Criteria

**Stage A passes if all three hold:**

1. **2A:** Spearman $\rho\ge0.60$ on $\hat Q_{\text{total}}$ vs $G_{\text{total}}$ and on each task's primary sensor channel.
2. **1A:** clear return and target-sensor suppression after $t=250$ across the 4 tasks (with `walk` and `run` preserving upright posture while slowing down).
3. **2B:** the exact sensor-sum Q decomposition holds with max absolute error $<10^{-5}$ across all logged steps.

1B is optional and does not gate Stage B.

**Pass:** optionally sync `point_mass_maze/rnd/dataset.npz` and run Stage B.
**Fail:** report which criterion failed with its numbers; do not run Stage B and do not tune thresholds after seeing results. Any added analysis is tagged `(post-hoc / descriptive)`.

Caveats fixed in advance: results come from one seed per task, so they do not show the effect holds for other ANFIS seeds. 1C measures latency only, not behavior quality.
