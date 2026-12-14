# Pre-Registration: O1 Rule-Level Switching on Walker

- **Author:** Chih-Chung, Chang
- **Date:** 2026-12-14
- **Status:** Pre-registration — awaiting approval (nothing launched). `main` @ 62a0b6c.
- **Parent experiment:** [viz-plan.md](viz-plan.md) / [report.md](report.md) (both frozen, not edited)
- **Target branch:** `feat/anfis-o1-rule-switching`

## 1. Motivation & Research Question

In v2 Experiment 1A ([report.md](report.md)), zeroing a single linear sensor channel ($W_{:,d}=0$) left strong residual behavior:

- `walk`: $\cos(z_{\text{full}}, z_{\text{supp}}) = 0.980$; $\lVert u_{\text{torso\_height}}\rVert = 1.677$ vs $\lVert u_{\text{horizontal\_velocity}}\rVert = 0.339$.
- `flip`: $\cos = 0.970$, return $-1.0\%$.

The cause is that the normalized firing weights $\bar{w}_k(\tilde{x})$ stay coupled to all sensors. They still gate the `torso_height` and `bias` rewards inside high-velocity or spinning rules.

An audit of the learned Gaussian membership functions (`term_counts = (3, 2, 3, 2)`) across the 4 best T6.5 Walker checkpoints shows collapsed and non-monotonically ordered terms under unconstrained CMA-ES:

- `walk` `horizontal_velocity`: `t0: mu=-1.40, t1: mu=-1.56, t2: mu=+1.16`.
- `walk` `torso_height`: `t1` dominates `100.0%`.
- `run` `torso_height`: `t0=-0.85 > t1=-1.59`.

Rule selection therefore must **not** rely on term index (`t0/t1/t2`).

**RQ-O1:** Does **physical firing-region rule-dictionary switching** ($u_{\text{new}} = \mathbf{Z}_{\text{rule}}\mathbf{m}$, $m_k \in \{0, -1\}$ on target rules) give cleaner mid-episode ($t=250$) behavior suppression on Walker than v2's linear sensor-channel zeroing, at the same single matrix-vector product latency (~0.025 ms) and with zero retraining?

## 2. Exact Formulation

**Rule-level reward decomposition**, with $K=36$:

$$r_\phi(x) = \sum_{k=0}^{K-1} r^{(k)}(x), \qquad r^{(k)}(x) = \bar{w}_k(\tilde{x})\Big(\sum_d W_{k,d}\tilde{x}_d + b_k\Big)$$

**Rule dictionary** $\mathbf{Z}_{\text{rule}} \in \mathbb{R}^{d_z \times 36}$:

$$u^{(k)} = \frac{1}{N}\sum_{n=1}^{N} r^{(k)}(x_n)\, B(s_n), \qquad \sum_{k=0}^{35} u^{(k)} = u_{\text{task}}$$

The reconstruction error is verified `< 1e-6` on the 10k RND reference set.

**Physical firing center** of each active rule ($\sum_n \bar{w}_k(\tilde{x}_n) > 10^{-3}$):

$$\bar{x}_k = \frac{\sum_{n=1}^{N} \bar{w}_k(\tilde{x}_n)\, x_n}{\sum_{n=1}^{N} \bar{w}_k(\tilde{x}_n)}$$

**Rule mask** $\mathbf{m} \in \mathbb{R}^{36}$: $m_k = \alpha$ for every active rule with $\bar{x}_{k,d} > \tau$, and $m_k = 1$ otherwise. Two frozen strengths:

- **Arm `rule_zero` ($\alpha = 0$):** disable target rules.
- **Arm `rule_neg` ($\alpha = -1$):** invert (actively penalize) target rules.

**Switching rule:** $u_{\text{new}} = \mathbf{Z}_{\text{rule}}\mathbf{m}$, $\;z_{\text{new}} = \sqrt{d_z}\, u_{\text{new}} / \lVert u_{\text{new}}\rVert_2$.

## 3. Frozen Experiment Protocol (Identical Controls to v2 1A)

| Factor | Value |
|---|---|
| Host / GPU | `idlab1` GPU0, pure inference |
| FB checkpoint | `artifacts/runs/fb/walker-T4.1.3.1-zsrl-297/checkpoints/660000.pt` (sha256 `9b194f35…`) |
| ANFIS checkpoints | Same 4 single-best T6.5: `stand` (1060), `walk` (1090), `run` (1010), `flip` (1000) |
| Reference set | 10k RND, `artifacts/anfis-semantic-viz/v2/reference_set.npz` |
| Eval | 10 env seeds (`25..34`), 500 steps, switch at `t = 250`, 5 jitter draws (`1e-6` relative, seed base `1000`) |
| Arms per task | `full` ($m=1$), `channel_zero` (imported from v2 `1a/suppression_table.csv`), `rule_zero` ($\alpha=0$), `rule_neg` ($\alpha=-1$) |

**Frozen predicates and pre-computed rule counts** (computed on the reference set before any rollout; not tuned afterwards):

| Task (seed) | Target sensor $d$ | Predicate ($\bar{x}_{k,d} > \tau$) | Selected rules | $\cos(z_{\text{full}}, z_{\text{rule\_zero}})$ | $\cos(z_{\text{full}}, z_{\text{rule\_neg}})$ | v2 channel $\cos$ |
|---|---|---|---:|---:|---:|---:|
| `stand` (1060) | `torso_height` | $\bar{h}_k > 0.8\text{ m}$ | 12 / 36 | `+0.896` | `+0.549` | `+0.780` |
| `walk` (1090) | `horizontal_velocity` | $\bar{v}_k > 0.5\text{ m/s}$ | 4 / 24 active | `+0.782` | `-0.814` | `+0.980` |
| `run` (1010) | `horizontal_velocity` | $\bar{v}_k > 0.5\text{ m/s}$ | 12 / 36 | `+0.862` | `+0.370` | `+0.924` |
| `flip` (1000) | `angmomentum` | $\overline{\text{am}}_k > 5.0$ | 18 / 36 | `+0.411` | `-0.900` | `+0.970` |

The report will also include the exact learned MF table (z-score $\mu$, $\sigma$, dominance %), to document why physical firing centers are used instead of term indices.

## 4. Artifacts & Output Layout

All outputs go to `artifacts/anfis-semantic-viz/v2-o1/` (v2 outputs untouched):

- `mf_audit.csv`, `mf_audit.md`
- `o1_suppression_table.csv`, `o1_suppression_table.md` (head-to-head: `full`, `channel_zero`, `rule_zero`, `rule_neg`)
- `figures/o1_comparison_grid.png` (2×2 grid, all 4 arms on the target sensor over $t \in [0, 500]$) and per-task figures
- `videos/o1_<task>_rule_zero.mp4`, `videos/o1_<task>_rule_neg.mp4` (4 + 4 videos; `t=0..250` full, `t=250..500` switched; same `video_env` as v2 1A for direct comparison)
- `latency.csv` (the $d_z \times 36$ matvec must stay `< 0.05 ms` on CUDA/CPU)
- `manifest.json`

## 5. Success Criteria & Decision Rules

- **Rule-zero beats channel-zero** if `rule_zero` achieves a strictly larger post-switch (`[300, 500]`) reduction in the target sensor than `channel_zero` on both `walk` and `flip`, while `walk`/`run` stay upright (`torso_height >= 0.85 m`, `torso_upright >= 0.50`). Otherwise the direction is not confirmed.
- **Rule-neg safety check:** report whether $\alpha = -1$ acts as an active brake (`horizontal_velocity <= 0` or stopped) or causes instability/falls (`torso_height < 0.5 m`). Both outcomes are reported honestly; $\alpha$ is not tuned post-hoc.
- **Compute budget:** pure inference on `idlab1` GPU0, about 2 minutes total. No training, no push.
