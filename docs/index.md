# zero-shot-rl Experiments

All active tasks and historical experiment reports in one place.

## Active Tasks

<!-- Add new tasks under docs/<task-slug>/index.md (with optional <exp>.md and figures/) and list them below. -->

| Task | Status | Question | Summary |
|---|---|---|---|
| [anfis-mf-constraints](anfis-mf-constraints/index.md) | Complete (Stage 2, D3, Stage 3; clean only) | Can the ANFIS membership functions be constrained so its IF-THEN rules stay readable without losing return? | [Report](anfis-mf-constraints/report.md). Paper setting: `constrained_bounded` with a uniform 3 terms per sensor on the exact reward sensors. Bounded ordered centers with spacing-coupled widths remove term crossing (40/240 pairs unconstrained vs 0/240) and cut dead rules from 23.4% to 1.5%. Walker return is level at 10 seeds (595.2 vs 586.5, paired difference +8.7, 95% CI -6.3 to +22.8). 2-term grids match larger ones within noise on Walker and Quadruped (Quadruped gains only 13 to 29 points over zero-shot), Point Mass Maze gains with 3 terms (paired +123.4). Legacy T6.5 CPU runs are not comparable |
| [posthoc-anfis-projection](posthoc-anfis-projection/index.md) | Complete (Walker Stage A + Quadruped Task 2.1) | Can existing FB and Soft FB baseline latents be projected post-hoc onto ANFIS to explain policy gaps (including why `ANFIS` trails `LoLA` and `ReLA`), verify them via top-$k$ rule transplant, and plot 2D return landscapes? | [Stage A report](posthoc-anfis-projection/stage-a-report.md) (plan: [stage-a-plan](posthoc-anfis-projection/stage-a-plan.md)). RQ1: `Frozen FB`, `ANFIS`, `BLS`, `Soft FB`, and $z_r$-initialized `OpTI-BFM` all beat null on 4/4 tasks at $\rho_{\text{task}}$ (`BLS` confirmed 3/4, denoised 1.39x on `run`; `Soft FB` confirmed 2/4, retention 0.86 to 1.07; `OpTI-BFM` confirmed on `stand` 1.01/0.97, falsified on `walk` 0.73/0.71), while `LoLA`, `ReLA`, `CMA-ES` fail (retention 0.43 to 0.85). RQ2A: 10/10 significant gaps are `basis_norm_limit` even in learned-MF bases. RQ2B: top-$k$ rule transplant falsified (0/4 passing), so Stage B stays closed. Task 2.1 (`quadruped`, [report](posthoc-anfis-projection/task-2-1-report.md)): replicates offline/ANFIS null-beating 4/4, `LoLA`/`CMA-ES` RQ1 failure (0/4), and 8/8 `basis_norm_limit` even in learned-MF bases; View B holds for in-basis methods only |
| [latent-z-stability](latent-z-stability/index.md) | Stage A complete (Stage B waived) | Are finetuned latents $z$ more stable than zero-shot $z_r$ and BLS on clean environments? | [Stage A report](latent-z-stability/stability-report.md): online finetuning lifts CVaR-20% & cuts $\hat{\sigma}_e$, direct-$z$ diverges across seeds, while `ANFIS (sep-CMA-ES)` preserves high latent/semantic consistency; per-task tuned `BLS` lifts `walker` (333.1) and `quadruped` (709.2) with low $\hat{\sigma}_z$ (5.0 / 20.1), and $z_r$-initialized `OpTI-BFM` lifts `walker` (373.1 / 369.9, $\hat{\sigma}_z$ 3.5 / 16.7, $\overline{\cos}$ 0.991 / 0.990) while eliminating sparse-maze drift; Stage B waived (`Frozen FB z_r` $\hat{\sigma}_z < 30$ on 11/12 tasks) |
| [anfis-semantic-viz](anfis-semantic-viz/index.md) | Complete (v2 + O1; 2A gate failed, Stage B held) | Can the ANFIS on a frozen FB model be edited at run time to switch behavior instantly (channel-level and rule-level) and to give total Q and per-sensor Q (sensor-sum Q) for free? | [Merged v2 + O1 report](anfis-semantic-viz/report.md) (plans: [viz-plan](anfis-semantic-viz/viz-plan.md), [o1-rule-switching-plan](anfis-semantic-viz/o1-rule-switching-plan.md)). RQ1: complementary levers. `rule_zero` fixes flip and stand and strengthens walk, `channel_zero` wins on run (O1 `direction_confirmed` false, run height 0.78 m < 0.85 m), `rule_neg` falls on 3/4 tasks. RQ2: 2B exact decomposition passes (err 8.5e-14), 2A gate fails (rho >= 0.60 only for run), so Stage B (point-mass maze) is held. v1 [report](anfis-semantic-viz/archive-v1/report-v1.md) archived |
| [lola-anfis-diagnosis](lola-anfis-diagnosis/index.md) | Complete (Stage A + B) | Why does `LoLA + ANFIS` trail `LoLA (z)` despite full $\mathbb{R}^{50}$ span, and can we fix it on clean Walker? | [Stage B report](lola-anfis-diagnosis/stage-b-report.md): `T2` SVD whitening (`λ=1e-4`) eliminates late drop (`4.2` pts) & recovers 86.0% of held-out `Final` gap (39.3% on `Best`), revealing a sharp return-vs.-interpretability Pareto frontier ($R^2: 0.649 \to 0.039$, $\|\theta\|_{\text{fixed}}: 74.5 \to 1{,}781$) |

## Legacy Tasks (T01–T6.5, archived)

The `tasks/` directories were removed from the working tree. Their reports are kept in the git tag `archive/pre-restructure` at `tasks/<task>/REPORT.md` (read one with `git show archive/pre-restructure:tasks/<task>/REPORT.md`).

| Task | Summary |
|---|---|
| `T01-fb-reproduction` | 官方 FB 重現報告：ExORL Walker RND-100k |
| `T04-mcfb-pessimism` | Is MC-FB more pessimistic than VC-FB? |
| `T05-opt-to-pessi` | 固定 standard FB 下的 reward 修正比較 |
| `T06-latent-switching` | Q-guided per-step latent switching |
| `T3.2-ood-robustness` | optimistic、pessimistic、random 與 Q-guided 在動力學偏移下的 return |
| `T3.3.1-action-evaluation` | VC-FB 動作與資料行為距離評估 |
| `T4.1-optimistic-task-inference` | OpTI-BFM 在本 repo 的 FB 上 2–3 episode 追上離線 z，動力學偏移下仍收斂 |
| `T4.1.2-dynamic-shift-detection` | FB Bellman 殘差能否偵測動力學偏移 |
| `T4.1.2.1-action-conditioned-detection` | 動作條件動力學模型能否偵測動力學偏移 |
| `T4.1.2.2-conditioned-vae` | CVAE 轉移模型能否偵測動力學偏移 |
| `T4.1.3.0-online-value-correction` | 固定 latent 下對 FB 做線上價值修正 |
| `T4.1.3.2-fb-aa` | 偵測環境動力學改變並以修改動作補償 |
| `T5.1-fb-aa-improvement` | 兩階段特徵預測器與動作轉換 ($g_0, g_1, T_\theta$) |
| `T5.2-action-saturation` | Action Saturation：actuator 功率上界測試 |
| `T6-anfis` | 以 ANFIS 最佳化 FB Latent $z$（Clean Walker 初測） |
| `T6.1-ood-fuzzy` | 在 Walker OOD 動力學中以 ANFIS 尋找更好的 FB latent $z$ |
| `T6.2-faster-update-algo` | 在 Walker OOD 動力學中比較快速潛向量適應演算法 |
| `T6.3-sensors` | ANFIS 規則字典的秩與 sensor 數量 |
| `T6.4-fuzzy-add-rule` | ANFIS 的 sensors 之間的交互作用是必要的嗎？ |
| `T6.5-more-env` | 將 CEM、CMA-ES、LoLA 潛向量適應推廣至 Quadruped 與 Point Mass Maze |
