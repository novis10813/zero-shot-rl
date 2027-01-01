# zero-shot-rl Experiments

All active tasks and historical experiment reports in one place.

## Active Tasks

<!-- Add new tasks under docs/<task-slug>/index.md (with optional <exp>.md and figures/) and list them below. -->

| Task | Status | Question | Summary |
|---|---|---|---|
| [anfis-mf-constraints](anfis-mf-constraints/index.md) | Complete (Stage 2, D3, Stage 3, sensor expansion, held-out 25..44; clean only) | Can the ANFIS membership functions be constrained so its IF-THEN rules stay readable without losing return? | [Report](anfis-mf-constraints/report.md). Paper setting: `constrained_bounded` with a uniform 3 terms per sensor on the exact reward sensors. Bounded ordered centers with spacing-coupled widths remove term crossing (40/240 pairs unconstrained vs 0/240) and cut dead rules from 23.4% to 1.5%. Walker return is level at 10 seeds (595.2 vs 586.5, paired difference +8.7, 95% CI -6.3 to +22.8). 2-term grids match larger ones within noise on Walker and Quadruped (Quadruped gains only 13 to 29 points over zero-shot), Point Mass Maze gains with 3 terms (paired +123.4). Walker 3,3,3,3 zero-order consequents drop final IQM to 574.2 vs 588.5 and raise dead rules from 9.1% to 53.5%, so main tables keep `first_order`. [Held-out ablation report](anfis-mf-constraints/heldout-ablation-report.md) (seeds 25..44, 17 arms): sensor expansion lifts Maze mean from 411.6 to 518.5 on best, does not help Quadruped, and adds Walker dead rules (8.9% to 27.4%) for a gain whose interval includes zero on best. All 12 ten-seed arms score higher on best than on final. Legacy T6.5 CPU runs are not comparable |
| [posthoc-anfis-projection](posthoc-anfis-projection/index.md) | Complete (Walker Stage A + Quadruped Task 2.1) | Can existing FB and Soft FB baseline latents be projected post-hoc onto ANFIS to explain policy gaps (including why `ANFIS` trails `LoLA` and `ReLA`), verify them via top-$k$ rule transplant, and plot 2D return landscapes? | [Stage A report](posthoc-anfis-projection/stage-a-report.md) (plan: [stage-a-plan](posthoc-anfis-projection/stage-a-plan.md)) and [Task 2.1 report](posthoc-anfis-projection/task-2-1-report.md) (plan: [task-2-1-plan](posthoc-anfis-projection/task-2-1-plan.md)), both refreshed on uniform 3-term `constrained_bounded` bases. Walker (81 rules): `Frozen FB`, `BLS`, `ANFIS`, `Soft FB` and `OpTI-BFM` beat the random-$z$ null on 4/4 tasks (`ANFIS` and `Soft FB` confirmed 4/4, `BLS` 2/4), `LoLA`, `ReLA` and `CMA-ES` are confirmed 0/4, 8/8 significant gaps over `ANFIS` are `basis_norm_limit`, and top-$k$ transplant is falsified (0/4), so Stage B stays closed. `Soft FB` is now projected on its matching 900k backbone. Quadruped (27 rules, 3 reward sensors): `Frozen FB`, `BLS` and `ANFIS` confirmed 4/4, `Soft FB` 2/4, `LoLA`, `CMA-ES` and 800k-final `ReLA` beat the null on 0/4, 5/5 gaps are `basis_norm_limit`, and the View B alignment check fails |
| [latent-z-stability](latent-z-stability/index.md) | Stage A complete (Stage B waived) | Are finetuned latents $z$ more stable than zero-shot $z_r$ and BLS on clean environments? | [Stage A report](latent-z-stability/stability-report.md): `CMA-ES (z)`, `LoLA (z)` and `ANFIS (sep-CMA-ES)` lift CVaR-20% on all 3 domains, while direct-$z$ search raises between-$z$ $\hat{\sigma}_z$ and diverges across seeds. The `ANFIS` consistency check is only partially confirmed: implied-$r$ corr beats direct-$z$ search on all 3 domains ($0.698 / 0.917 / 0.528$ on `walker / quadruped / point_mass_maze`) and `quadruped` also wins on $\hat{\sigma}_z = 7.3$ and $\overline{\cos} = 0.926$, but `walker` $\hat{\sigma}_z = 33.9$ is above `CMA-ES (z)` and `LoLA (z)`, and the 2-sensor maze mean drops to 413.2. `ReLA (z)` is read at its 800k `*_final.pt` and falls below `Frozen FB (z_r)` on `quadruped` and `point_mass_maze`. Tuned `BLS` lifts `walker` (333.1) and `quadruped` (709.2) with $\hat{\sigma}_z$ 5.0 / 20.1. $z_r$-initialized `OpTI-BFM` lifts `walker` (373.1 / 369.9, $\hat{\sigma}_z$ 3.5 / 16.7, $\overline{\cos}$ 0.991 / 0.990). Stage B waived (`Frozen FB (z_r)` $\hat{\sigma}_z < 30$ on 11/12 tasks) |
| [anfis-semantic-viz](anfis-semantic-viz/index.md) | Complete (v2 + O1 + P1; 2A gate failed, Stage B held) | Can the ANFIS on a frozen FB model be edited at run time to switch behavior instantly (channel-level and rule-level) and to give total Q and per-sensor Q (sensor-sum Q) for free? | [Merged v2 + O1 report](anfis-semantic-viz/report.md) (plans: [viz-plan](anfis-semantic-viz/viz-plan.md), [o1-rule-switching-plan](anfis-semantic-viz/o1-rule-switching-plan.md)) and [P1 report](anfis-semantic-viz/p1-explainability-editing-report.md) (plan: [p1-plan](anfis-semantic-viz/p1-explainability-editing-plan.md)), refreshed on `constrained_bounded` checkpoints where all 16 task and sensor pairs keep ordered centers. `rule_zero` stops `run` (1.77 to 0.02 m/s, height 0.95 m, upright 0.70) and crouches `stand`, ties `channel_zero` on `walk` (O1 `direction_confirmed` false) and is partial on `flip`. `rule_neg` falls on 3/4 tasks. 2B decomposition passes (5.7e-14) and 2A fails on all 4 tasks, so the point-mass-maze Stage B is held. P1: `IF-THEN` reconstruction passes on 70 checkpoints, rule editing passes the random-mask and posture gates on 1/4 `walker` tasks (`stand`) and 0/3 on the 2-sensor maze, and the channel-vs-rule selection criterion is falsified. v1 [report](anfis-semantic-viz/archive-v1/report-v1.md) archived |
| [lola-anfis-diagnosis](lola-anfis-diagnosis/index.md) | Archived (legacy unconstrained 3,2,3,2; excluded from paper) | Why does `LoLA + ANFIS` trail `LoLA (z)` despite full $\mathbb{R}^{50}$ span, and can we fix it on clean Walker? | [Stage B report](lola-anfis-diagnosis/stage-b-report.md): `T2` SVD whitening (`λ=1e-4`) eliminates late drop (4.2 pts) & recovers 86.0% of held-out `Final` gap (39.3% on `Best`), revealing a sharp return-vs.-interpretability Pareto frontier ($R^2: 0.649 \to 0.039$, $\|\theta\|_{\text{fixed}}: 74.5 \to 1{,}781$) |

## Legacy Tasks (T01–T6.5, archived)

The `tasks/` directories were removed from the working tree. Their reports are kept in the git tag `archive/pre-restructure` at `tasks/<task>/REPORT.md` (read one with `git show archive/pre-restructure:tasks/<task>/REPORT.md`).

<details markdown="1">
<summary>Legacy task reports (T01 to T6.5)</summary>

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

</details>
