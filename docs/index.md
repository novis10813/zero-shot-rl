# zero-shot-rl Experiments

All active tasks and historical experiment reports in one place.

## Active Tasks

<!-- Add new tasks under docs/<task-slug>/index.md (with optional <exp>.md and figures/) and list them below. -->

| Task | Status | Question | Summary |
|---|---|---|---|
| [latent-z-stability](latent-z-stability/index.md) | Stage A complete (Stage B waived) | Are finetuned latents $z$ more stable than zero-shot $z_r$ and BLS on clean environments? | [Stage A report](latent-z-stability/stability-report.md): online finetuning lifts CVaR-20% & cuts $\hat{\sigma}_e$, direct-$z$ diverges across seeds, while `ANFIS (sep-CMA-ES)` preserves high latent/semantic consistency; Stage B waived (`Frozen FB z_r` $\hat{\sigma}_z < 30$ on 11/12 tasks) |
| [anfis-semantic-viz](anfis-semantic-viz/index.md) | Complete (Walker, seed 1000) | Can the 4-sensor ANFIS be read as `IF…THEN` rules per task, and do the rules make sense for `stand`, `walk`, `run`, `flip`? | [Report](anfis-semantic-viz/report.md): exact `IF…THEN` tables from 160 model-generated rollouts; walk is compact (5 rules for 80% of importance), stand and run are diffuse (14 to 17 rules), `torso_upright` has the opposite sign to the reward in 6 of 8 (task, latent) pairs; descriptive, judged by eye |
| [lola-anfis-diagnosis](lola-anfis-diagnosis/index.md) | Complete (Stage A + B) | Why does `LoLA + ANFIS` trail `LoLA (z)` despite full $\mathbb{R}^{50}$ span, and can we fix it on clean Walker? | [Stage B report](lola-anfis-diagnosis/stage-b-report.md): `T2` SVD whitening (`λ=1e-4`) eliminates late drop (`4.2` pts) & recovers 86.0% of held-out `Final` gap (39.3% on `Best`), revealing a sharp return-vs.-interpretability Pareto frontier ($R^2: 0.649 \to 0.039$, $\|\theta\|_{\text{fixed}}: 74.5 \to 1{,}781$) |

## Legacy Tasks (T01–T6.5, frozen)

Historical reports live in frozen `tasks/<task>/REPORT.md` and are included automatically when built via `./scripts/docs.sh`.

| Task | Summary |
|---|---|
| [T01-fb-reproduction](legacy/T01-fb-reproduction/REPORT.md) | 官方 FB 重現報告：ExORL Walker RND-100k |
| [T04-mcfb-pessimism](legacy/T04-mcfb-pessimism/REPORT.md) | Is MC-FB more pessimistic than VC-FB? |
| [T05-opt-to-pessi](legacy/T05-opt-to-pessi/REPORT.md) | 固定 standard FB 下的 reward 修正比較 |
| [T06-latent-switching](legacy/T06-latent-switching/REPORT.md) | Q-guided per-step latent switching |
| [T3.2-ood-robustness](legacy/T3.2-ood-robustness/REPORT.md) | optimistic、pessimistic、random 與 Q-guided 在動力學偏移下的 return |
| [T3.3.1-action-evaluation](legacy/T3.3.1-action-evaluation/REPORT.md) | VC-FB 動作與資料行為距離評估 |
| [T4.1-optimistic-task-inference](legacy/T4.1-optimistic-task-inference/REPORT.md) | OpTI-BFM 在本 repo 的 FB 上 2–3 episode 追上離線 z，動力學偏移下仍收斂 |
| [T4.1.2-dynamic-shift-detection](legacy/T4.1.2-dynamic-shift-detection/REPORT.md) | FB Bellman 殘差能否偵測動力學偏移 |
| [T4.1.2.1-action-conditioned-detection](legacy/T4.1.2.1-action-conditioned-detection/REPORT.md) | 動作條件動力學模型能否偵測動力學偏移 |
| [T4.1.2.2-conditioned-vae](legacy/T4.1.2.2-conditioned-vae/REPORT.md) | CVAE 轉移模型能否偵測動力學偏移 |
| [T4.1.3.0-online-value-correction](legacy/T4.1.3.0-online-value-correction/REPORT.md) | 固定 latent 下對 FB 做線上價值修正 |
| [T4.1.3.2-fb-aa](legacy/T4.1.3.2-fb-aa/REPORT.md) | 偵測環境動力學改變並以修改動作補償 |
| [T5.1-fb-aa-improvement](legacy/T5.1-fb-aa-improvement/REPORT.md) | 兩階段特徵預測器與動作轉換 ($g_0, g_1, T_\theta$) |
| [T5.2-action-saturation](legacy/T5.2-action-saturation/REPORT.md) | Action Saturation：actuator 功率上界測試 |
| [T6-anfis](legacy/T6-anfis/REPORT.md) | 以 ANFIS 最佳化 FB Latent $z$（Clean Walker 初測） |
| [T6.1-ood-fuzzy](legacy/T6.1-ood-fuzzy/REPORT.md) | 在 Walker OOD 動力學中以 ANFIS 尋找更好的 FB latent $z$ |
| [T6.2-faster-update-algo](legacy/T6.2-faster-update-algo/REPORT.md) | 在 Walker OOD 動力學中比較快速潛向量適應演算法 |
| [T6.3-sensors](legacy/T6.3-sensors/REPORT.md) | ANFIS 規則字典的秩與 sensor 數量 |
| [T6.4-fuzzy-add-rule](legacy/T6.4-fuzzy-add-rule/REPORT.md) | ANFIS 的 sensors 之間的交互作用是必要的嗎？ |
| [T6.5-more-env](legacy/T6.5-more-env/REPORT.md) | 將 CEM、CMA-ES、LoLA 潛向量適應推廣至 Quadruped 與 Point Mass Maze |
