# T6.5.2-soft-fb

父任務：`T6.5-more-env`（本分支自 `task/T6.5-more-env` 分出）。

本任務實作 Soft FB（Bagatella et al., "Soft Forward-Backward Representations for Zero-shot Reinforcement Learning with General Utilities", arXiv:2602.06769）的隱式版本（Section 4, Eq. 4–10），註冊於 `zero_shot_rl/train/main_exorl.py` 的 `soft_fb` 演算法分支。

## 訓練指令格式

```bash
uv run python -m zero_shot_rl.train.main_exorl soft_fb <domain_name> rnd \
  --eval_tasks <task1> <task2> ... \
  --seed <seed> \
  --dataset_path <path/to/dataset.npz>
```

其中 `<domain_name>` 為 `walker`、`quadruped` 或 `point_mass_maze`（`point_mass_maze` 會比照 `fb` 自動套用 `discount=0.99` 與 `z_dimension=100`）。

## 實作選擇與限制

1. **繼承 `FB` 類別介面（`agents/soft_fb/agent.py`）**：`SoftFB` 繼承 `FB` 並覆寫建構子（直接呼叫 `AbstractAgent.__init__` 以免配置未使用的 `FB` 網路），使 `OfflineRLWorkspace`、`zero_shot_rl/finetune/anfis_updaters.py` 的 `evaluate_zs` 及所有 `isinstance(agent, FB)` 檢查皆可無須修改即相容運作。
2. **訓練期 $z$ 取樣分布與混合方式（Section 4.3、Appendix E.1）** *[影響結果]*：新增設定鍵 `z_radius_dist`，支援：
   - `"uniform_volume"`（預設）：論文 Section 4.3 原文定義之 $z \sim \mathcal{U}(\text{unit ball})$，方向取標準常態正規化、半徑 $r = U^{1/d}$（$U \sim \text{Uniform}(0, 1)$）。
   - `"uniform_radius"`：半徑 $r = U \sim \text{Uniform}(0, 1)$，於高維（$d=50, 100$）時讓低範數／高熵區域獲得均等取樣。
   此半徑分布同時套用於隨機取樣的 $z$ 與 `z_mix_ratio` 混入的正規化 $B(s)$ 嵌入。
3. **測試期 $z$ 範數縮放（Section 4.3、Fig. 5）** *[影響結果]*：新增設定鍵 `eval_z_norm`（預設 `1.0`，對應論文 Fig. 5 / Table 4 線性任務表現最佳之確定性邊界）。`infer_z` 維持回傳本 repo 慣例的 $\sqrt{d}$ 正規化向量；`SoftActorModel.forward` 與 `SoftFB.predict_q` 收到 $\|z\| > 1 + 10^{-4}$ 的輸入（即 $\sqrt{d}$ 形式）時，會在內部呼叫 `rescale_eval_z` 將其縮放至 `eval_z_norm`。
4. **評估期使用平均動作（`OfflineRLWorkspace` / `evaluate_zs` 限制）** *[影響結果]*：`OfflineRLWorkspace.eval` 與 `zero_shot_rl/env/walker.py` 的 `policy` 皆以 `sample=False` 呼叫 `actor`，回傳平均動作 $\tanh(\mu)$。因此即使設定 `eval_z_norm < 1`，在既有評估路徑下也不會對政策熵取樣（僅改變輸入給 $\mu$ 的 $z$）。
5. **直接呼叫 `agent.FB.forward_representation` 之下游相容性限制**：SoftFB 的 $F_\theta$ 僅在單位球內（$\|z\| < 1$）訓練，而 `rescale_eval_z` 僅實作於 `SoftActorModel` 與 `SoftFB.predict_q`。後續若以 SoftFB 作為 ANFIS、value correction 或線上推論 backbone 且直接呼叫 `agent.FB.forward_representation(obs, action, z)`，呼叫端必須先自行呼叫 `rescale_eval_z`。
6. **溫度定義（Eq. 6, 9–10）**：嚴格採用論文重參數化後的溫度 $(1 - \|z\|)$（以 `clamp(min=0.0)` 防護數值誤差），不額外引入固定熵係數。
7. **雙網路聚合方式（Section 4.3、Table 6）** *[影響結果]*：現有 `agents/fb/` 使用 `torch.min`，論文 Section 4.3 與 Table 6 明確指定 `Q-value aggregation: mean`。新增設定鍵 `q_aggregation`（預設 `"mean"`，亦支援 `"min"`），用於 $M$、$Q_R$ 與 $Q_{\mathcal{H}}$ 的雙網路聚合。
8. **隨機政策與 pre-tanh 對數機率（Section 4.3、Appendix E）**：沿用 `agents/fb/base.py` 的 `ActorModel(..., gaussian_actor=True)`（`AbstractGaussianActor` + `SquashedNormal`，可學習對數標準差範圍 $[-5, 2]$）。`SoftActorModel.sample_with_log_prob` 直接從 pre-tanh 高斯樣本 $u$ 計算動作 $\tanh(u)$ 與精確 Jacobian 修正對數機率（$2(\log 2 - u - \text{softplus}(-2u))$），避免在動作飽和處使用 `atanh(±1)` 造成精度損失或梯度消失。
9. **熵評論家 $Q_{\mathcal{H},\eta}$ 架構（Eq. 8、Appendix E）**：新增 `EntropyCritic`（`agents/soft_fb/models.py`），結構與 `ForwardRepresentation` 相同（`obs_action_preprocessor` + `obs_z_preprocessor` + 雙網路 MLP），僅將輸出維度改為 `1`，並配置同步 Polyak 更新（`tau: 0.01`）的目標網路與獨立 `Adam` 優化器（`entropy_critic_learning_rate: 0.0001`）。
10. **Backward 表徵正規化（`agents/fb/base.py`）**：`BackwardRepresentation` 維持 `agents/fb/` 的 $\sqrt{d}$ 正規化輸出，此為本 repo 的 FB 慣例（論文並未指定 $B$ 的尺度），以保持 `FB` 正交正規化損失（$B B^\top \approx I_d$）與 $F^\top B$ 數值尺度一致。

## 超參數設定對照表（`agents/soft_fb/config.yaml`）

| 設定鍵 | `config.yaml` 值 | 來源 | 論文值（若不同） |
|---|---|---|---|
| `batch_size` | `512` | FB default | `1024`（Table 6） |
| `max_buffer_episodes` | `5000` | FB default | — |
| `z_inference_steps` | `10000` | FB default | — |
| `discount` | `0.98`（`maze`: `0.99`） | FB default / Paper App. E.2 | 一致 |
| `eval_frequency` | `20000` | FB default | — |
| `eval_rollouts` | `10` | FB default | `10`（App. E.2） |
| `name` | `"soft_fb"` | Soft FB | — |
| `preprocessor_hidden_dimension` | `1024` | FB default | Table 6 無獨立前處理器；`F`/`π`/`Q_H` 總寬 `1024` |
| `preprocessor_hidden_layers` | `2` | FB default | 前處理 `2` 層 + 後段 `2` 層，合計深 `4` 層（Table 6） |
| `preprocessor_output_dimension` | `512` | FB default | — |
| `preprocessor_activation` | `"relu"` | FB default | — |
| `z_dimension` | `50`（`maze`: `100`） | FB default / Paper Table 6 | `50`（Table 6） |
| `forward_hidden_dimension` | `1024` | FB default / Paper Table 6 | `1024`（Table 6） |
| `forward_hidden_layers` | `2` | FB default | 含前處理器合計深 `4`（Table 6） |
| `forward_number_of_features` | `2` | FB default | — |
| `forward_activation` | `"relu"` | FB default | — |
| `backward_hidden_dimension` | `256` | FB default / Paper Table 6 | `256`（Table 6） |
| `backward_hidden_layers` | `3` | FB default / Paper Table 6 | `3`（Table 6） |
| `backward_activation` | `"relu"` | FB default | — |
| `actor_hidden_dimension` | `1024` | FB default / Paper Table 6 | `1024`（Table 6） |
| `actor_hidden_layers` | `2` | FB default | 含前處理器合計深 `4`（Table 6） |
| `actor_activation` | `"relu"` | FB default | — |
| `seed` | `42` | FB default | — |
| `critic_learning_rate` | `0.0001` | FB default / Paper Table 6 | `1e-4`（Table 6） |
| `entropy_critic_learning_rate` | `0.0001` | Paper App. E / Table 6 | `1e-4`（Table 6） |
| `actor_learning_rate` | `0.0001` | FB default / Paper Table 6 | `1e-4`（Table 6） |
| `learning_steps` | `1000000` | FB default | `3000000`（App. E.2） |
| `learning_rate_coefficient` | `1` | FB default | `1` |
| `orthonormalisation_coefficient` | `1` | FB default / Paper Table 6 | `1.0`（Table 6） |
| `z_mix_ratio` | `0.5` | FB default / Paper Table 6 | `0.5`（Table 6） |
| `gaussian_actor` | `true` | Paper App. E | squashed Gaussian（App. E） |
| `std_dev_clip` | `0.3` | FB default | — |
| `std_dev_schedule` | `"0.2"` | FB default | — |
| `std_dev_eval` | `0.05` | FB default | — |
| `tau` | `0.01` | FB default / Paper Table 6 | `0.01`（Table 6） |
| `q_aggregation` | `"mean"` | Paper Table 6 | `mean`（Table 6） |
| `eval_z_norm` | `1.0` | Paper Sec. 4.3 / Fig. 5 | — |
| `z_radius_dist` | `"uniform_volume"` | Paper Sec. 4.3 | `uniform_volume`（Sec. 4.3） |

## 驗證

```bash
uv run ruff check
PYTHONPATH=. uv run python -m unittest discover -s tests
```
