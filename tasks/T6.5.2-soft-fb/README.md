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

## 實作選擇紀錄

1. **繼承 `FB` 類別介面（`agents/soft_fb/agent.py`）**：`SoftFB` 繼承 `FB` 並覆寫建構子（直接呼叫 `AbstractAgent.__init__` 以免配置未使用的 `FB` 網路），使 `OfflineRLWorkspace`、`zero_shot_rl/finetune/anfis_updaters.py` 的 `evaluate_zs` 及所有 `isinstance(agent, FB)` 檢查皆可無須修改即相容運作。
2. **訓練期 $z$ 取樣分布與混合方式（Section 4.3、Appendix E.1）** *[影響結果]*：論文寫到 $z \sim \mathcal{U}(\mathcal{Z})$ 取樣自單位球體積，但在高維（$d=50$ 或 $100$）若以體積均勻取樣 $r = U^{1/d}$，幾乎所有樣本半徑皆接近 $1$，網路無法學到低範數（高熵）區域。因此實作採用方向均勻（標準常態正規化）搭配半徑 $r \sim \text{Uniform}(0, 1)$，使 $\|z\| \in (0, 1)$ 均勻覆蓋所有熵權重 $(1 - \|z\|)$；`z_mix_ratio` 混入的 $B(s)$ 亦正規化後乘以 $r \sim \text{Uniform}(0, 1)$。
3. **測試期 $z$ 範數縮放（Section 4.3、Fig. 5）** *[影響結果]*：新增設定鍵 `eval_z_norm`（預設 `1.0`，對應論文 Fig. 5 / Table 4 線性任務表現最佳之確定性邊界）。`infer_z` 維持回傳本 repo 慣例的 $\sqrt{d}$ 正規化向量；`act`、`actor` 與 `predict_q` 收到 $\|z\| > 1 + 10^{-4}$ 的輸入（即 $\sqrt{d}$ 形式）時，會在內部將其縮放至 `eval_z_norm`。
4. **溫度定義（Eq. 6, 9–10）**：嚴格採用論文重參數化後的溫度 $(1 - \|z\|)$（以 `clamp(min=0.0)` 防護數值誤差），不額外引入固定熵係數。
5. **雙網路聚合方式（Section 4.3、Table 6）** *[影響結果]*：現有 `agents/fb/` 使用 `min`，但論文 Section 4.3 與 Table 6 明確指定 `Q-value aggregation: mean`。新增設定鍵 `q_aggregation`（預設 `"mean"`，亦支援 `"min"`），用於 $M$、$Q_R$ 與 $Q_{\mathcal{H}}$ 的雙網路聚合。
6. **隨機政策與對數機率數值穩定性（Section 4.3、Appendix E）**：沿用 `agents/fb/base.py` 的 `ActorModel(..., gaussian_actor=True)`（內部使用 `AbstractGaussianActor` 與 `SquashedNormal`，可學習對數標準差範圍 $[-5, 2]$）。呼叫 `action_dist.log_prob(a)` 前將動作夾限至 $[-1 + 10^{-6}, 1 - 10^{-6}]$ 以避免 `atanh(±1)` 產生 `NaN`。
7. **熵評論家 $Q_{\mathcal{H},\eta}$ 架構（Eq. 8、Appendix E）**：新增 `EntropyCritic`（`agents/soft_fb/models.py`），結構與 `ForwardRepresentation` 相同（`obs_action_preprocessor` + `obs_z_preprocessor` + 雙網路 MLP），僅將輸出維度改為 `1`，並配置同步 Polyak 更新（`tau: 0.01`）的目標網路與獨立 `Adam` 優化器（學習率鍵 `entropy_critic_learning_rate`，預設同 `critic_learning_rate: 0.0001`）。
8. **Backward 表徵正規化（Section 4.3、agents/fb）**：`BackwardRepresentation` 維持 `agents/fb/` 的 $\sqrt{d}$ 正規化輸出，以保持 `FB` 正交正規化損失（$B B^\top \approx I_d$）與 $F^\top B$ 數值尺度一致。
9. **超參數來源（`agents/soft_fb/config.yaml`）**：訓練／緩衝區／網路維度與學習率繼承自 `agents/fb/config.yaml`（其中 `batch_size: 512`、`learning_steps: 1000000`、`z_dimension: 50`、`tau: 0.01`、`z_mix_ratio: 0.5`、`orthonormalisation_coefficient: 1`、`critic_learning_rate: 0.0001`、`actor_learning_rate: 0.0001` 亦與論文 Table 6 一致或為 repo 既有設定）；`gaussian_actor: true`、`q_aggregation: "mean"`、`eval_z_norm: 1.0` 與 `entropy_critic_learning_rate: 0.0001` 為 Soft FB 依據論文新增或調整之設定鍵。

## 驗證

```bash
uv run ruff check
PYTHONPATH=. uv run python -m unittest discover -s tests
```
