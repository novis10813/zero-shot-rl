# T6.5.1-bls

父任務：`T6.5-more-env`（分支自 `task/T6.5-more-env`）。

實作 BLS（Tu et al., *Task Inference Beyond Least Squares in Behavioral Foundation Models*, arXiv:2610.05350）作為凍結 FB checkpoint 的離線任務推論方法，支援 `walker`、`quadruped` 與 `point_mass_maze`。

## 程式模組

- `zero_shot_rl/latent/bls.py`：純 PyTorch 實作 `bls_infer_z`，給定參考特徵 $\phi = B(s')$、獎勵 $r$ 與錨點向量 $z_{\text{anchor}}$，優化軟邊界對比損失與信賴域損失，回傳 `BLSResult(z, lam, cos, degenerate_rewards, target_unreachable, not_converged, num_g, num_n)`。
- `zero_shot_rl/eval/bls_z.py`：入口模組，載入凍結 FB checkpoint 與 ExORL 資料集，以與 `zero_shot_rl.finetune.anfis_z.collect_reference_set` 相同的設定採樣推論樣本，逐任務計算錨點（`z_r` 或 `z_goal`）與 `z_BLS`，並以 `evaluate_zs` 評估兩者，輸出評估 CSV（`eval_episodes.csv`）、逐任務摘要 CSV（`task_summary.csv`）與潛向量 `.npz`（`bls_latents.npz`）。
- `tests/test_bls.py`：純 CPU 單元測試，涵蓋範數、大 $\lambda$ 收斂、合成排序改善、$\lambda$ 二分搜尋、`g_mode`、稀疏/全等獎勵防護以及入口模組 CLI/輸出寫入。

## 執行指令

從 repo 根目錄執行（以下以 `quadruped` 為例）：

```bash
PYTHONPATH=. MUJOCO_GL=egl uv run python -m zero_shot_rl.eval.bls_z \
  --domain quadruped \
  --checkpoint artifacts/T6.5-more-env/quadruped_s3_220000.pt \
  --dataset_path datasets/quadruped/rnd/dataset.npz \
  --out_dir out/bls_quadruped \
  --device cpu
```

於 `point_mass_maze` 使用 `z_goal` 錨點與 `g_mode=max`、固定 `lam=0.3`：

```bash
PYTHONPATH=. MUJOCO_GL=egl uv run python -m zero_shot_rl.eval.bls_z \
  --domain point_mass_maze \
  --anchor z_goal \
  --g_mode max \
  --lam 0.3 \
  --checkpoint artifacts/T6.5-more-env/point_mass_maze_s2_840000.pt \
  --dataset_path datasets/point_mass_maze/rnd/dataset.npz \
  --out_dir out/bls_point_mass_maze_zgoal \
  --device cpu
```

## 實作選擇紀錄

1. **高獎勵集合 $G$ 劃分與邊界平手／稀疏獎勵防護（`zero_shot_rl/latent/bls.py`）**：
   - `g_mode="top_frac"` 以第 $k$ 大獎勵值作為確定性門檻 `r >= kth_val`（$k = \max(1, \min(N-1, \text{round}(\text{top\_frac} \cdot N)))$），避免邊界平手時隨意截斷（因此當邊界存在大量平手樣本時，$|G|$ 可能大於 $k$），並同時施加 `r > min(r)` 過濾；此過濾在 dense 與 sparse 設定下皆生效，因此若超過 $1 - \text{top\_frac}$ 的樣本同為 $\min(r)$，$|G|$ 會小於 `top_frac` 比例，但可確保基線/零獎勵樣本不會混入 $G$。
   - `g_mode="max"` 為精確相等 `r == max(r)`（且 `r > min(r)`）。在 `point_mass_maze` 上，獎勵為連續值 `near_target * small_control`，`r == max(r)` 可能僅選出 1 筆樣本（$|G|=1$）；使用任何 `point_mass_maze`（特別是 `g_mode="max"`）結果前，務必先檢查 `task_summary.csv` 或 `.npz` 中的 `num_g`。
   - 若所有獎勵相等（無 `r > min(r)`）、$N$ 為空或 $\|z_{\text{anchor}}\|_2 \le \varepsilon$，直接回傳未改動的錨點並標記 `degenerate_rewards=True`，依慣例回報 `lam=0.0`（當 `lam` 為 `None` 時）與 `cos=1.0`，避免產生 `-inf` 或 `NaN`。
2. **錨點選擇（與論文差異）**：原論文（arXiv:2610.05350）以最小平方法（OLS）解作為錨點；本實作依任務規格改以凍結 FB 的 $z_r = \sqrt{d}\cdot\text{normalize}(\mathbb{E}[r(s)B(s)])$（或 `point_mass_maze` 的 $z_{\text{goal}}$）作為錨點與初始化。
3. **特徵正規化與數值保護**：依論文 Appendix B 固定 $\sigma = \text{std}(\phi u_{\text{anchor}})$（使用 `unbiased=False` 並加上 `clamp_min(1e-8)` 防止除以零）；$\lambda$ 二分搜尋於 `log10(lam)` 區間 `[-4, 6]` 內進行（預設 `bisect_iters=20`、`cos_tol=1e-3`）。若端點即無法包夾 `target_cos`，回傳最接近端點並標記 `target_unreachable=True`；若二分搜尋結束後 `|cos - target_cos| > cos_tol`，則標記 `not_converged=True`。
4. **重用參考資料集與評估流程（`zero_shot_rl/eval/bls_z.py`）**：直接呼叫 `zero_shot_rl.finetune.anfis_z.collect_reference_set`（預設 `dataset_transitions=100000`、`z_inference_steps=10000`、`seed=42`、`discount=0.98`）與 `weighted_z` 取得與 `anfis_z.py` 一致的 $z_r$；評估直接呼叫 `zero_shot_rl.finetune.anfis_updaters.evaluate_zs`（預設 20 個環境、`eval_seed_start=5` 即 seeds `5..24`）。
5. **`z_goal` 計算方式與 `point_mass_maze` 旗標檢查**：依 `agents/workspaces.py` 與 `custom_dmc_tasks.point_mass_maze.GOALS` 取得任務目標狀態 $g$，並透過 `agent.FB.backward_representation` 計算 $\sqrt{d} \cdot \text{normalize}(B(g))$；若非 `point_mass_maze` 領域指定 `--anchor z_goal` 則顯式報錯。在 `point_mass_maze` RND 資料集上，10,000 筆樣本可能完全沒有正獎勵（此時 $z_r = 0$、`degenerate_rewards=True`），分析前須檢查 `task_summary.csv` 中的旗標，且當 $z_r$ 為零時 `--anchor z_goal` 是該領域唯一有意義的錨點設定。
6. **輸出格式與防覆寫**：透過 `zero_shot_rl.provenance.no_clobber` 寫入 `<out_dir>/eval_episodes.csv`（欄位：`task, method, episode_seed, return`）、`<out_dir>/task_summary.csv`（欄位：`task, anchor, lam, cos, num_g, num_n, degenerate_rewards, target_unreachable, not_converged`）與 `<out_dir>/bls_latents.npz`（各任務的 `z_anchor`、`z_bls`、`lam`、`cos` 及狀態旗標），確保不會靜默覆寫既有結果並供下游分析排除退化或未收斂任務。
