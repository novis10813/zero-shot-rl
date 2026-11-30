# T6.5.1-bls

父任務：`T6.5-more-env`（分支自 `task/T6.5-more-env`）。

實作 BLS（Tu et al., *Task Inference Beyond Least Squares in Behavioral Foundation Models*, arXiv:2610.05350）作為凍結 FB checkpoint 的離線任務推論方法，支援 `walker`、`quadruped` 與 `point_mass_maze`。

## 程式模組

- `zero_shot_rl/latent/bls.py`：純 PyTorch 實作 `bls_infer_z`，給定參考特徵 $\phi = B(s')$、獎勵 $r$ 與錨點向量 $z_{\text{anchor}}$，優化軟邊界對比損失與信賴域損失，回傳 `BLSResult(z, lam, cos, degenerate_rewards, target_unreachable, num_g, num_n)`。
- `zero_shot_rl/eval/bls_z.py`：入口模組，載入凍結 FB checkpoint 與 ExORL 資料集，以與 `zero_shot_rl.finetune.anfis_z.collect_reference_set` 相同的設定採樣推論樣本，逐任務計算錨點（`z_r` 或 `z_goal`）與 `z_BLS`，並以 `evaluate_zs` 評估兩者，輸出評估 CSV 與潛向量 `.npz`。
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

1. **高獎勵集合 $G$ 劃分與稀疏獎勵防護（`zero_shot_rl/latent/bls.py`）**：`g_mode="top_frac"` 先以 `torch.topk` 選取前 `top_frac` 比例（至少 1 筆、至多 `N-1` 筆），再以 `r > min(r)` 過濾，確保稀疏獎勵下零獎勵樣本不會混入 $G$；`g_mode="max"` 取 `(r == max(r)) & (r > min(r))`。若所有獎勵相等（無 `r > min(r)`）或 $N$ 為空，直接回傳未改動的錨點並標記 `degenerate_rewards=True`，避免產生 `-inf` 或 `NaN`。
2. **特徵正規化與數值保護**：依論文 Appendix B 固定 $\sigma = \text{std}(\phi u_{\text{anchor}})$（使用 `unbiased=False` 並加上 `clamp_min(1e-8)` 防止除以零）；$\lambda$ 二分搜尋於 `log10(lam)` 區間 `[-4, 6]` 內進行（預設 `bisect_iters=20`、`cos_tol=1e-3`），若端點即無法包夾 `target_cos` 則回傳最接近端點並標記 `target_unreachable=True`。
3. **重用參考資料集與評估流程（`zero_shot_rl/eval/bls_z.py`）**：直接呼叫 `zero_shot_rl.finetune.anfis_z.collect_reference_set`（預設 `dataset_transitions=100000`、`z_inference_steps=10000`、`seed=42`、`discount=0.98`）與 `weighted_z` 取得與 `anfis_z.py` 一致的 $z_r$；評估直接呼叫 `zero_shot_rl.finetune.anfis_updaters.evaluate_zs`（預設 20 個環境、`eval_seed_start=5` 即 seeds `5..24`）。
4. **`z_goal` 計算方式**：依 `agents/workspaces.py` 與 `custom_dmc_tasks.point_mass_maze.GOALS` 取得任務目標狀態 $g$，並透過 `agent.FB.backward_representation` 計算 $\sqrt{d} \cdot \text{normalize}(B(g))$；若非 `point_mass_maze` 領域指定 `--anchor z_goal` 則顯式報錯。
5. **輸出格式與防覆寫**：透過 `zero_shot_rl.provenance.no_clobber` 寫入 `<out_dir>/eval_episodes.csv`（欄位：`task, method, episode_seed, return`）與 `<out_dir>/bls_latents.npz`（各任務的 `z_anchor`、`z_bls`、`lam`、`cos` 及狀態旗標），確保不會靜默覆寫既有結果。
