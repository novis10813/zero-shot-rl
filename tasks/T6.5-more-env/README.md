# T6.5-more-env

將 CEM、CMA-ES、LoLA 潛向量適應推廣至 `quadruped` 與 `point_mass_maze`。設計與預期結果見 `REPORT.md`。

## 資料集位置（`idlab1`）

- Quadruped RND-100k：`$HOME/zsrl-datasets/quadruped/rnd/dataset.npz`
- Point Mass Maze RND-100k：`$HOME/zsrl-datasets/point_mass_maze/rnd/dataset.npz`

## 第一階段：FB 預訓練

於 `idlab1` 以 `lab sweep` 提交 5 個 seed（`0..4`），每 20k learning steps 評估並儲存 checkpoint（共 1M learning steps）：

```bash
lab sweep tasks/T6.5-more-env/configs/train_fb_quadruped.yaml
lab sweep tasks/T6.5-more-env/configs/train_fb_point_mass_maze.yaml
```

## Checkpoint 挑選流程（比照 T4.1.3.1）

從各 seed 的訓練 log 萃取評估分數後，以 `analyze.summarize`（內部呼叫 `analysis.table6_aggregate.aggregate`）選出 5-seed 全任務 IQM 最高的步數，再於該步挑選四任務 IQM 最高的 seed 作為凍結 FB backbone：

```bash
uv run python tasks/T04-mcfb-pessimism/extract_eval.py <job output.log> \
  tasks/T6.5-more-env/data/fb_train/eval_fb_<domain>_s<seed>.csv

PYTHONPATH=.:tasks/T6.5-more-env uv run python -m analyze.summarize
```

### 選出的第一階段凍結 FB Backbone

- `quadruped`：seed 3、step `220000`（5-seed 全任務 IQM 509.7；seed 3 IQM 722.7）
  - Repo 相對路徑：`artifacts/T6.5-more-env/quadruped_s3_220000.pt`
  - `idlab1` staging 路徑：`$HOME/zsrl-artifacts/T6.5-more-env/quadruped_s3_220000.pt`
- `point_mass_maze`：seed 2、step `840000`（5-seed 全任務 IQM 152.3；seed 2 IQM 240.8）
  - Repo 相對路徑：`artifacts/T6.5-more-env/point_mass_maze_s2_840000.pt`
  - `idlab1` staging 路徑：`$HOME/zsrl-artifacts/T6.5-more-env/point_mass_maze_s2_840000.pt`

## 階段 1.5：Clean 環境 $z$ 搜尋（CMA-ES / CEM / LoLA）

於 `idlab1` 以 `lab sweep` 提交 10 個微調 seeds（`1000..1090`，間距 10），在無動力學偏移的 clean 環境下優化 $z \in \mathbb{R}^{50}$（800k 環境步數，每 40k 步於 20 個評估環境評估）。其中 LoLA 於 GPU（`gpu_indices: [0]`）執行，CEM 與 CMA-ES 於 CPU（`gpus: 0`、`--device cpu`）執行：

```bash
# Quadruped (CEM/CMA-ES: CPU; LoLA: GPU 0, vram: 28G)
lab sweep tasks/T6.5-more-env/configs/sweep_cmaes_z_quadruped_clean.yaml
lab sweep tasks/T6.5-more-env/configs/sweep_cem_z_quadruped_clean.yaml
lab sweep tasks/T6.5-more-env/configs/sweep_lola_z_quadruped_clean.yaml

# Point Mass Maze (CEM/CMA-ES: CPU; LoLA: GPU 0, vram: 12G)
lab sweep tasks/T6.5-more-env/configs/sweep_cmaes_z_point_mass_maze_clean.yaml
lab sweep tasks/T6.5-more-env/configs/sweep_cem_z_point_mass_maze_clean.yaml
lab sweep tasks/T6.5-more-env/configs/sweep_lola_z_point_mass_maze_clean.yaml
```

## ReLA（Stage 1.5）

於 clean 環境以 ReLA（`algo: rela`、`param: z`、`idlab1` GPU 0）搜尋自由潛向量 $z$，設定同 T6.2 `rela_z.yaml`（10 seeds `1000..1090`）：

```bash
lab sweep tasks/T6.5-more-env/configs/sweep_rela_z_quadruped_clean.yaml
lab sweep tasks/T6.5-more-env/configs/sweep_rela_z_point_mass_maze_clean.yaml
```

### DiCOS Slurm 執行（`anfis_z`：ReLA maze 與 OpTI-BFM）

使用共用 array 腳本 `tasks/T6.5-more-env/dicos/run_anfis_z_dicos.sh`（依 GPU compute capability 自動選 `zsrl-env-cu126.tar` 或 `zsrl-env-cu128.tar`，CPU 節點使用 `zsrl-env-cu128.tar` 與 `MUJOCO_GL=disabled`）。於 `$BASE/zsrl-t65`（含 `code/` 與 `logs/`）提交：

```bash
# 1. CPU 煙霧測試（OpTI-BFM quadruped + point_mass_maze）
sbatch code/tasks/T6.5-more-env/dicos/smoke_cpu.sbatch

# 2. ReLA point_mass_maze（GPU，10 tasks）
sbatch --job-name=t65_rela_maze --partition=v100-al9,a100-al9,b6000-al9 \
  --cpus-per-task=4 --mem=32G --gres=gpu:1 --time=2-00:00:00 --array=0-9 \
  --export=ALL,TASKS=code/tasks/T6.5-more-env/dicos/tasks_rela_maze.tsv \
  code/tasks/T6.5-more-env/dicos/run_anfis_z_dicos.sh

# 3. OpTI-BFM + TS（CPU，60 tasks；<= 7.9G/CPU）
sbatch --job-name=t65_optibfm \
  --partition=edr2-al9_moderate_serial,intel-g4-al9_moderate_serial,edr1-al9_moderate_serial \
  --cpus-per-task=4 --mem=30G --time=2-00:00:00 --array=0-59 \
  --export=ALL,TASKS=code/tasks/T6.5-more-env/dicos/tasks_optibfm.tsv \
  code/tasks/T6.5-more-env/dicos/run_anfis_z_dicos.sh
```

## 彙整結果與重現

從 `data/fb_train/*.csv`、`data/softfb_train/*.csv`、`data/t62_walker_ood_z_ref.csv`、`data/t62_walker_ood_z_seeds.csv` 與 `data/inputs/<domain>/<algo>/...` 重新計算所有報告表格與數字：

```bash
PYTHONPATH=.:tasks/T6.5-more-env uv run python -m analyze.summarize
```

產出：
- `tasks/T6.5-more-env/data/summary_v4.csv` 與 `summary_v4.md`
- `tasks/T6.5-more-env/data/summary_v3_main.csv` 與 `summary_v3_main.md`
- `tasks/T6.5-more-env/data/summary_v3_in_progress.csv` 與 `summary_v3_in_progress.md`
- `tasks/T6.5-more-env/data/summary_v3_zr_candidates.csv`
- `tasks/T6.5-more-env/data/summary_v2_main.csv` 與 `summary_v2_main.md`
- `tasks/T6.5-more-env/data/summary_v2_in_progress.csv` 與 `summary_v2_in_progress.md`
- `tasks/T6.5-more-env/data/summary_clean.csv` 與 `summary_clean.md`
- `tasks/T6.5-more-env/data/summary_ood.csv` 與 `summary_ood.md`
- `tasks/T6.5-more-env/data/summary_stage1.csv` 與 `summary_stage1.md`
- `tasks/T6.5-more-env/data/summary_stage1_seeds.csv` 與 `summary_stage1_seeds.md`
- `tasks/T6.5-more-env/data/summary_stage15.csv` 與 `summary_stage15.md`
- `tasks/T6.5-more-env/data/summary_maze_baselines.csv` 與 `summary_maze_baselines.md`
- `tasks/T6.5-more-env/data/summary_walker_bls.csv` 與 `summary_walker_bls.md`
- `tasks/T6.5-more-env/data/summary_walker_bls_trace.csv` 與 `summary_walker_bls_trace.md`
- `tasks/T6.5-more-env/data/summary_bls_ext.csv` 與 `summary_bls_ext.md`
- `tasks/T6.5-more-env/data/summary_bls_vs_zsearch.csv` 與 `summary_bls_vs_zsearch.md`

## 測試

```bash
PYTHONPATH=.:tasks/T6.5-more-env MUJOCO_GL=egl \
  uv run python -m unittest discover -s tasks/T6.5-more-env/tests -t tasks/T6.5-more-env
```

## BLS（T6.5.1 開發）

實作 BLS（Tu et al., *Task Inference Beyond Least Squares in Behavioral Foundation Models*, arXiv:2610.05350）作為凍結 FB checkpoint 的離線任務推論方法，支援 `walker`、`quadruped` 與 `point_mass_maze`。

### 程式模組

- `zero_shot_rl/latent/bls.py`：純 PyTorch 實作 `bls_infer_z`，給定參考特徵 $\phi = B(s')$、獎勵 $r$ 與錨點向量 $z_{\text{anchor}}$，優化軟邊界對比損失與信賴域損失，回傳 `BLSResult(z, lam, cos, degenerate_rewards, target_unreachable, not_converged, num_g, num_n)`。
- `zero_shot_rl/eval/bls_z.py`：入口模組，載入凍結 FB checkpoint 與 ExORL 資料集，以與 `zero_shot_rl.finetune.anfis_z.collect_reference_set` 相同的設定採樣推論樣本，逐任務計算錨點（`z_r` 或 `z_goal`）與 `z_BLS`，並以 `evaluate_zs` 評估兩者，輸出評估 CSV（`eval_episodes.csv`）、逐任務摘要 CSV（`task_summary.csv`）與潛向量 `.npz`（`bls_latents.npz`）。
- `tests/test_bls.py`：純 CPU 單元測試，涵蓋範數、大 $\lambda$ 收斂、合成排序改善、$\lambda$ 二分搜尋、`g_mode`、稀疏/全等獎勵防護以及入口模組 CLI/輸出寫入。

### 執行指令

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

#### 最佳化軌跡追蹤與快照評估（選用參數，預設關閉）

- `--trace_every N`（預設 `0` 關閉）：於 step `0`、每 `N` 步及最後一步記錄最佳化指標與快照，輸出 `bls_trace.csv`、`bls_bisect.csv` 與 `bls_snapshots.npz`。
- `--heldout_ref_seed SEED`（預設 `None` 關閉）：以獨立隨機種子另抽一批相同大小的參考樣本（隔離全域 RNG 狀態，不影響主樣本或評估），於 `bls_trace.csv` 額外記錄 `heldout_score_gap` 與 `heldout_auc_gn`。
- `--eval_snapshots`（預設關閉，須搭配 `--trace_every > 0`）：以相同的評估種子（`--eval_seed_start`、`--eval_episodes`）在環境中滾動評估每個追蹤快照 `z`，輸出 `snapshot_eval.csv`。

以追蹤模式重現 clean Walker 實驗（每 50 步記錄軌跡、held-out 種子 `43` 並評估快照）：

```bash
PYTHONPATH=. MUJOCO_GL=egl uv run python -m zero_shot_rl.eval.bls_z \
  --domain walker \
  --checkpoint artifacts/T4.1.3.1-residual-soft-q/zero-shot-rl-297/660000.pt \
  --dataset_path datasets/walker/rnd/dataset.npz \
  --out_dir out/bls_walker_trace \
  --trace_every 50 \
  --heldout_ref_seed 43 \
  --eval_snapshots \
  --device cpu
```

### 實作選擇紀錄

1. **高獎勵集合 $G$ 劃分與邊界平手／稀疏獎勵防護（`zero_shot_rl/latent/bls.py`）**：
   - `g_mode="top_frac"` 以第 $k$ 大獎勵值作為確定性門檻 `r >= kth_val`（$k = \max(1, \min(N-1, \text{round}(\text{top\_frac} \cdot N)))$），避免邊界平手時隨意截斷（因此當邊界存在大量平手樣本時，$|G|$ 可能大於 $k$），並同時施加 `r > min(r)` 過濾；此過濾在 dense 與 sparse 設定下皆生效，因此若超過 $1 - \text{top\_frac}$ 的樣本同為 $\min(r)$，$|G|$ 會小於 `top_frac` 比例，但可確保基線/零獎勵樣本不會混入 $G$。
   - `g_mode="max"` 為精確相等 `r == max(r)`（且 `r > min(r)`）。在 `point_mass_maze` 上，獎勵為連續值 `near_target * small_control`，`r == max(r)` 可能僅選出 1 筆樣本（$|G|=1$）；使用任何 `point_mass_maze`（特別是 `g_mode="max"`）結果前，務必先檢查 `task_summary.csv` 或 `.npz` 中的 `num_g`。
   - 若所有獎勵相等（無 `r > min(r)`）、$N$ 為空或 $\|z_{\text{anchor}}\|_2 \le \varepsilon$，直接回傳未改動的錨點並標記 `degenerate_rewards=True`，依慣例回報 `lam=0.0`（當 `lam` 為 `None` 時）與 `cos=1.0`，避免產生 `-inf` 或 `NaN`。
2. **錨點選擇（與論文差異）**：原論文（arXiv:2610.05350）以最小平方法（OLS）解作為錨點；本實作依任務規格改以凍結 FB 的 $z_r = \sqrt{d}\cdot\text{normalize}(\mathbb{E}[r(s)B(s)])$（或 `point_mass_maze` 的 $z_{\text{goal}}$）作為錨點與初始化。
3. **特徵正規化與數值保護**：依論文 Appendix B 固定 $\sigma = \text{std}(\phi u_{\text{anchor}})$（使用 `unbiased=False` 並加上 `clamp_min(1e-8)` 防止除以零）；$\lambda$ 二分搜尋於 `log10(lam)` 區間 `[-4, 6]` 內進行（預設 `bisect_iters=20`、`cos_tol=1e-3`）。若端點即無法包夾 `target_cos`，回傳最接近端點並標記 `target_unreachable=True`；若二分搜尋結束後 `|cos - target_cos| > cos_tol`，則標記 `not_converged=True`。
4. **重用參考資料集與評估流程（`zero_shot_rl/eval/bls_z.py`）**：直接呼叫 `zero_shot_rl.finetune.anfis_z.collect_reference_set`（預設 `dataset_transitions=100000`、`z_inference_steps=10000`、`seed=42`、`discount=0.98`）與 `weighted_z` 取得與 `anfis_z.py` 一致的 $z_r$；評估直接呼叫 `zero_shot_rl.finetune.anfis_updaters.evaluate_zs`（預設 20 個環境、`eval_seed_start=5` 即 seeds `5..24`）。
5. **`z_goal` 計算方式與 `point_mass_maze` 旗標檢查**：依 `agents/workspaces.py` 與 `custom_dmc_tasks.point_mass_maze.GOALS` 取得任務目標狀態 $g$，並透過 `agent.FB.backward_representation` 計算 $\sqrt{d} \cdot \text{normalize}(B(g))$；若非 `point_mass_maze` 領域指定 `--anchor z_goal` 則顯式報錯。在 `point_mass_maze` RND 資料集上，10,000 筆樣本可能完全沒有正獎勵（此時 $z_r = 0$、`degenerate_rewards=True`），分析前須檢查 `task_summary.csv` 中的旗標，且當 $z_r$ 為零時 `--anchor z_goal` 是該領域唯一有意義的錨點設定。
6. **輸出格式與防覆寫**：透過 `zero_shot_rl.provenance.no_clobber` 寫入 `<out_dir>/eval_episodes.csv`（欄位：`task, method, episode_seed, return`）、`<out_dir>/task_summary.csv`（欄位：`task, anchor, lam, cos, num_g, num_n, degenerate_rewards, target_unreachable, not_converged`）與 `<out_dir>/bls_latents.npz`（各任務的 `z_anchor`、`z_bls`、`lam`、`cos` 及狀態旗標），確保不會靜默覆寫既有結果並供下游分析排除退化或未收斂任務。

## Soft FB（T6.5.2 開發）

本任務實作 Soft FB（Bagatella et al., "Soft Forward-Backward Representations for Zero-shot Reinforcement Learning with General Utilities", arXiv:2602.06769）的隱式版本（Section 4, Eq. 4–10），註冊於 `zero_shot_rl/train/main_exorl.py` 的 `soft_fb` 演算法分支。

### 訓練指令格式

```bash
uv run python -m zero_shot_rl.train.main_exorl soft_fb <domain_name> rnd \
  --eval_tasks <task1> <task2> ... \
  --seed <seed> \
  --dataset_path <path/to/dataset.npz>
```

其中 `<domain_name>` 為 `walker`、`quadruped` 或 `point_mass_maze`（`point_mass_maze` 會比照 `fb` 自動套用 `discount=0.99` 與 `z_dimension=100`）。

### 預訓練 Sweep 與 Checkpoint 挑選（比照 T4.1.3.1）

於 `idlab1` 以 `lab sweep` 提交三個領域各 5 個 seed（`0..4`），每 20k learning steps 評估（10 rollouts/task）並儲存 checkpoint（共 1M steps）：

```bash
lab sweep tasks/T6.5-more-env/configs/train_soft_fb_walker.yaml
lab sweep tasks/T6.5-more-env/configs/train_soft_fb_quadruped.yaml
lab sweep tasks/T6.5-more-env/configs/train_soft_fb_point_mass_maze.yaml
```

完成後比照 T4.1.3.1 從各 job log 萃取評估分數，並以 `analysis.table6_aggregate` / `analyze/summarize.py` 第一階段選出 5-seed 全任務 IQM 最高的步數與該步 IQM 最高的 seed：

```bash
uv run python analysis/extract_eval.py <job output.log> \
  tasks/T6.5-more-env/data/soft_fb_train/eval_soft_fb_<domain>_s<seed>.csv

PYTHONPATH=. uv run python -m analysis.table6_aggregate \
  tasks/T6.5-more-env/data/soft_fb_train/eval_soft_fb_<domain>_s{0,1,2,3,4}.csv
# 或以 analyze/summarize.py 第一階段邏輯彙整選出最佳步數與 seed
```

### DiCOS Slurm 執行（V100 cu126 與 A100/B6000 cu128）

`uv.lock` 鎖定 `torch==2.7.1+cu128`（支援 `sm_75..sm_120`），不支援 V100（`sm_70`）。因此 V100 任務於執行期改用預先打包的同版本 `torch==2.7.1+cu126` 環境（`$BASE/zsrl-env-cu126.tar`），A100 / B6000 仍使用 `uv sync --frozen` 的 `cu128` 環境。

1. 從本機 repo 打包程式碼並寫入 `COMMIT` 檔送至 DiCOS（`BASE=/ceph/work/IDLAB/zhizhongz895253`）：

```bash
COMMIT=$(git rev-parse HEAD)
git archive --format=tar "$COMMIT" | ssh dicos "mkdir -p $BASE/zsrl-t65/code && tar -x -C $BASE/zsrl-t65/code && echo $COMMIT > $BASE/zsrl-t65/code/COMMIT"
```

2. 於 DiCOS 的 `$BASE/zsrl-t65` 先建置並煙霧測試 `cu126` 環境，再提交 15 個任務的 array job：

```bash
cd /ceph/work/IDLAB/zhizhongz895253/zsrl-t65
mkdir -p logs
sbatch code/tasks/T6.5-more-env/dicos/build_env_cu126_smoke.sbatch
# 確認 smoke job 成功後再送 15-task array（3 domains x 5 seeds）
sbatch code/tasks/T6.5-more-env/dicos/run_train_soft_fb_dicos.sh
```

3. 實驗完成後取回 log 與各任務 checkpoint（`runs/*/agents/soft_fb/saved_models/`）進行階段 1 挑選：

```bash
rsync -av dicos:/ceph/work/IDLAB/zhizhongz895253/zsrl-t65/logs/soft_fb_*.log ./logs_soft_fb/
rsync -av --include="*/" --include="agents/soft_fb/saved_models/**" --exclude="*" \
  dicos:/ceph/work/IDLAB/zhizhongz895253/zsrl-t65/runs/ ./runs_soft_fb/
```

### 實作選擇與限制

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

### 超參數設定對照表（`agents/soft_fb/config.yaml`）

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

### 驗證

```bash
uv run ruff check
PYTHONPATH=. uv run python -m unittest discover -s tests
```

## OpTI-BFM（T6.5.3 開發）

將 OpTI-BFM（`optibfm` / UCB 與 `optibfm_ts` / Thompson Sampling）整合為 `zero_shot_rl.finetune.anfis_z` 的線上 $z$-finetune 演算法，與 `cmaes` / `cem` / `lola` 共用相同的 800k 環境步數預算、每 40k 步於 20 個評估環境（seeds `5..24`）評估之協定，輸出完全相容的 `table6.csv`、`baseline_table6.csv`、`train.csv`、`eval_episodes.csv`、`config_resolved.yaml` 與 `models/<task>_{best,final}.pt`。

### 設定鍵與預設值

- `algo`：`optibfm`（UCB）或 `optibfm_ts`（Thompson Sampling），須搭配 `param: z`。
- `optibfm` / `optibfm_ts` 區塊：
  - `init`：`"prior"`（預設；依原論文從零先驗 $\eta_0 = 0$ 開始）或 `"z_r"`（以離線 $z_r$ 初始化先驗平均 $\mu_0 = z_r / \sqrt{d} = \text{normalize}(z_r)$，令 $\eta_0 = \lambda \mu_0$）。
  - `beta`（僅 `optibfm`）：`0.001`（T4.1 調參結果）。
  - `lam`：`1.0`（先驗精確度 $\lambda I$）。
  - `sigma`：`optibfm` 為 `1.0`；`optibfm_ts` 為 `0.1`（T4.1 調參結果）。
  - `candidates`（僅 `optibfm`）：`128`（每步從半徑 $2\beta$ 的信賴橢球抽樣之候選數）。
  - `episode_steps`：`1000`（每條線上訓練 episode 的步數，結束後 reset）。
  - `train_seed_offset`：`10000`（設定檔覆寫為 `100000` / `{ft_seed}00`），訓練環境種子為 `seed + train_seed_offset`。
  - `seed`：`0`（設定檔覆寫為 `1000`..`1090`），依 `task_index * 100` 遞增。

### 執行指令

單一 seed（各領域代表指令）：

```bash
# Walker
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. MUJOCO_GL=disabled uv run python -m zero_shot_rl.finetune.anfis_z \
  --config tasks/T6.5-more-env/configs/optibfm_z_walker.yaml \
  --checkpoint $HOME/zsrl-artifacts/T4.1.3.1-residual-soft-q/zero-shot-rl-297/660000.pt \
  --dataset_path $HOME/zsrl-datasets/walker/rnd/dataset.npz \
  --seed 1000 --train_seed_offset 100000 \
  --out_dir out/optibfm_z_walker_clean_ft1000 --device cpu

# Quadruped
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. MUJOCO_GL=disabled uv run python -m zero_shot_rl.finetune.anfis_z \
  --config tasks/T6.5-more-env/configs/optibfm_z_quadruped.yaml \
  --checkpoint $HOME/zsrl-artifacts/T6.5-more-env/quadruped_s3_220000.pt \
  --dataset_path $HOME/zsrl-datasets/quadruped/rnd/dataset.npz \
  --seed 1000 --train_seed_offset 100000 \
  --out_dir out/optibfm_z_quadruped_clean_ft1000 --device cpu

# Point Mass Maze
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. MUJOCO_GL=disabled uv run python -m zero_shot_rl.finetune.anfis_z \
  --config tasks/T6.5-more-env/configs/optibfm_z_point_mass_maze.yaml \
  --checkpoint $HOME/zsrl-artifacts/T6.5-more-env/point_mass_maze_s2_840000.pt \
  --dataset_path $HOME/zsrl-datasets/point_mass_maze/rnd/dataset.npz \
  --seed 1000 --train_seed_offset 100000 \
  --out_dir out/optibfm_z_point_mass_maze_clean_ft1000 --device cpu
```

`optibfm_ts` 將 `--config` 改為 `optibfm_ts_z_<domain>.yaml`；10-seed sweep 則使用對應的 `tasks/T6.5-more-env/configs/sweep_{optibfm,optibfm_ts}_z_<domain>_clean.yaml`。

### 實作選擇紀錄

1. **移除 `zero_shot_rl/online/fb.py` 對 `walker.py` 的依賴**：將確定性 actor-mean 策略（`agent.actor(obs, z, 0.2, sample=False).clamp(-1, 1)`）內聯為 `deterministic_policy`，使 `FBModel` 直接適用 `walker`、`quadruped` 與 `point_mass_maze`，並依 checkpoint 的 `B(s)` 輸出維度自動決定 $d$（`walker`/`quadruped` 為 `50`，`point_mass_maze` 為 `100`）與 $\sqrt{d}$ 球面投影。
2. **`Cov(B)` 與線下基準共用 `reference` 流程**：`FBModel` 所需之 $\mathrm{Cov}_{\mathcal D}(B)^{-1}$ 由 `reference.dataset_transitions`（預設 100k 筆 `next_observations`）計算，每個 run 僅計算一次並跨任務共用；`baseline_table6.csv` 與 `step=0` 維持評估 `zero-shot z_r`，與 `cmaes` / `cem` / `lola` 一致。
3. **`optibfm.init: z_r` 的 $w$-空間映射**：$\mathbb{E}[r(s)B(s)]$ 與 $z_r$ 同向（僅差正純量尺度），因此將離線 $z_r$ 單位化為 $\mu_0 = z_r / \sqrt{d} = \text{normalize}(z_r)$，設 $\eta_0 = \lambda \mu_0$，使第 0 步後驗平均即對應 $z_r$ 且範數固定為 $1$（不隨 $d=50, 100$ 放大）。
4. **單一訓練環境與 milestone 同步**：依論文與 T4.1 設定，每個任務於單一訓練環境（種子 `seed + train_seed_offset`）每 1000 步 reset 並逐 step 選取 $w$ 與更新 belief；僅在跨越 `eval_every_env_steps` milestone（與 episode 結尾）時將後驗平均 $\hat z$ 投影至 $\sqrt{d}\,\hat z / \|\hat z\|$ 寫入 `DirectZLatent` 並執行確定性評估（若 $\|\hat z\| \le 10^{-8}$ 則保留目前 `DirectZLatent`）。
5. **計算成本（CPU 微基準）**：以 512 寬假 FB 網路（`d=50`）於 CPU 量測，UCB-128 約為 `4.88 ms/env_step`（比批次評估的 `cmaes` 約 `0.020 ms/env_step` 慢約 `245x`），因每步須對 128 個候選 $w$ 呼叫 `actor` 與雙頭 `forward_representation` 並做 Cholesky 分解。


## Walker OOD 延伸與第二階段偏移校準（後來補充）

### 程式變更

- `zero_shot_rl/env/dynamics.py`：`ShiftedEnv`（原 `ShiftedWalkerEnv`）與 `make_shifted_domain_env` 支援 `walker`、`quadruped`（`jump` env）與 `point_mass_maze`（`reach_*` env）。YAML 格式與既有欄位不變，新增欄位 `actuator_gain`（純量、長度 `model.nu` 的 list 或 `{actuator 名稱: 純量}`，把 XML 的 `gainprm[0]`、`biasprm[1]`、`biasprm[2]` 乘上倍率 $k$；position servo 的目標不變、剛性 ×$k$，無 bias 的 motor 則與 gear 一樣縮放力量）。list 長度與元素名稱取自各 domain 編譯後的 MuJoCo model。`make_domain_env(domain, seed, dynamics=...)` 與 `anfis_z --dynamics` 接受這三個 domain；`dynamics=None` 時仍走原本的 `cdmc.make` 路徑。
- `point_mass_maze` 的評估對四個任務都使用 `reach_bottom_left` env（四個 XML 只差不碰撞的 `target` geom，reward 由 `reward_fn(env.physics)` 計算），所以 dynamics 對四個任務都生效。
- `point_mass_maze` 每個 control step 只有 1 個 physics step，event 的效果比 walker、quadruped 晚 1 個 control step 出現在 observation（`base` 偏移不受影響）。
- `zero_shot_rl/eval/bls_z.py --dynamics <yaml>`：只有評估 rollout 使用偏移環境，BLS 推論不變；路徑記錄在 `bls_latents.npz` 的 `dynamics`。
- `bls_z` 與 `anfis_z` 一樣，在載入任何資料前檢查 `--dynamics` 的 domain。
- 測試：`tests/test_dynamics_domains.py`、`tests/test_bls.py`（`TestBLSDynamicsFlag`）、`tests/test_optibfm_anfis_z.py`（`test_dynamics_reaches_training_and_eval_envs`）。

### 編譯後 model 的名稱（寫 dynamics YAML 用）

- `quadruped`：geom `floor`、`eye_r`、`eye_l`、`torso`、`{thigh,shin,foot,toe}_{front_left,front_right,back_right,back_left}`，滑動摩擦 `toe_*` 1.5、其他 1.0，全部 geom 都可與 `floor` 碰撞；actuator `{yaw,lift,extend}_<leg>`，gear 皆 1.0，皆為 position servo（`gainprm` 1000、`biasprm` 0 -1000 0，縮小致動器用 `actuator_gain`，不要用 gear）；joint `root`（free，6 dofs，damping 0）與 `{yaw,pitch,knee,ankle}_<leg>`（damping 30）；body `torso` 67.858、`hip_<leg>` 4.285、`knee_<leg>` 2.922、`ankle_<leg>` 1.536、`toe_<leg>` 1.072。
- `point_mass_maze`：geom `ground`、`wall_x`、`wall_y`、`wall_neg_x`、`wall_neg_y`、`maze_y`、`maze_x`、`target`（不碰撞）、`pointmass`，摩擦皆 1.0；actuator `t1`、`t2`，gear 0.1；joint `root_x`、`root_y`（slide，damping 1）；body `pointmass` 0.3。

### Walker OOD：OpTI-BFM UCB（`idlab1` GPU0，10 seeds）

偏移 YAML 直接引用既有檔案：`friction_mild` 與 `actuator_mild` 在 `tasks/T3.2-ood-robustness/configs/`，`friction_high_mild` 在 `tasks/T4.1.2-dynamic-shift-detection/configs/`。`vram` 待 pilot 後填入 sweep 檔。

```bash
lab sweep tasks/T6.5-more-env/configs/sweep_optibfm_z_walker_friction_mild.yaml
lab sweep tasks/T6.5-more-env/configs/sweep_optibfm_z_walker_friction_high_mild.yaml
lab sweep tasks/T6.5-more-env/configs/sweep_optibfm_z_walker_actuator_mild.yaml
```

### Walker OOD：BLS（`idlab1` GPU0，每個偏移 1 次，與 clean Walker 相同預設設定）

```bash
for s in tasks/T3.2-ood-robustness/configs/friction_mild.yaml \
         tasks/T4.1.2-dynamic-shift-detection/configs/friction_high_mild.yaml \
         tasks/T3.2-ood-robustness/configs/actuator_mild.yaml; do
  n=$(basename "$s" .yaml)
  lab run --on idlab1 --gpu-indices 0 -- "PYTHONPATH=. MUJOCO_GL=egl uv run python -m zero_shot_rl.eval.bls_z --domain walker --checkpoint \$HOME/zsrl-artifacts/T4.1.3.1-residual-soft-q/zero-shot-rl-297/660000.pt --dataset_path \$HOME/zsrl-datasets/walker/rnd/dataset.npz --dynamics $s --out_dir out/bls_walker_$n --device cuda"
done
```

### 第二階段偏移校準（Frozen FB，不微調，`idlab1` GPU0）

候選 YAML 在 `configs/ood/`：`quadruped_friction_x{0.5,0.25,0.1,0.05,0.02,2,3,5,10}.yaml`、`quadruped_actuator_x{0.9,0.76,0.6}.yaml`（`actuator_gain`）、`point_mass_maze_mass_x{2,3,5,10,20,50}.yaml`、`point_mass_maze_actuator_x{0.5,0.3,0.2}.yaml`（`t1`、`t2` 的 `actuator_gain`）。第一次校準後加入的候選可用 glob 只跑新檔，nominal 已存在會被跳過，例如 `run_calibration.sh quadruped 'friction_x0.0*'`。`run_calibration.sh` 依序評估 nominal 與每個候選：$z_r$ 用 `anfis_z --eval_zr_only`（`configs/zr_eval_<domain>.yaml`，輸出 `out/calib_<domain>/<shift>/zr/table6.csv`）；`point_mass_maze` 另以 `bls_z --anchor z_goal` 評估 $z_{\text{goal}}$（使用 `out/calib_point_mass_maze/<shift>/zgoal/eval_episodes.csv` 中 `method=z_goal` 的列）。下降比例以同次執行的 `nominal`（`out/calib_<domain>/nominal/`）為基準計算，`point_mass_maze` 的 $z_r$（`reach_top_left`）與 $z_{\text{goal}}$（全任務）也一樣，不使用第一階段 log 的 `240.8`。`vram` 沿用 `configs/eval_softfb_zr.yaml` 的同一評估路徑。

```bash
lab run --on idlab1 --gpu-indices 0 --vram 28G -- bash tasks/T6.5-more-env/run_calibration.sh quadruped
lab run --on idlab1 --gpu-indices 0 --vram 12G -- bash tasks/T6.5-more-env/run_calibration.sh point_mass_maze
```

在 CPU 上執行時以環境變數 `DEVICE` 指定 torch device（預設 `cuda`），`DEVICE=cpu` 時同時設定 `MUJOCO_GL=disabled`：`DEVICE=cpu bash tasks/T6.5-more-env/run_calibration.sh <domain> [glob]`。

第 2 個參數可選，為候選名稱的 shell glob（預設 `*`），只評估 nominal 與 `configs/ood/<domain>_<glob>.yaml`，例如 `bash tasks/T6.5-more-env/run_calibration.sh quadruped 'friction_*'`。若 `out/calib_<domain>/nominal/zr/table6.csv` 已存在則跳過 nominal，其他偏移仍拒絕覆寫。

### 測試

```bash
PYTHONPATH=. MUJOCO_GL=egl uv run python -m unittest tests.test_dynamics_domains tests.test_dynamics tests.test_bls
```
