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

## 彙整結果與重現

從 `data/fb_train/*.csv` 與 `data/inputs/<domain>/<algo>/ft<seed>/{table6,baseline_table6}.csv` 重新計算第一階段與階段 1.5 的所有報告表格與數字：

```bash
PYTHONPATH=.:tasks/T6.5-more-env uv run python -m analyze.summarize
```

產出：
- `tasks/T6.5-more-env/data/summary_stage1.csv` 與 `summary_stage1.md`
- `tasks/T6.5-more-env/data/summary_stage1_seeds.csv` 與 `summary_stage1_seeds.md`
- `tasks/T6.5-more-env/data/summary_stage15.csv` 與 `summary_stage15.md`
- `tasks/T6.5-more-env/data/summary_maze_baselines.csv` 與 `summary_maze_baselines.md`

## 測試

```bash
PYTHONPATH=.:tasks/T6.5-more-env MUJOCO_GL=egl \
  uv run python -m unittest discover -s tasks/T6.5-more-env/tests -t tasks/T6.5-more-env
```
