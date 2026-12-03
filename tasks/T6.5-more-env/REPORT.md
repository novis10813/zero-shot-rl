# T6.5-more-env：將 CEM、CMA-ES、LoLA 潛向量適應推廣至 Quadruped 與 Point Mass Maze

## 背景

T6.2 已證明在 Walker 的 OOD 動力學偏移下，於 800,000 步預算內，CEM、CMA-ES 與 LoLA 能有效適應凍結的 FB 潛空間。然而這套方法與演算法排序是否能推廣至高自由度四足機器人（`quadruped`）與低維連續導航迷宮（`point_mass_maze`）仍未知。本任務檢驗 CEM、CMA-ES 與 LoLA 在此兩類環境 OOD 動力學偏移下的適應表現與趨勢一致性。

## 方法

- **第一階段（FB 預訓練與 checkpoint 挑選）**：在 ExORL `quadruped/rnd` 與 `point_mass_maze/rnd`（各 100k transitions）上以 `agents/fb/config.yaml` 預設超參數訓練 5 個 seeds（`0..4`），共 1,000,000 步，每 20,000 步評估並存檔。以 `analysis.table6_aggregate` 選出 5-seed 全任務 IQM 最高的步數，並取該步 IQM 最高的 seed 作為凍結 backbone。
- **階段 1.5（Clean 環境 $z$ 搜尋）**：在無動力學偏移的 clean 環境下，凍結第一階段選出的 backbone，以 zero-shot $z_r$ 為起點直接優化自由潛向量 $z \in \mathbb{R}^{50}$。依循 T6.2 協議：總預算 800,000 環境步數、每 40,000 步於 20 個評估環境（`seeds 5..24`）評估、10 個微調 seeds（`1000..1090`，間距 10），比較 `CMA-ES (full-cov)`、`CEM` 與 `LoLA`。
- **第二階段（多環境 OOD 動力學適應）**：將 OOD 動力學偏移泛化至 `quadruped` 與 `point_mass_maze`，在凍結 backbone 下比較三種演算法（具體偏移參數將於階段 1.5 完成後補入）。
- **BLS（後來補充，執行前定案）**：在 clean Walker 上凍結 Walker RND FB（T4.1.3.1 `zero-shot-rl-297/660000.pt`，與 T6、T6.1 的 ANFIS 相同 checkpoint），以 `zero_shot_rl.eval.bls_z` 用預設設定（G 為 reward 前 5%、$\lambda$ 二分搜尋至 cos 0.95、Adam lr 0.03 共 500 步、推論樣本 10,000 筆、`ref_seed 42`）由 $z_r$ 推得 $z_{\text{BLS}}$，於 20 個評估環境（`seeds 5..24`）評估，與 ANFIS 及 $z$ 搜尋各方法最終選出的結果比較。BLS 只跑 1 次（唯一隨機來源為 `ref_seed`）。
- **ReLA（後來補充，執行前定案）**：階段 1.5 加入 `ReLA`（Sikchi et al., 2025, Alg. 1，`algo: rela`，$z$ 直接參數化），超參數沿用 T6.2 Walker 的 `rela_z.yaml`，只改 `anfis.domain`（與 `LoLA` 移植方式相同）。協議與其他 $z$ 搜尋相同：800,000 env steps、每 40,000 步於 `seeds 5..24` 評估、10 個微調 seeds（`1000..1090`），於 `idlab1` GPU0 執行（與 `LoLA` 同裝置）。
- **ReLA-warm start（後來補充，執行前定案）**：論文主設定 ReLA（`warmup_steps 256` ≈ 無暖機、`utd 4`）在 `quadruped` 首次更新後即明顯掉分，且於 2/2 個已跑完的種子（`ft1000`、`ft1030`）皆未恢復；該論文對每個 BFM 跨所有環境僅報告單一設定及超參數搜尋範圍。本試跑採用論文之 ReLA-warm-start 變體，僅將 `warmup_steps` 調整為 `5000`、`utd` 調整為 `1`（兩者皆位於論文 Appendix C.4 搜尋範圍內），僅跑 `quadruped`、微調 seeds `1000` 與 `1030`（與已完成之主設定相同種子，以便成對比較），其餘協定完全相同（800,000 env steps、每 40,000 步於 `seeds 5..24` 評估、`idlab1` GPU0）。
- **BLS 延伸至 quadruped 與 point_mass_maze（後來補充，執行前定案）**：以與 Walker 相同的 `bls_z` 預設設定（G 為 reward 前 5%、$\lambda$ 二分搜尋至 cos 0.95、Adam lr 0.03 共 500 步、推論樣本 10,000 筆、`ref_seed 42`），凍結第一階段選出的 `quadruped_s3_220000.pt` 與 `point_mass_maze_s2_840000.pt`，於 20 個評估環境（`seeds 5..24`）評估。`quadruped` 與 `point_mass_maze` 以 $z_r$ 為錨點，`point_mass_maze` 另以 $z_{\text{goal}}$ 為錨點各跑 1 次。於 `idlab1` CPU 執行，只與同次執行的錨點（$z_r$ 或 $z_{\text{goal}}$）比較。
- **Soft FB（後來補充，執行前定案）**：以 `agents/soft_fb/config.yaml`（Soft FB 隱式版本，arXiv:2602.06769）取代 FB 作為 backbone，其餘完全比照第一階段與 T4.1.3.1：`walker`、`quadruped`、`point_mass_maze` 各訓練 5 個 seeds（`0..4`），1,000,000 learning steps，每 20,000 步評估（每任務 10 rollouts）並存檔，以 `analysis.table6_aggregate` 選出 5-seed 全任務 IQM 最高的步數與該步最佳 seed。選出的 checkpoint 以 Frozen $z_r$（20 個評估環境 `seeds 5..24`，每環境 1 episode）評估，與 Frozen FB（$z_r$）比較。訓練於 DiCOS 執行（V100 使用同版 torch `2.7.1` 的 cu126 build，A100/B6000 使用 cu128），最終 Frozen 評估於 `idlab1` GPU0。
- **OpTI-BFM（後來補充，執行前定案）**：階段 1.5 加入 OpTI-BFM（Rupf et al., 2026）的 UCB（`optibfm`：$\beta=0.001$、$\lambda=1$、$\sigma=1$、128 個候選、對 F heads 取最小值）與 Thompson sampling（`optibfm_ts`：$\sigma=0.1$）兩種版本，belief 從先驗開始（`init: prior`，不使用離線獎勵資訊），每個 env step 以 $(\phi(s'), r)$ 更新。協議與其他 $z$ 搜尋相同：每任務 800,000 env steps、每 40,000 步於 `seeds 5..24` 評估、10 個微調 seeds（`1000..1090`），環境為 `walker`、`quadruped`、`point_mass_maze`。評估的 $z$ 為後驗平均映射至 $\sqrt{d}$ 球面；後驗平均為零時改評估當下用於互動的 $w$（不回退至 $z_r$）。於 DiCOS CPU 節點執行（`--device cpu`）。
- **select IQM 定義（後來補充）**：select IQM 為 10 個微調 seeds 的全任務 IQM 在 40k..800k 評估步中的最大值，不含 step 0（step 0 即未更新的 $z_r$）；第一階段 FB checkpoint 挑選不受影響。
- **Walker OOD 延伸：OpTI-BFM UCB 與 BLS（後來補充，執行前定案）**：在 T6.2 的 Walker OOD 偏移 `friction_mild`（摩擦 0.1）、`friction_high_mild`（摩擦 1.5）與 `actuator_mild`（gear 76%）上，凍結 Walker RND FB（`660k`），執行 OpTI-BFM UCB（`init: prior`，超參數與 clean 相同）與 BLS（與 clean Walker 相同的預設設定）。協議與 T6.2 相同：800,000 env steps、每 40,000 步於 `seeds 5..24` 評估、10 個微調 seeds（`1000..1090`）；BLS 每個偏移只跑 1 次。於 `idlab1` GPU0 執行，與 T6.2 在相同偏移上的各方法比較。`actuator_high_mild` 不使用，因為只有較弱致動器的偏移有意義。
- **第二階段偏移設計（後來補充，執行前定案）**：`quadruped` 使用 friction low mild、friction high mild 與 actuator low mild；`point_mass_maze` 使用 body_mass high。幅度由校準決定：在候選幅度（`quadruped` 全部 geom 摩擦 ×0.5、×0.25、×0.1 與 ×2、×3，全部 actuator 的 servo gain ×0.9、×0.76、×0.6；`point_mass_maze` 質點質量 ×2、×3、×5）下評估 Frozen $z_r$（20 個評估環境 `seeds 5..24`、全部任務、不微調），選出使 Frozen $z_r$ 下降比例與 Walker mild 偏移相近的幅度（Walker clean $z_r$ `410.5`，`friction_mild` `188.5`）。每個 domain 的下降比例都相對於同次校準執行中的 nominal（無偏移）評估計算。`point_mass_maze` 的 $z_r$ 全任務 IQM 為 0，因此校準改用 $z_r$ 的 `reach_top_left` 與 $z_{\text{goal}}$ 的全任務分數，兩者的基準皆為同次校準的 nominal 評估（不使用第一階段 log 的 `240.8`）。（執行前修正）`quadruped` 的 actuator 是 position servo（`gainprm` 1000、`biasprm` 0 -1000 0），改 gear 會移動 servo 目標並使剛性變為 $k^2$ 倍，因此 actuator low 改為 servo gain ×$k$（`actuator_gain`，servo 目標不變、剛性 ×$k$），不使用 gear。（後來補充，執行前定案）第一次校準中沒有候選達到 Walker 等級的下降（`quadruped` 摩擦候選最多約降 24%，`point_mass_maze` 質量 ×5 的 `reach_top_left` $z_r$ 只降約 5%），因此擴充候選：`quadruped` 摩擦加入 ×0.05、×0.02、×5、×10；`point_mass_maze` 質點質量加入 ×10、×20、×50，另加 actuator low 候選，以 `actuator_gain` 將 `t1`、`t2` 的力量 ×0.5、×0.3、×0.2（兩者為 motor，無 bias）。
- **CMA-ES + ANFIS 延伸、第二階段偏移選定與 OOD 基線（後來補充，執行前定案）**：依 CPU 校準結果（`zero-shot-rl-312`、`zero-shot-rl-313`），第二階段 OOD 偏移選定 `quadruped` 摩擦 ×0.1（`configs/ood/quadruped_friction_x0.1.yaml`，Frozen $z_r$ 全任務 IQM 由 `538.8` 降至 `409.1`，`-24.1%`）與 `point_mass_maze` 質點質量 ×10（`configs/ood/point_mass_maze_mass_x10.yaml`，`reach_top_left` $z_r$ 由 `929.7` 降至 `698.6`，`-24.9%`）。在凍結的第一階段 backbone（`quadruped_s3_220000.pt`、`point_mass_maze_s2_840000.pt`）上，於 clean 與上述 OOD 共 4 個設定執行 sep-CMA-ES（ANFIS 參數空間），超參數沿用 T6.2 `cmaes_anfis.yaml`，僅將 `anfis_config` 改為對應領域設定（`configs/anfis/quadruped.yaml`、`configs/anfis/point_mass_maze.yaml`，各 4 個感測器、36 條規則）；協議與階段 1.5 相同（每任務 800,000 env steps、每 40,000 步於 `seeds 5..24` 評估、10 個微調 seeds `1000..1090`，於 DiCOS CPU 節點以 `--device cpu` 執行，共 40 runs）。（**已取消**：使用者取消所有 OOD arrays，重心轉回補齊 clean 基線；原規劃之 OOD arrays——CPU：CMA-ES ANFIS OOD 20 runs、LoLA `lola_z` OOD 20 runs、BLS `bls_z` OOD 3 runs；GPU：OpTI-BFM UCB `optibfm_z` OOD 20 runs、OpTI-BFM TS `optibfm_ts_z` OOD 20 runs、ReLA `rela_z` OOD 20 runs、Soft FB Frozen $z_r$ OOD 2 runs——皆未繼續執行，CMA-ES + ANFIS 僅保留 clean 20 runs。）（後來補充，執行前定案）為補齊 clean 基線，於 DiCOS 新增：clean `walker` 之 `LoLA`（`tasks/T6.2-faster-update-algo/configs/lola_z.yaml`、Walker RND FB `660000.pt`、10 seeds `1000..1090`，**CPU** `--device cpu`）與 `ReLA`（`tasks/T6.2-faster-update-algo/configs/rela_z.yaml`、同 checkpoint、10 seeds `1000..1090`，**GPU** `--device cuda`），以及 clean `quadruped` `ReLA` 補齊剩餘 8 seeds（`1010, 1020, 1040..1090`，`configs/rela_z_quadruped.yaml`，**GPU** `--device cuda`）。

**關鍵設定**

- 模型與資料集：FB（$d_z=50$），ExORL RND-100k（`quadruped` 任務為 `stand`、`jump`、`roll`、`roll_fast`；`point_mass_maze` 為 `reach_top_left`、`reach_top_right`、`reach_bottom_left`、`reach_bottom_right`）
- 第一階段：seeds `0..4`（5 個），1,000,000 learning steps，每 20,000 步評估
- 階段 1.5：微調 seeds `1000..1090`（10 個），800,000 env steps，每 40,000 步於 `seeds 5..24` 評估

**預期結果（設計時定案）**

1. `quadruped` 與 `point_mass_maze` 的預訓練 FB 在 nominal 任務上能達到具代表性的 zero-shot 分數（與 ExORL RND-100k 基準相當），可作為有效的凍結 backbone。
2. 在 `quadruped` 與 `point_mass_maze` 的 OOD 動力學偏移下，CEM、CMA-ES、LoLA 皆能顯著高於凍結 FB $z_r$，且在 50 維 $z$ 空間中 CMA-ES 與 LoLA 表現優於 CEM（延續 T6.2 在 Walker 上的趨勢）。
3. $z$ 與 ANFIS 搜尋空間的相對差距會隨環境感測器維度與動力學複雜度而異（例如低維導航 `point_mass_maze` 相較高自由度 `quadruped`）。
4. （clean 環境實驗執行前補充）在 clean 環境下，CMA-ES、CEM 與 LoLA 皆能找到優於 zero-shot $z_r$ 的潛向量 $z$（驗證凍結 FB 潛空間內存在更佳任務表徵）；在 50 維 $z$ 空間中 CMA-ES 與 LoLA 預期優於 CEM，其中 `point_mass_maze` 因 RND-100k 獎勵稀疏且零樣本分數低，線上搜尋帶來的相對提升幅度預期大於 `quadruped`。
5. （BLS 執行前補充）在 clean Walker 上，以同一凍結 FB（660k），BLS 的 zero-shot $z$ 全任務 IQM 不低於 $z_r$，但低於 ANFIS 與 $z$ 搜尋經環境互動後的最終結果，因為 BLS 不使用 rollout return。
6. （ReLA 執行前補充）ReLA 在 `quadruped` 與 `point_mass_maze` 的 `select IQM` 高於 $z_r$，與 `LoLA` 相近。
7. （BLS 延伸執行前補充）在 `quadruped` 與 `point_mass_maze` 上，BLS 的 zero-shot $z$ 全任務 IQM 不低於同次執行的 $z_r$；`point_mass_maze` 以 $z_{\text{goal}}$ 為錨點時不低於同次執行的 $z_{\text{goal}}$。
8. （Soft FB 執行前補充）Soft FB 的 Frozen $z_r$ 全任務 IQM 在 `walker`、`quadruped`、`point_mass_maze` 三個環境皆不低於 Frozen FB（$z_r$）。
9. （OpTI-BFM 執行前補充）OpTI-BFM（UCB 與 TS，`init: prior`，不使用離線獎勵資訊）在 `walker`、`quadruped`、`point_mass_maze` 的 `select IQM` 不低於 $z_r$，但低於以 $z_r$ 為起點的 CMA-ES。
10. （ReLA-warm start 執行前補充）在 quadruped 上，ReLA-warm start（warmup 5000、UTD 1）於 seeds 1000 與 1030 的全任務 IQM 不會在更新開始後大幅掉落；800k 時不低於 $z_r$，且高於同 seed 的論文主設定 ReLA。
11. （Walker OOD OpTI-BFM 執行前補充）在每個 Walker OOD 偏移（`friction_mild`、`friction_high_mild`、`actuator_mild`）上，OpTI-BFM UCB 的 `select IQM` 不低於同偏移的 Frozen $z_r$，但低於 T6.2 在該偏移上的 `CMA-ES (z)`。
12. （Walker OOD BLS 執行前補充）在 Walker OOD 偏移上，BLS 的全任務 IQM 低於同偏移的 Frozen $z_r$，與 clean Walker 的結果相同。
13. （CMA-ES + ANFIS 執行前補充）在 `quadruped`（clean、`friction_x0.1`）與 `point_mass_maze`（clean、`mass_x10`）共 4 個設定上，CMA-ES（ANFIS）的 `select IQM` 皆不低於同次執行的 $z_r$。
14. （第二階段 OOD 基線執行前補充）在 `quadruped`（`friction_x0.1`）與 `point_mass_maze`（`mass_x10`）兩個 OOD 設定上，CMA-ES（ANFIS）的 `select IQM` 皆高於各基線方法（OpTI-BFM UCB、OpTI-BFM TS、ReLA、LoLA、BLS 與 Soft FB Frozen $z_r$）。

## 結論

- **預期結果 1（FB 預訓練，符合預期但後期退化）**：`quadruped` 於第 `220,000` 步達 5-seed 最佳全任務 IQM `509.7`（seed `3` 為 `722.7`），`point_mass_maze` 於第 `840,000` 步達 `152.3`（seed `2` 為 `240.8`），皆可作為凍結 backbone；但兩環境於 1,000,000 步末期皆顯著退化（分別降至 `128.3` 與 `3.0`），必須依賴 checkpoint 挑選。
- **預期結果 2（第二階段 OOD 動力學適應，尚未進行）**：第二階段實驗尚未執行，待階段 1.5 全數收齊後展開。
- **預期結果 3（第二階段 $z$ 與 ANFIS 搜尋空間比較，尚未進行）**：第二階段實驗尚未執行。
- **預期結果 4（階段 1.5 Clean 環境 $z$ 搜尋，部分符合預期）**：
  - 在 `point_mass_maze`（完整 10 seeds）上，三種演算法皆從 `0.0` 的 $z_r$ 起點大幅提升，並全部超越上游標準 $z_{\text{goal}}$（`240.8`），`select IQM` 分別達 `CMA-ES` `705.5`、`CEM` `552.3`、`LoLA` `463.1`，且相對提升幅度遠大於 `quadruped`；但演算法排序為 `CMA-ES > CEM > LoLA`，**`LoLA` 低於 `CEM`（與預期不符）**，`LoLA` 在起點為 `0.0` 的 `reach_bottom_right` 任務維持 `0.0`（**推測**：因起點無獎勵而無法取得梯度訊號，此解釋尚未經實驗驗證）。
  - 在 `quadruped`（完整 10 seeds）上，三者 `select IQM` 皆高於各自的 $z_r$ baseline（`CMA-ES` `798.6` vs `538.8`、`CEM` `796.5` vs `538.8`、`LoLA` `768.8` vs `697.6`）；依 `select IQM` 排序為 `CMA-ES (full-cov) ≈ CEM > LoLA`（`CMA-ES` 與 `CEM` 僅差 `2.1`），**`LoLA` 最低且 `CMA-ES` 與 `CEM` 幾乎相當，不符合 `CMA-ES` 與 `LoLA` 皆優於 `CEM` 的預期**。
- **預期結果 5（Clean Walker BLS，不符合預期）**：在 clean Walker（`660k`）上，BLS 全任務 IQM 為 `275.3`，低於 $z_r$ 的 `410.5`（四任務皆下降：`stand` `462.8` vs `587.6`、`walk` `239.6` vs `467.1`、`run` `60.9` vs `161.0`、`flip` `310.9` vs `353.8`），**不符合「不低於 $z_r$」之預期**；若以各自同組 $z_r$ 為基準比較，BLS 相對 $z_r$ 的差值（`-135.2`）亦低於 T6.1 `ANFIS-z` 相對其 $z_r$ 的差值（`+52.0`）。軌跡證據顯示最佳化於第 `30..40` 步即收斂（`step_cos > 0.999`）且離線與 held-out 的 $G$ vs $N$ 排序 AUC 皆顯著上升（分別由 `0.795..0.896` 升至 `0.889..0.946`），但快照 rollout 平均回報自第 `10` 步起即下降並停在較低水準（`stand` `582.8 → 355.4 → 445.2`、`walk` `426.0 → 218.0 → 261.8`、`run` `133.2 → 122.9 → 66.3`），顯示離線狀態獎勵排序改善並未轉化為更佳策略回報（**推測**：離線推論樣本的狀態排序與實際策略滾動分佈之間存在錯配，此解釋尚未經實驗驗證）。
- **預期結果 6（ReLA，尚未進行）**：尚未執行。
- **預期結果 7（BLS 延伸至 quadruped 與 point_mass_maze，部分符合預期）**：
  - `quadruped`（$z_r$ 錨點）：BLS 全任務 IQM 為 `539.0` vs 同次執行 $z_r$ 的 `538.8`（`+0.2`；`roll_fast` `+149.5`、`jump` `+43.0`，但 `stand` `-47.9`、`roll` `-45.1`），**符合「不低於 $z_r$」之預期（實質持平）**。
  - `point_mass_maze`（$z_r$ 錨點）：BLS 與同次執行 $z_r$ 全任務 IQM 皆為 `0.0`（`+0.0`），但原本唯一成功的 `reach_top_left` 由 `929.7` 降至 `50.5`（`-879.2`）。
  - `point_mass_maze`（$z_{\text{goal}}$ 錨點）：BLS 全任務 IQM 為 `2.9` vs 同次執行 $z_{\text{goal}}$ 的 `125.4`（`-122.6`），**不符合「不低於 $z_{\text{goal}}$」之預期**。
  - `point_mass_maze`（$d=100$）有 `3/4`（$z_r$）與 `2/4`（$z_{\text{goal}}$）任務觸發 `target_unreachable`（$\lambda$ 達上限 `1e6` 時 $\cos$ 仍為 `0.854..0.925`）；合成張量測試顯示 `lam=1e6` 時等向與輕微雜訊低秩特徵皆可達 $\cos \ge 0.999$，故並非單純 `lr*sqrt(d)` 步長造成（**推測**：與 `point_mass_maze` 凍結 `B(s')` 特徵的病態條件數或異向性有關，尚未經實驗驗證）。
- **預期結果 8（Soft FB，尚未進行）**：尚未執行。
- **預期結果 9（OpTI-BFM，尚未進行）**：尚未執行。
- **預期結果 10（ReLA-warm start，尚未進行）**：尚未執行。
- **預期結果 11（Walker OOD OpTI-BFM，尚未進行）**：尚未執行。
- **預期結果 12（Walker OOD BLS，尚未進行）**：尚未執行。
- **限制**：
  - `quadruped` 三種演算法雖使用相同微調 seeds（`1000..1090`），但執行裝置不同：同一凍結 checkpoint 的 zero-shot $z_r$ baseline 在 CPU（`CMA-ES`、`CEM`：`538.8`）與 GPU（`LoLA`：`697.6`）評估結果不同。
  - `select IQM` 在評估種子（`5..24`）上挑選最佳評估步數，數值偏樂觀（例如 `quadruped` 的 `LoLA` 由 `select IQM` `768.8` 降至 `800k` 步的 `720.2`，`CMA-ES` 與 `CEM` 亦分別由 `798.6`、`796.5` 降至 `790.6`、`788.3`）。
  - Clean Walker BLS 僅執行單一推論隨機種子（`ref_seed=42`），且錨點採用 $z_r = \sqrt{d}\cdot\text{normalize}(\mathbb{E}[r(s)B(s)])$ 而非原論文的 OLS 解。
  - 同一 $z_r$ 在主評估（2 潛向量批次）與快照評估（51 潛向量批次）間因批次大小造成浮點計算差異，平均回報最高相差約 `40.6` 分（`stand`：`542.2` vs `582.8`）。
  - `point_mass_maze` 上觸發 `target_unreachable` 的 BLS 任務（$z_r$ 3 項、$z_{\text{goal}}$ 2 項）在 $\lambda = 10^6$ 上限下並未達到 $\cos = 0.95$ 目標（實際為 `0.854..0.925`）。
  - **推測**：`point_mass_maze` 上 $z_r$（`0.0`）遠低於 $z_{\text{goal}}$（`240.8`），可能是因為目標有效半徑極小，導致 RND 資料集中落入目標區的樣本稀疏且多帶有非零速度，使 reward-weighted 平均後的 $z_r$ 偏離靜止目標對應的 $z_{\text{goal}}$（此解釋尚未經實驗驗證）。

## 結果

### 主表：Clean 與 OOD 環境全任務 IQM 比較

資料來源：`data/summary_v4.csv`、`data/summary_v4.md`；Walker OOD 之 `ReLA` 與 `LoLA` 取自 T6.2（`data/t62_walker_ood_z_ref.csv`、`data/t62_walker_ood_z_seeds.csv`）

| Method | walker / clean | walker / friction_mild | walker / friction_high_mild | walker / actuator_mild | quadruped / clean | point_mass_maze / clean | point_mass_maze / clean (z_goal) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen FB | 410.5 | 245.6 | 324.1 | 190.5 | 697.6 | 0.0 | 125.4 |
| Soft FB | 407.5 |  |  |  | 344.9 | 37.7 |  |
| BLS | 275.3 | 197.1 | 251.2 | 143.8 | 539.0 | 0.0 | 2.9 |
| OpTI-BFM (UCB) | 339.3 | - | - | 181.8 | 748.9 | 1.0 |  |
| OpTI-BFM (TS) | 364.5 |  |  |  | 721.7 | 0.1 |  |
| ReLA |  | 677.4 | 686.9 | 651.5 | - | 15.0 |  |
| LoLA |  | 553.1 | 604.7 | 514.2 | 768.8 | 463.1 |  |

- 數值均為全任務 IQM（`analysis.table6_aggregate`）：`Frozen FB`（各欄取最高同執行 `z_r`；`z_goal` 欄取 20 環境同協定 `125.4`）、`Soft FB`、`BLS` 為 zero-shot；`OpTI-BFM (UCB)`、`ReLA`、`LoLA` 為 10 種子 40k..800k `select IQM`。
- `-` 表示已有執行但完成種子數少於 10（`OpTI-BFM (UCB)`：`walker / friction_mild` 1、`walker / friction_high_mild` 8、`quadruped / clean` 9、`point_mass_maze / clean` 6；`ReLA`：`quadruped / clean` 2、`point_mass_maze / clean` 9）；空白表示尚未執行。
- 各欄 `Frozen FB` `z_r` 來源：`walker / clean` 取自 T6.5 BLS（GPU，410.5）；`walker / friction_mild` 取自 T6.5 OpTI-BFM UCB（GPU，245.6）；`walker / friction_high_mild` 取自 T6.2 CEM（CPU，324.1）；`walker / actuator_mild` 取自 T6.5 OpTI-BFM UCB（GPU，190.5）；`quadruped / clean` 取自 T6.5 LoLA（GPU，697.6）；`point_mass_maze / clean` 取自 T6.5 CEM（CPU，0.0）。
- `walker / friction_mild`、`walker / friction_high_mild`、`walker / actuator_mild` 的 `ReLA` 與 `LoLA` 格來自 T6.2。
- `quadruped` 與 `point_mass_maze` 之 OOD 偏移幅度尚未選定，故未列出該兩環境之 OOD 欄位。

### 第一階段：FB 預訓練 checkpoint 挑選

資料來源：`data/summary_stage1.csv`

| 環境 | 選出步數 | 5-seed IQM | 選出 seed | 選出 seed IQM | 1M 步 IQM |
|---|---:|---:|---:|---:|---:|
| `point_mass_maze` | 840,000 | 152.3 | 2 | 240.8 | 3.0 |
| `quadruped` | 220,000 | 509.7 | 3 | 722.7 | 128.3 |

- 兩環境皆在中途達到最佳 5-seed IQM，而於 1,000,000 步末期明顯退化。
- 下游階段 1.5 分別採用 `point_mass_maze` seed `2`（step `840,000`）與 `quadruped` seed `3`（step `220,000`）作為凍結 backbone。

## 附錄

### 各設定詳細指標（800k IQM、95% CI、Δ vs z_r）

#### Clean walker

資料來源：`data/summary_v3_main.csv`、`data/summary_v3_main.md`

| Method | 800k IQM | select IQM | 95% CI of 800k IQM | Δ vs z_r |
|---|---:|---:|---:|---:|
| Frozen FB z_r | 410.5 | — | — | — |
| BLS | 275.3 | — | — | -135.2 |
| OpTI-BFM UCB | 334.4 | 339.3 | [304.7, 357.2] | -76.0 |
| OpTI-BFM TS | 353.8 | 364.5 | [329.7, 373.7] | -56.7 |
| Soft FB z_r (frozen) | 407.5 | — | — | -3.0 |

註：Frozen FB z_r 取自 T6.5 BLS（GPU，410.5）。

#### Clean quadruped

資料來源：`data/summary_v3_main.csv`、`data/summary_v3_main.md`

| Method | 800k IQM | select IQM | 95% CI of 800k IQM | Δ vs z_r |
|---|---:|---:|---:|---:|
| Frozen FB z_r | 697.6 | — | — | — |
| BLS | 539.0 | — | — | -158.6 |
| OpTI-BFM UCB | 741.3 | 748.9 | [719.7, 761.7] | +43.7 |
| OpTI-BFM TS | 703.1 | 721.7 | [680.4, 724.6] | +5.5 |
| Soft FB z_r (frozen) | 344.9 | — | — | -352.7 |
| LoLA | 720.2 | 768.8 | [661.4, 766.4] | +22.6 |

註：Frozen FB z_r 取自 T6.5 LoLA（GPU，697.6）。

#### Clean point_mass_maze

資料來源：`data/summary_v3_main.csv`、`data/summary_v3_main.md`

| Method | 800k IQM | select IQM | 95% CI of 800k IQM | Δ vs z_r |
|---|---:|---:|---:|---:|
| Frozen FB z_r | 0.0 | — | — | — |
| BLS | 0.0 | — | — | +0.0 |
| OpTI-BFM UCB | 0.0 | 1.0 | [0.0, 0.0] | +0.0 |
| OpTI-BFM TS | 0.0 | 0.1 | [0.0, 0.0] | +0.0 |
| Soft FB z_r (frozen) | 37.7 | — | — | +37.7 |
| ReLA | 0.0 | 15.0 | [0.0, 0.0] | +0.0 |
| LoLA | 463.1 | 463.1 | [374.2, 579.1] | +463.1 |

註：Frozen FB z_r 取自 T6.5 CEM（CPU，0.0；各組均為 0.0）。

#### OOD walker friction_mild

資料來源：`data/summary_v3_main.csv`、`data/t62_walker_ood_z_ref.csv`、`data/t62_walker_ood_z_seeds.csv`

| Method | 800k IQM | select IQM | 95% CI of 800k IQM | Δ vs z_r |
|---|---:|---:|---:|---:|
| Frozen FB z_r | 245.6 | — | — | — |
| BLS | 197.1 | — | — | -48.6 |
| ReLA | 664.0 | 677.4 | [623.2, 683.9] | +418.3 |
| LoLA | 553.1 | 553.1 | [537.6, 570.5] | +307.4 |

註：Frozen FB z_r 取自 T6.5 OpTI-BFM UCB（GPU，245.6）；LoLA、ReLA 取自 T6.2。

#### OOD walker friction_high_mild

資料來源：`data/summary_v3_main.csv`、`data/t62_walker_ood_z_ref.csv`、`data/t62_walker_ood_z_seeds.csv`

| Method | 800k IQM | select IQM | 95% CI of 800k IQM | Δ vs z_r |
|---|---:|---:|---:|---:|
| Frozen FB z_r | 324.1 | — | — | — |
| BLS | 251.2 | — | — | -72.9 |
| ReLA | 686.9 | 686.9 | [649.6, 701.8] | +362.8 |
| LoLA | 604.2 | 604.7 | [582.3, 623.2] | +280.1 |

註：Frozen FB z_r 取自 T6.2 CEM（CPU，324.1）；LoLA、ReLA 取自 T6.2。

#### OOD walker actuator_mild

資料來源：`data/summary_v3_main.csv`、`data/t62_walker_ood_z_ref.csv`、`data/t62_walker_ood_z_seeds.csv`

| Method | 800k IQM | select IQM | 95% CI of 800k IQM | Δ vs z_r |
|---|---:|---:|---:|---:|
| Frozen FB z_r | 190.5 | — | — | — |
| BLS | 143.8 | — | — | -46.7 |
| OpTI-BFM UCB | 181.8 | 181.8 | [154.3, 206.6] | -8.6 |
| ReLA | 646.8 | 651.5 | [605.4, 664.4] | +456.4 |
| LoLA | 493.5 | 514.2 | [468.3, 514.0] | +303.0 |

註：Frozen FB z_r 取自 T6.5 OpTI-BFM UCB（GPU，190.5）；LoLA、ReLA 取自 T6.2。

#### 進行中（n < 10）

資料來源：`data/summary_v3_in_progress.csv`、`data/summary_v3_in_progress.md`

| Setting | Method | n | 800k IQM | select IQM | 95% CI of 800k IQM | Δ vs z_r |
|---|---|---:|---:|---:|---:|---:|
| Clean quadruped | ReLA | 2 | 300.4 | 346.5 | [300.4, 329.3] | -397.2 |
| OOD walker friction_mild | OpTI-BFM UCB | 1 | 304.1 | 319.3 | [304.1, 304.1] | +58.4 |
| OOD walker friction_high_mild | OpTI-BFM UCB | 8 | 248.2 | 273.6 | [202.9, 290.5] | -75.9 |

### Clean Walker BLS 各任務分數與最佳化軌跡

資料來源：`data/summary_walker_bls.csv`、`data/summary_walker_bls_trace.csv`；T6.1 參考列由 `tasks/T6.1-ood-fuzzy/data/inputs/` 依同程式重算

| 方法 | `stand` | `walk` | `run` | `flip` | 來源 |
|---|---:|---:|---:|---:|---|
| `Frozen FB (z_r)` | 587.6 | 467.1 | 161.0 | 353.8 | `data/summary_walker_bls.csv`（20 eval seeds） |
| `BLS` | 462.8 | 239.6 | 60.9 | 310.9 | `data/summary_walker_bls.csv`（20 eval seeds） |
| `Frozen FB (z_r)（參考，T6.1）` | 619.5 | 383.7 | 142.4 | 343.4 | `tasks/T6.1-ood-fuzzy/data/inputs/frozen_fb/clean/frozen_fb_clean/table6.csv` |
| `ANFIS-z（參考，T6.1）` | 615.3 | 462.8 | 165.6 | 368.3 | `tasks/T6.1-ood-fuzzy/data/inputs/clean/baseline`（10 seeds，step 40） |

BLS 最佳化軌跡與快照評估摘要（`data/summary_walker_bls_trace.csv`，快照回報為 20 環境平均）：

| 任務 | 推論 AUC（step 0） | 推論 AUC（final） | Held-out AUC（final） | 快照回報（step 0） | 快照回報（step 10） | 快照回報（final） | `step_cos > 0.999` 步數 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `stand` | 0.795 | 0.889 | 0.886 | 582.8 | 355.4 | 445.2 | 30 |
| `walk` | 0.896 | 0.942 | 0.939 | 426.0 | 218.0 | 261.8 | 40 |
| `run` | 0.884 | 0.946 | 0.949 | 133.2 | 122.9 | 66.3 | 40 |
| `flip` | 0.869 | 0.929 | 0.925 | 331.4 | 256.9 | 306.5 | 30 |

### Quadruped 與 Point Mass Maze 離線推論各任務明細與 `target_unreachable`

資料來源：`data/summary_bls_ext.csv`

| 環境 | 錨點 | 任務 | 錨點 IQM | BLS IQM | 差值 | $\lambda$ | $\cos$ | `num_g` | 旗標 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `quadruped` | `z_r` | `stand` | 667.1 | 619.1 | -47.9 | 1.06 | 0.949 | 500 | — |
| `quadruped` | `z_r` | `jump` | 485.7 | 528.7 | +43.0 | 0.96 | 0.951 | 500 | — |
| `quadruped` | `z_r` | `roll` | 591.9 | 546.8 | -45.1 | 1.06 | 0.950 | 500 | — |
| `quadruped` | `z_r` | `roll_fast` | 381.7 | 531.2 | +149.5 | 1.15 | 0.949 | 500 | — |
| `point_mass_maze` | `z_r` | `reach_top_left` | 929.7 | 50.5 | -879.2 | 1.0e+06 | 0.925 | 500 | `target_unreachable` |
| `point_mass_maze` | `z_r` | `reach_top_right` | 0.0 | 0.0 | +0.0 | 1.0e+06 | 0.854 | 500 | `target_unreachable` |
| `point_mass_maze` | `z_r` | `reach_bottom_left` | 0.0 | 0.0 | +0.0 | 1.0e+06 | 0.906 | 500 | `target_unreachable` |
| `point_mass_maze` | `z_r` | `reach_bottom_right` | 0.0 | 0.0 | +0.0 | 35.23 | 0.950 | 228 | — |
| `point_mass_maze` | `z_goal` | `reach_top_left` | 102.4 | 5.7 | -96.7 | 1.0e+06 | 0.884 | 500 | `target_unreachable` |
| `point_mass_maze` | `z_goal` | `reach_top_right` | 771.5 | 717.1 | -54.4 | 103.66 | 0.951 | 500 | — |
| `point_mass_maze` | `z_goal` | `reach_bottom_left` | 148.5 | 0.0 | -148.5 | 1.0e+06 | 0.858 | 500 | `target_unreachable` |
| `point_mass_maze` | `z_goal` | `reach_bottom_right` | 0.0 | 0.0 | -0.0 | 108.43 | 0.951 | 228 | — |

### BLS 與階段 1.5 線上 $z$ 搜尋各任務明細

資料來源：`data/summary_bls_vs_zsearch.csv`

**Quadruped**

| 方法 | 步數 | `stand` | `jump` | `roll` | `roll_fast` | 來源 |
|---|---:|---:|---:|---:|---:|---|
| `Frozen FB (z_r)`（同次 BLS 執行） | — | 667.1 | 485.7 | 591.9 | 381.7 | `data/inputs/quadruped/bls/z_r/eval_episodes.csv` |
| `BLS`（$z_r$ 錨點） | — | 619.1 | 528.7 | 546.8 | 531.2 | `data/inputs/quadruped/bls/z_r/eval_episodes.csv` |
| `CMA-ES (full-cov)`（select） | 760,000 | 898.7 | 718.9 | 878.3 | 544.5 | `data/inputs/quadruped/cmaes_z/ft*`（10 seeds） |
| `CMA-ES (full-cov)`（800k） | 800,000 | 903.3 | 712.8 | 868.3 | 547.1 | `data/inputs/quadruped/cmaes_z/ft*`（10 seeds） |
| `CEM`（select） | 280,000 | 925.3 | 703.4 | 889.7 | 530.5 | `data/inputs/quadruped/cem_z/ft*`（10 seeds） |
| `CEM`（800k） | 800,000 | 928.1 | 697.2 | 879.4 | 530.4 | `data/inputs/quadruped/cem_z/ft*`（10 seeds） |

**Point Mass Maze**

| 方法 | 步數 | `reach_top_left` | `reach_top_right` | `reach_bottom_left` | `reach_bottom_right` | All-task IQM | 來源 |
|---|---:|---:|---:|---:|---:|---:|---|
| `Frozen FB (z_r)`（同次 BLS 執行） | — | 929.7 | 0.0 | 0.0 | 0.0 | 0.0 | `data/inputs/point_mass_maze/bls/z_r/eval_episodes.csv` |
| `BLS`（$z_r$ 錨點） | — | 50.5 | 0.0 | 0.0 | 0.0 | 0.0 | `data/inputs/point_mass_maze/bls/z_r/eval_episodes.csv` |
| `Frozen FB (z_goal)`（同次 BLS 執行） | — | 102.4 | 771.5 | 148.5 | 0.0 | 125.4 | `data/inputs/point_mass_maze/bls/z_goal/eval_episodes.csv` |
| `BLS`（$z_{\text{goal}}$ 錨點） | — | 5.7 | 717.1 | 0.0 | 0.0 | 2.9 | `data/inputs/point_mass_maze/bls/z_goal/eval_episodes.csv` |
| `CMA-ES (full-cov)`（select） | 760,000 | 945.6 | 810.7 | 600.2 | 524.1 | 705.5 | `data/inputs/point_mass_maze/cmaes_z/ft*`（10 seeds） |
| `CMA-ES (full-cov)`（800k） | 800,000 | 935.0 | 801.6 | 480.1 | 543.2 | 672.4 | `data/inputs/point_mass_maze/cmaes_z/ft*`（10 seeds） |
| `CEM`（select） | 720,000 | 939.6 | 790.5 | 36.0 | 314.1 | 552.3 | `data/inputs/point_mass_maze/cem_z/ft*`（10 seeds） |
| `CEM`（800k） | 800,000 | 933.8 | 766.8 | 35.6 | 315.3 | 541.0 | `data/inputs/point_mass_maze/cem_z/ft*`（10 seeds） |
