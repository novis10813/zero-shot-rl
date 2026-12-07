# 主表：相對同一次執行 $z_r$ 之差值（中間版）

## 一、不適應（0 次 OOD 互動）

| Method | walker / clean | walker / friction_mild | walker / friction_high_mild | walker / actuator_mild | walker / actuator_high_mild | quadruped / clean | point_mass_maze / clean |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen FB z_r | 410.5<br>(idlab1 GPU0) | 245.6<br>(idlab1 GPU0) | 293.2<br>(idlab1 GPU0) | 190.5<br>(idlab1 GPU0) | 493.2<br>(idlab1 GPU0) | 697.6<br>(idlab1 GPU0) | 0.0<br>(idlab1 GPU0) |
| BLS | -135.2<br>(275.3 vs 410.5; idlab1 GPU0) | -21.1<br>(197.1 vs 218.1; idlab1 GPU0) | -56.4<br>(251.2 vs 307.7; idlab1 GPU0) | -46.3<br>(143.8 vs 190.0; idlab1 GPU0) | -230.4<br>(301.6 vs 532.1; idlab1 GPU0) | +0.2<br>(539.0 vs 538.8; idlab1 CPU) | +0.0<br>(0.0 vs 0.0; idlab1 CPU) |
| Soft FB | -3.0<br>(407.5 vs 410.5; idlab1 GPU0) | +156.2<br>(401.8 vs 245.6; idlab1 GPU0) | +92.7<br>(386.0 vs 293.2; idlab1 GPU0) | +89.4<br>(279.9 vs 190.5; idlab1 GPU0) | +9.8<br>(503.0 vs 493.2; idlab1 GPU0) | -352.7<br>(344.9 vs 697.6; idlab1 GPU0) | +37.7<br>(37.7 vs 0.0; idlab1 GPU0) |

## 二、線上適應（800k env steps）

| Method | walker / clean | walker / friction_mild | walker / friction_high_mild | walker / actuator_mild | walker / actuator_high_mild | quadruped / clean | point_mass_maze / clean |
|---|---:|---:|---:|---:|---:|---:|---:|
| 直接搜 z (CMA-ES full-cov) | 執行中 | +436.0 [+399.9, +461.9]<br>(616.6 vs 180.7; T6.2 CPU) | +332.4 [+321.9, +343.0]<br>(656.5 vs 324.1; T6.2 CPU) | +368.4 [+356.9, +380.7]<br>(549.3 vs 180.9; T6.2 CPU) | +237.9 [+232.9, +243.8]<br>(754.5 vs 516.5; T6.2 CPU) | +259.8 [+224.1, +271.5]<br>(798.6 vs 538.8; idlab1 CPU) | +705.4 [+655.5, +779.9]<br>(705.5 vs 0.0; idlab1 CPU) |
| ANFIS (sep-CMA-ES) | 執行中 | +331.2 [+315.0, +348.0]<br>(511.9 vs 180.7; T6.2 CPU) | +234.8 [+223.2, +245.9]<br>(558.9 vs 324.1; T6.2 CPU) | +308.8 [+290.5, +323.9]<br>(489.7 vs 180.9; T6.2 CPU) | +121.4 [+96.2, +144.0]<br>(637.9 vs 516.5; T6.2 CPU) | +210.8 [+199.7, +221.0]<br>(749.6 vs 538.8; DiCOS CPU) | +555.1 [+472.0, +634.6]<br>(555.2 vs 0.0; DiCOS CPU) |
| OpTI-BFM (UCB) | +32.5 [+3.2, +57.9]<br>(339.3 vs 306.8; DiCOS CPU) | +51.9 [+21.5, +76.5]<br>(297.5 vs 245.6; idlab1 GPU0) | -37.1 [-75.6, -1.4]<br>(256.1 vs 293.2; idlab1 GPU0) | -8.6 [-36.2, +16.1]<br>(181.8 vs 190.5; idlab1 GPU0) | -41.7 [-45.0, -37.2]<br>(451.5 vs 493.2; 4/10; idlab1 GPU0) | +203.1 [+168.3, +233.6]<br>(748.9 vs 545.8*; DiCOS CPU) | +1.0 [+0.0, +2.0]<br>(1.0 vs 0.0; DiCOS CPU) |
| OpTI-BFM (TS) | +57.7 [+32.3, +78.2]<br>(364.5 vs 306.8; DiCOS CPU) | 執行中 | 執行中 | 執行中 | 執行中 | +182.9 [+164.4, +202.1]<br>(721.7 vs 538.8; DiCOS CPU) | +0.1 [+0.0, +0.1]<br>(0.1 vs 0.0; DiCOS CPU) |
| ReLA | 執行中 | +488.9 [+441.3, +507.1]<br>(677.4 vs 188.5; T6.2 GPU) | +409.9 [+372.6, +424.8]<br>(686.9 vs 277.0; T6.2 GPU) | +470.6 [+455.5, +479.5]<br>(651.5 vs 180.9; T6.2 GPU) | +264.6 [+219.3, +303.7]<br>(748.3 vs 483.8; T6.2 GPU) | -351.1 [-464.6, -316.3]<br>(346.5 vs 697.6; 2/10; idlab1 GPU0) | +15.0 [+0.8, +30.1]<br>(15.0 vs 0.0; DiCOS GPU) |
| LoLA | +333.3 [+316.0, +345.4]<br>(640.1 vs 306.8; DiCOS CPU) | +364.6 [+349.0, +382.0]<br>(553.1 vs 188.5; T6.2 GPU) | +327.8 [+301.3, +346.7]<br>(604.7 vs 277.0; T6.2 GPU) | +333.4 [+313.5, +352.2]<br>(514.2 vs 180.9; T6.2 GPU) | +224.0 [+208.6, +238.5]<br>(707.7 vs 483.8; T6.2 GPU) | +71.2 [+37.1, +87.3]<br>(768.8 vs 697.6; idlab1 GPU0) | +463.1 [+374.2, +579.1]<br>(463.1 vs 0.0; idlab1 GPU0) |

### 說明

- **線上適應格格式**：`Δ [95% CI]`，括號內為 `select IQM vs 同執行 z_r; (若不滿 10 標 n/10); 裝置`。`select IQM` 依 `table6_aggregate` 與 `select_best_step`（排除 step 0）計算；95% CI 為跨微調 seeds 成對 bootstrap（10,000 次重抽，`seed=0`）。
- **BLS**：`Δ = BLS − 同執行 z_r`（皆由同一次 `eval_episodes.csv` 計算）。
- **Frozen FB $z_r$ 與 Soft FB**：`Frozen FB z_r` 列絕對分數與裝置；`Soft FB` 僅與「同一欄、同一裝置」的 `Frozen FB z_r` 相減，無同裝置基準者留空並註記，不跨裝置相減。
- **T6.2 資料**：Walker OOD 的 `直接搜 z (CMA-ES full-cov)`、`ANFIS (sep-CMA-ES)`、`ReLA`、`LoLA` 皆直接由 `tasks/T6.2-faster-update-algo/data/inputs/` 重算並套用 T6.5 `select_best_step`（排除 step 0）。
- **walker / clean / Frozen FB z_r**：BLS batch 2 評估。
- **walker / clean / Soft FB**：基準同裝置 Frozen FB z_r (data/inputs/walker/bls/main/eval_episodes.csv)；BLS batch 2 評估。
- **quadruped / clean / OpTI-BFM (UCB)**：ft1000..1080 z_r=538.8，ft1090 z_r=597.1（同為 DiCOS CPU 不同節點）。
- **quadruped / clean / ReLA**：目前僅收齊 idlab1 GPU0 2 seeds（ft1000, ft1030）；其餘 8 seeds 於 DiCOS GPU 執行中。
