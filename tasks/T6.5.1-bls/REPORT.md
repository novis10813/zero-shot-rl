# T6.5.1-bls：以 BLS 取代 least-squares 任務推論，凍結 FB 在三個環境的 zero-shot 表現能否提升

## 背景

在凍結的 Forward-Backward（FB）表徵中，標準 zero-shot 任務推論以最小平方法計算 $z_r = \sqrt{d} \cdot \text{normalize}(\mathbb{E}[r(s)B(s)])$。然而 T6.2 與 T6.5 已證實凍結 FB 潛空間中存在優於 $z_r$ 的任務向量（線上 $z$ 搜尋在三個環境皆勝過 $z_r$，且在稀疏獎勵的 `point_mass_maze` 上 $z_r$ 的 IQM 為 0）。BLS（Tu et al., arXiv:2610.05350）僅使用同一批離線帶獎勵樣本，不需額外與環境互動，即可透過軟邊界對比損失與信賴域正則化離線精煉 $z$。本任務將 BLS 加入作為 ANFIS 與線上 $z$ 搜尋方法的離線推論基線，檢驗以 BLS 取代最小平方法推論能否提升凍結 FB 在 `walker`、`quadruped` 與 `point_mass_maze` 的 zero-shot 表現。

## 方法

從離線參考樣本中萃取特徵 $\phi(s) = B(s') \in \mathbb{R}^{N \times d}$ 與真實任務獎勵 $r(s) \in \mathbb{R}^N$，並以錨點向量 $z_{\text{anchor}}$（預設為 $z_r$；於 `point_mass_maze` 亦可選目標狀態表徵 $z_{\text{goal}} = \sqrt{d}\cdot\text{normalize}(B(g))$）初始化單位向量 $u_0 = z_{\text{anchor}} / \|z_{\text{anchor}}\|_2$。固定尺度因子 $\sigma = \text{std}(\phi u_{\text{anchor}})$，定義標準化分數 $s = \phi u / \sigma$，將樣本劃分為高獎勵集合 $G$（`top_frac=0.05` 取前 5%，或 `g_mode="max"` 取達最大獎勵者，且僅包含 $r > \min(r)$ 之樣本）與其餘樣本 $N$，最小化目標函數：

$$\mathcal{L}(u) = \text{logsumexp}(-s_G) + \text{logsumexp}(s_N) + \lambda \cdot \text{mean}\big((s - s_{\text{anchor}})^2\big)$$

以 Adam（`lr=0.03`、`steps=500`）優化並於每步後投影回單位球面 $u \leftarrow u / \|u\|_2$，最終回傳 $z_{\text{BLS}} = \sqrt{d} \cdot u$。正則係數 $\lambda$ 可固定給定，或依任務以對數二分搜尋校準至 $\cos(z_{\text{BLS}}, z_{\text{anchor}}) = \text{target\_cos}$（dense DMC 預設為 `0.95`）。

**關鍵設定摘要：**

| 項目 | 設定 |
|---|---|
| 凍結 FB Backbone | `walker`：RND 660k（T6.2）；`quadruped`：seed 3 step 220000（T6.5）；`point_mass_maze`：seed 2 step 840000（T6.5） |
| 離線推論樣本 | `dataset_transitions=100000`、`z_inference_steps=10000`、`seed=42`、`discount=0.98` |
| 評估協議 | 每個任務於 20 個評估環境（`eval_seeds=5..24`）同時評估錨點與 $z_{\text{BLS}}$ |

比較設定與預期結果將於第一次執行前補入本節。

## 結論

（待實驗完成後填寫）

## 結果

（待實驗完成後填寫）
