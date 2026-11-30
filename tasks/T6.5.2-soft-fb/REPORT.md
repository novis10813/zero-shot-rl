# T6.5.2-soft-fb：以 Soft FB 預訓練的 BFM，在三個環境的 zero-shot 表現與 FB 相比如何

## 背景

T6.2 與 T6.5 使用凍結的 FB backbone 搭配確定性政策進行測試時 $z$ 搜尋（CEM、CMA-ES、LoLA）。Soft FB（Bagatella et al., 2026, arXiv:2602.06769）則訓練最大熵（maximum-entropy）版本的 FB，透過隨機政策與熵評論家（entropy critic）捕捉具備多樣性的隨機行為族。本任務實作 Soft FB 作為新的預訓練 baseline，供後續 ANFIS 與 $z$ 搜尋方法在標準 zero-shot RL 與一般效用（general utility）設定下比較。

## 方法

實作論文 Section 4（Eq. 4–10）的隱式 Soft FB（Implicit Soft FB，不含 flow-matching 佔用模型 $\text{SFB}_{\text{flow}}$ 與一般效用零階搜尋）：

- **任務嵌入重新參數化與取樣（Eq. 6）**：訓練時 $z$ 取樣自單位球內部（$\|z\| \in (0, 1)$，方向取標準常態正規化、半徑 $r \sim \text{Uniform}(0, 1)$），`z_mix_ratio` 混入的目標嵌入 $B(s)$ 亦正規化並乘以 $r \sim \text{Uniform}(0, 1)$；溫度係數為 $(1 - \|z\|)$。測試時若收到本 repo 慣例的 $\sqrt{d}$ 正規化 $z$（$\|z\| > 1$），內部自動縮放至設定檔鍵值 `eval_z_norm`（預設 `1.0`）。
- **FB 表徵損失（Eq. 7）**：沿用雙網路 $F_\theta$ 與 $B_\phi$ 及其 Polyak 目標網路，次狀態動作 $a_{t+1} \sim \pi_\psi(\cdot \mid s_{t+1}, z)$ 由隨機政策取樣，並加上 $B_\phi$ 的正交正規化損失；雙網路 Q 值預設以平均（mean）聚合。
- **熵評論家 $Q_{\mathcal{H},\eta}(s, a, z)$（Eq. 8）**：採用與 $F_\theta$ 相同架構的雙網路與 Polyak 目標網路，輸出純量以估計折扣熵總和 $\gamma(\bar{Q}_{\mathcal{H},\eta}(s_{t+1}, a_{t+1}, z) - \log \pi_\psi(a_{t+1} \mid s_{t+1}, z))$。
- **隨機政策 $\pi_\psi(\cdot \mid s, z)$（Eq. 9–10）**：以可學習標準差的 squashed Gaussian 參數化，透過重參數化技巧最小化 $(1 - \|z\|)[\log \pi_\psi(a \mid s, z) - Q_{\mathcal{H},\eta}(s, a, z)] - F_\theta(s, a, z)^\top z$。
- **環境與資料集**：與 T6.5 相同，使用 ExORL RND 100k 資料集於 `walker`、`quadruped` 與 `point_mass_maze` 三個環境。

比較設定、訓練設定與預期結果將於第一次執行前補入本節。

## 結論

（待實驗完成後填寫）

## 結果

（待實驗完成後填寫）
