# GraphRL Story-Level Design

以圖神經網路搭配強化學習進行鋼構架樓層級斷面設計：從過大的初始斷面出發，
逐步降級各樓層構件群組，在滿足規範檢核的前提下最小化材料用量。

## Language

### 設計問題

**Testing Geometry**:
所有測試共用的固定結構：4×4 跨、6 層、跨距 6000/8000 mm、樓高 3200 mm。
訓練用的結構是隨機取樣的，測試用的不是。
_Avoid_: test case, benchmark, 測試結構

**Saving Ratio**:
節材比例，`(initial_volume - current_volume) / initial_volume`，可在 Rollout 的任一 Design Step 計算。
單一測試點或一個 Rollout 的 Saving Ratio 指的是其最終設計（最後一個通過檢核的設計）的值。
與獎勵函數的設計無關，因此可跨 Run 比較。
_Avoid_: score, reward, performance

**Rollout**:
以某個 Run 訓練完的模型，在某個結構上以 greedy 策略從初始斷面一路設計到終止的一次完整過程。
與訓練時的 episode 不同：Rollout 不更新模型，且只在訓練結束後進行。
_Avoid_: inference, episode, test

**Design Step**:
Rollout 中的一步：代理人選定一個樓層構件群組降級一級，接著進行結構分析與規範檢核。
_Avoid_: timestep, iteration, action

**Rejected Step**:
未通過規範檢核的 Design Step。它會終止 Rollout，且其降級被撤銷：最終設計是它之前那一步的設計。
一個 Rollout 至多只有一個 Rejected Step（必為最後一步）；若所有群組都降到最小斷面仍通過，則沒有 Rejected Step。
_Avoid_: failed episode, invalid action

**Action Preference**:
代理人在一個 Design Step 對每個樓層構件群組的偏好程度，是總稱。
PPO 的 Action Preference 是動作機率（softmax）；DQN 的是 Q 值。兩者不可互換，也不可直接比較數值。
_Avoid_: probability（當指 DQN 時）, score, attention

**NDA**:
非線性動力分析（Nonlinear Dynamic Analysis）。啟用時（Run 名稱含 `doNDA`），每個 Design Step 除了規範檢核，
還以 GraphLSTM 模擬器預測結構在 MCE 地震歷時下的反應，檢核平均與峰值層間位移角及塑鉸，並把這些反應納入特徵與獎勵。
地震為雙向輸入：FN（fault normal，台灣測站為 EW 分量）施加於 X 向、FP（fault parallel，NS 分量）施加於 Z 向。
模擬器 checkpoint 與地震方向對應見 `NonlinearDynamicAnalysisSimulator/README.md`。
_Avoid_: dynamic check, 時歷分析

**Testing Point**:
訓練期間，每隔固定的訓練 episode 數，以 greedy 策略進行的一次測試（一個 episode）。
測試結構由環境設定決定：`structure_shape=random` 時才是 Testing Geometry；`fixed`、`small_random` 時是環境內建的 3×3 跨、3 層結構。
與 Rollout 不同：Testing Point 發生在訓練過程中。
_Avoid_: test step, evaluation, 測試回合

### 訓練紀錄

**Run**:
一次完整的訓練執行。其身分是檔案系統路徑；訓練參數中記下的輸出路徑只是訓練當下的位置，通常已經過時（見 ADR-0002）。
日常用語與工具名稱中的「checkpoint」就是指 Run（例如 checkpoint index）；但 Run 資料夾裡的模型權重檔（.pt）不是 Run。
_Avoid_: experiment, model, trial

**Filing**:
訓練結束後，人工把 Run 從預設輸出目錄搬進分類資料夾的動作。
未經此動作的 Run 稱為 Unfiled，不代表它比較舊或比較不重要。
_Avoid_: archiving, sorting, 整理

**Purpose**:
一個 Run 的意圖，由所在資料夾決定：
Experiment（調參的 trial-and-error）、Reproduction（benchmark）、Unfiled（尚未 Filing）。
_Avoid_: category, type, tag

**Operator**:
執行該 Run 的環境，格式為「地點-人」。在 V100 或 RTX3080 上訓練者為 Server-{人}，
人名取自資料夾後綴（無後綴者為 Jack）；Unfiled 者依年份推定，2026 年以前為 Kyle、2026 年（含）以後為 Jack（見 ADR-0003）。
在 RTX4080 上訓練者一律為 Local-Jack；無法辨識的機器為 Unknown-{人}。
_Avoid_: author, owner, user

**Note**:
事後對 Run 加上的附註與星號（0–3，表示重要性），與 Run 本身的資料分開保存。
與訓練當下寫下的 comment 是不同的東西：comment 描述「這次訓練做了什麼設定」，Note 記錄「看完結果之後的判斷」。
_Avoid_: comment, remark, 註解

**Convergence Gap**:
一個 Run 的最佳 Saving Ratio 減去最後一個測試點的 Saving Ratio。
用以量測訓練穩定度；大於 0.1 視為未收斂（見 ADR-0001）。
_Avoid_: overfitting, variance
