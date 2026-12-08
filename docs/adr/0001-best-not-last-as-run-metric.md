# 以 best 而非 last 作為 Run 的代表指標

一個 Run 的 `testing_record.txt` 是逐測試點的陣列（長度 20 至 1200 不等），
必須挑一個數字代表整個 Run 才能排序與比較。我們選 **best**（最佳 Saving Ratio），
因為 best 的權重正是實際會拿去做 inference 的權重（新 Run 為 `model_BestSavingRatio.pt`，
舊 Run 為 `model_HighestScore.pt`，見下方 Consequences），best 有操作意義。

## Considered Options

取 **last**（最後一個測試點）是更直覺的選擇，也是多數 RL 論文的慣例。
我們沒有採用，因為在現有 81 個 Run 上，兩種取法會排出不同的名次：
best 與 last 的差距平均 0.100、最大 0.380，前五名會換人。

## Consequences

單看 best 會把訓練不穩定性藏起來，因此 **best 必須永遠與 last 及
Convergence Gap 一起呈現**，gap > 0.1 標記為未收斂。這個 gap 本身帶有資訊：
初步觀察 DQN 系的 gap 在 0.003~0.025，OC 系可達 0.341，
亦即「OC 訓練較不穩定」是可量化的，只取 best 會看不到。

### 存下的 best 權重改依 Saving Ratio 選（#9）

上面說 `model_HighestScore.pt` 就是 best 的權重，但舊程式其實是依**獎勵分數**選它，
而且 5 個 agent 有 4 種算法。改用共用訓練模組（`RL/training.py`）之後：

- best 權重＝Saving Ratio 最高的 Testing Point（同分取較早，與 checkpoint index 一致），
  存成 `model_BestSavingRatio.pt`；檔名直接說明選法。
- 快照每 100 個訓練 episode 存一份 `model_Episode{N}.pt`；
  不再存 `model_MinimumUsage.pt`（與 best 重複）與 `model_HighestSingleScore.pt`。

過去依獎勵分數選也沒出錯，是因為兩個條件剛好同時成立：Testing Point 的初始材料量固定，
而且獎勵就是節省的材料量，所以「分數最高」等同「Saving Ratio 最高」。
81 個 OpenSees_RSA Run 中有 79 個兩者落在同一個 Testing Point 或同值；換一種獎勵設計兩者就會分開。

例外：2 個 OC Run 的 `model_HighestScore.pt` 不是 Saving Ratio 最高的 Testing Point 的權重
（Saving Ratio 最大差 0.042）。既有 Run 的檔案不改；讀取 best 權重時先找新檔名、再退回
`model_HighestScore.pt`（查找邏輯見 #12），退回只保證能載入，不保證對應 checkpoint index 顯示的 best。
