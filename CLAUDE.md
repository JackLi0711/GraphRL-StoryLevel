# CLAUDE.md — GraphRL_StoryLevel

以強化學習做 RC 建築的樓層斷面最佳化：以圖神經網路表示結構，agent 逐步縮減樓層斷面
（Design Step），每步以 OpenSees 反應譜分析（可加 GraphLSTM 非線性動力分析，NDA）檢核，
目標是節省材料量。演算法有 Double DQN（含 Dueling）、PPO、Option-Critic（OC）。
開發脈絡與被 manuscript／碩論引用的關鍵 Run 見 `docs/development-history.md`。

## 環境與執行

- Python 用 conda 環境 `pytorch`（唯一同時裝了 torch、torch_geometric、openseespy 的環境，已裝 pytest）；所有指令與測試的 cwd＝repo 根目錄。
- 訓練：`train.py`（DQN）、`train_PPO.py`、`train_OC_m4.py`（OC）；推論：`inference.py`、`inference_PPO.py`、`inference_OC.py`。
- 測試（不跑 OpenSees、不讀 `Results/`）：
  - `python -m pytest tools/checkpoint_index/tests tools/rollout_demo/tests`
  - checkpoint index 與 Rollout 展示頁的 jsdom 測試：在各自的 `tests/` 底下 `npm test`
- 縮短版 Run（真環境、10 回合）用來確認訓練、Testing Point、存檔正常產出，不取代測試。

## 架構地圖

- `RL/` — agent（`agent_DQN`／`agent_PPO`／`agent_OC*`）、環境（`environment.py`）、模型（`model.py`）、replay／rollout buffer、紀錄（`record.py`）、Rollout 產生器（`rollout.py`）。
- `Structure/` — 結構模型、斷面表、OpenSees 分析（`opensees.py`）、規範檢核（`check.py`、NDA 用的 `check_nda.py`）。PISA 是早期的分析器，已由 OpenSees 取代。
- `NonlinearDynamicAnalysisSimulator/` — GraphLSTM 模擬器與地震歷時；各 checkpoint 的訓練資料見該資料夾 README。
- `Visualization/` — 各演算法的訓練曲線繪圖與設計過程視覺化。
- `tools/checkpoint_index/` — 掃 `Results/` 產生 Run 一覽頁（best、引用標記）。
- `tools/rollout_demo/` — 把 Rollout 匯出成 JSON，供口試展示頁播放（ADR-0004）。
- `docs/` — `development-history.md`（開發階段與關鍵 Run）、`adr/`、`agents/`（skill 設定）。

## 慣例

- 全程繁體中文（台灣用語）；程式識別名、檔名、指令與 `CONTEXT.md` 的英文術語（Run、Testing Point、Saving Ratio、Rollout、Design Step…）照原樣。
- Commit message 的標題與內文也用繁體中文；識別名、檔名、指令、issue 編號照原樣。
- Commit trailer 必含 `Co-Authored-By: Claude <模型> <noreply@anthropic.com>`，`<模型>` 如實填當下使用的模型。
- `Results/` 不進 git。Run 的身分就是它的路徑（ADR-0002）；既有 Run 目錄中的檔案一律不改、不改名。
- 被引用的關鍵 Run 在 issue／PR 裡寫成「Run 11」，不寫「#11」——GitHub 會把 `#11` 連到同號的 issue。
- 暫存檔、草稿、審查紀錄放 repo 根的 `.scratch/<主題>/`（已 gitignore），不必在收尾時清空。

## 開發流程閘門

每條都帶觸發條件，不符觸發就不必做。

- **非瑣碎改動** → 先切 feature branch；PR 的 base 一律是 `main`（`mcts`、`muzero`、`viper` 是另外的研究分支，不當 base）。
- **切片的文件** → spec 與 tickets 以 GitHub issue 為正本；`.scratch/<主題>/` 放鏡像（`spec.md`、`tickets/`）、`grilling.md` 與審查紀錄，並以 `README.md` 記進度。長期有效的結論寫進 `CONTEXT.md`、`docs/adr/`、`docs/development-history.md`，不另開 `docs/slices/`。
- **關了一張票** → 當下更新該主題 `README.md` 的進度與 `tickets/` 鏡像。
- **Codex review 跑在兩個時機**，不是跟著 commit 跑：① spec／tickets 寫好之後、動工之前；② 發 PR 之後，以 PR 完整內容為單位。兩者都只審不改，給完整範圍與 base。
- **Claude 與 Codex 都要完整 review，不預先分工**——不要在 prompt 裡指定它「只看某某面向」，那只會拿回你已經想到的東西。
- **每張票做完、commit 前** → 跑 `mattpocock-skills:code-review`（Standards／Spec 兩軸：本 repo 的程式規範、該票 issue 與父 spec）。修掉 findings 或寫明不修的理由再 commit；修 review 產生的新 commit 本身未被 review，跨檔案搬移尤其容易留尾巴，值得再跑一次。
- **改到關鍵邏輯**（best 選取、Saving Ratio、更新條件、權重載入與轉換、最終設計的撤回）→ 自己做突變驗證：故意改壞，確認有測試變紅；沒有就補測試。補完才可以說「有測試守護」。
- **宣稱「既有失敗」** → 必須 `git stash` 實證，不接受口頭免責。
- **merge 之前、所有 review 都跑完之後** → 拿 spec＋tickets＋diff 核對 `CONTEXT.md`、`docs/adr/`、`docs/development-history.md` 是否仍正確。事實錯誤直接改；「該寫而沒寫」列清單交給使用者。文件與程式碼同一個 PR 進 `main`。

## 陷阱

修掉一條就刪一條。

- `RL/agent_OC.py`、`RL/agent_OC_m3.py` 目前跑不起來（舊 OC 呼叫不存在的方法；m3 解包模型輸出的數量不符）。退役見 #8。
- `RL/new_strategy.py` 從 `check.get_response` 解包 3 個值，但它只回傳 2 個。
- `inference.py` 不讀 Run 的訓練參數（`train_args.json`），改用自己的預設值。
- OC 的既有 Run（m4，含 Run 11、Run 12）權重是舊格式（每個 option 各一個 actor），現行 OC 無法直接載入。修正見 #14。

## Agent skills

### Issue tracker

Issue 追蹤在 GitHub Issues（`JackLi0711/GraphRL-StoryLevel`），操作走 `gh` CLI。見 `docs/agents/issue-tracker.md`。

### Triage labels

沿用五個標準角色標籤，標籤字串與角色名稱相同。見 `docs/agents/triage-labels.md`。

### Domain docs

單一 context：repo 根的 `CONTEXT.md` 與 `docs/adr/`。見 `docs/agents/domain.md`。
