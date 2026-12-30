# NonlinearDynamicAnalysisSimulator

以 GraphLSTM 代理非線性動力分析的模擬器。`load_simulator.py` 從 checkpoint 資料夾讀 `training_args.json`、`norm_dict.json` 與 `Models/model_Best.pt` 載入模型。

## trained_GraphLSTM/

訓練好的 GraphLSTM checkpoint（每個約 40 MB）。這個資料夾被 `.gitignore` 排除，不在 repo 裡，需另外取得後放到 `NonlinearDynamicAnalysisSimulator/trained_GraphLSTM/`。

每個 checkpoint 的訓練資料集、資料集命名的意義、資料量比較，以及 GraphRL 沒用到的其他 checkpoint，正本在 [Time-History-Analysis 的 README](https://github.com/JackLi0711/Time-History-Analysis/blob/main/README.md)（本機：`D:\TimeHistoryAnalysis_regular\Time-History-Analysis\README.md`）。這裡只記 GraphRL 用到的部分。

### 取得位置

checkpoint 是 Time-History-Analysis 的訓練輸出。把整個時間戳資料夾從下列位置複製到 `trained_GraphLSTM/`，時間戳保持不變：

```
D:\TimeHistoryAnalysis_regular\Results\<資料集資料夾>\<checkpoint 時間戳>\
```

`<資料集資料夾>` 省略共同前綴 `Nonlinear_Dynamic_Analysis_WorldGM_TaiwanAdjustedMoreSection_`：

| checkpoint | 資料集資料夾 | 資料量 | 用途 |
|---|---|---|---|
| `2023_03_26__10_35_37` | — | 2000 | Tony 版本的 doNDA Run 所用。本機沒有，但可從 GraphLSTM 公開 repo 的 git 歷史取回，見正本的「論文使用的 checkpoint」 |
| `2024_11_07__07_17_12` | `MoreYFeature_MCE` | 3000 | PISA 階段的 doNDA Run 所用（程式已不再引用） |
| `2025_04_23__13_18_19` | `MoreYFeature_MCE_OpenSees` | 2000 | 僅出現在註解掉的路徑 |
| `2025_05_19__22_59_28` | `MoreYFeature_MCE_OpenSees` | 3000 | **目前預設**（`train_PPO.py`、`get_scores_in_different_geometries.py`、`analyze_seismic_behavior.py`） |

- 資料量是整個資料集的大小，再依 7:2:1 切成訓練／驗證／測試。
- `2024_11_07` 起的 checkpoint 都用 MCE（最大考量地震）資料集訓練：GraphRL 的使用情境需要涵蓋非線性行為，且地震後有殘餘位移的樣本原本太少，模型學不到；地震強度到 MCE，這兩類反應都會增加。詳見正本的「資料量的影響」。
- 現存三個 checkpoint 的 `Models/model_Best.pt`、`training_args.json`、`norm_dict.json` 與來源逐位元相同（2026-12-29 以 md5 核對）。
- 各 checkpoint 被哪些關鍵 Run 使用，見 [開發歷程與關鍵 Run](../docs/development-history.md)。

## Ground motion

雙向地震的方向對應（FN：fault normal，斷層垂直向；FP：fault parallel，斷層平行向）：

| | 第一分量 | 第二分量 |
|---|---|---|
| GraphLSTM | `graph.ground_motion_1` → FN → X 向 → `graph.y[:, :, 0]` | `graph.ground_motion_2` → FP → Z 向 → `graph.y[:, :, 1]` |
| GraphRL | EW → FN → X 向 | NS → FP → Z 向 |

- 每筆地震是一個資料夾，內含 `<名稱>_FN.txt` 與 `<名稱>_FP.txt`（第 2 欄為加速度）。
- **EW／NS → FN／FP**：台灣測站（TAP3）的原始紀錄在 `ground_motions/INMOST_TAP3_Records/`，欄位為 Time、U、N、E（gal）；轉成 `GroundMotions_INMOST_TAP3/RankXXX/` 時，E 分量存為 `_FN.txt`、N 分量存為 `_FP.txt`，數值乘 10（gal → mm/s²）。以 `Rank001` 核對：FN 與 E、FP 與 N 的相關係數皆為 1.0000，峰值比皆為 10。
- **FN → X 向**：`load_simulator.py` 的 `_read_ground_motion_text_from_folder` 依 `os.listdir` 的順序把第一個檔當 `gm1`（前 10 欄，X 向）、第二個當 `gm2`（後 10 欄，Z 向）。程式沒有明寫 FN／FP，而是靠檔名排序 `_FN.txt` 在 `_FP.txt` 前面；新增地震資料時須維持這個命名。
- `analyze_seismic_behavior.py` 也依此對應：`gm_X_name` 為 FN 檔、Z 向以 `replace("FN", "FP")` 取得，並把 `ground_motion_1`、`ground_motion_2` 分別加到 `graph.y[:, :, 0]`、`graph.y[:, :, 1]`。
