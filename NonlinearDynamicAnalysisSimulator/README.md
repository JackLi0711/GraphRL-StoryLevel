# NonlinearDynamicAnalysisSimulator

以 GraphLSTM 代理非線性動力分析的模擬器。`load_simulator.py` 從 checkpoint 資料夾讀 `training_args.json`、`norm_dict.json` 與 `Models/model_Best.pt` 載入模型。

## trained_GraphLSTM/

訓練好的 GraphLSTM checkpoint（每個約 40 MB）。這個資料夾被 `.gitignore` 排除，不在 repo 裡，需另外取得後放到 `NonlinearDynamicAnalysisSimulator/trained_GraphLSTM/`。

### 取得位置

checkpoint 是 TimeHistoryAnalysis 專案（GraphLSTM 的訓練程式）的訓練輸出，放在：

```
D:\TimeHistoryAnalysis_regular\Results\<資料集資料夾>\<checkpoint 時間戳>\
```

整個時間戳資料夾複製到 `trained_GraphLSTM/` 即可（`load_simulator.py` 只讀 `training_args.json`、`norm_dict.json`、`Models/model_Best.pt`）。訓練程式在同層的 `Time-History-Analysis/`（`train.py`、`inference.py`），訓練資料在 `D:\TimeHistoryAnalysis_regular\Data\`。

現存三個 checkpoint 的 `Models/model_Best.pt`、`training_args.json`、`norm_dict.json` 與上述來源逐位元相同（2026-12-09 以 md5 核對）。

| checkpoint | 來源資料夾（`Results\` 底下） | 訓練資料集 | data_num | 用途 |
|---|---|---|---|---|
| `2023_03_26__10_35_37` | — | — | — | 已不存在（TimeHistoryAnalysis 的 `Results\` 也沒有）；Tony 版本的 doNDA Run 所用 |
| `2024_11_07__07_17_12` | `..._MoreYFeature_MCE` | `..._MCE_0001-2000`、`..._MCE_2001-3000` | 3000 | PISA 階段的 doNDA Run 所用（程式已不再引用） |
| `2025_04_23__13_18_19` | `..._MoreYFeature_MCE_OpenSees` | `..._MCE_OpenSees_0001-2000`、`..._MCE_OpenSees_2001-3000` | 2000 | 僅出現在註解掉的路徑 |
| `2025_05_09__22_48_35` | `..._MoreYFeature_MCE_OpenSees` | 同上 | 2500 | 未複製到本 repo、程式未引用 |
| `2025_05_19__22_59_28` | `..._MoreYFeature_MCE_OpenSees` | 同上 | 3000 | **目前預設**（`train_PPO.py`、`get_scores_in_different_geometries.py`、`analyze_seismic_behavior.py`） |

各 checkpoint 被哪些關鍵 Run 使用，見 [開發歷程與關鍵 Run](../docs/development-history.md)。

資料集全名的共同前綴是 `Nonlinear_Dynamic_Analysis_WorldGM_TaiwanAdjustedMoreSection_MoreYFeature`（來源資料夾同樣省略前綴 `Nonlinear_Dynamic_Analysis_WorldGM_TaiwanAdjustedMoreSection`）。`2024_11_07` 起的四個 checkpoint 模型與訓練超參數相同（`target=acc_vel_disp_My_Mz_Sy_Sz`、`neglect_beam_My_Sz=True`、300 epoch、seed 731），差別只在資料集與 `data_num`。

完整設定以各 checkpoint 內的檔案為準，這裡不重抄：

- `training_args.json`：資料集（`dataset_name` + `other_datasets`）、模型與訓練超參數
- `data_paths.json`：train / valid / test 實際抽到的結構清單（比例 7：2：1）
- `record.log`、`Records/`：訓練過程的 loss 與準確度

### 資料量：2000 與 3000

- **2000**：主要用於 GraphLSTM 的論文。
- **3000**：主要用於 GraphRL 需要的 NRHA surrogate model，以更多資料換取更好的表現。`data_num` 為 3000 的 checkpoint（`2024_01_14`、`2024_11_07`、`2025_05_19`）都是用 MCE 資料集訓練。

`2025_04_23` → `2025_05_09` → `2025_05_19` 三者設定完全相同，只把 `data_num` 從 2000、2500 加到 3000。`2025_05_19` 在各項指標上都最好，因此成為預設：

| checkpoint | data_num | 最佳 valid loss | Disp（整段／峰值） | My（整段／峰值） | Mz（整段／峰值） |
|---|---|---|---|---|---|
| `2025_04_23` | 2000 | 0.003473 | 0.888／0.977 | 0.891／0.955 | 0.901／0.956 |
| `2025_05_09` | 2500 | 0.003465 | 0.897／0.978 | 0.899／0.959 | 0.910／0.961 |
| `2025_05_19` | 3000 | 0.001826 | 0.954／0.986 | 0.949／0.969 | 0.955／0.972 |

- valid loss 取自各 checkpoint 的 `record.log`。三者的 valid 集隨 `data_num` 不同，不是同一把尺。
- Disp、My、Mz 三欄是 `opensees_graph_inference_acc.txt`（`Time-History-Analysis/inference.py` 產生）在同一批 2000 個結構上的平均準確度：把圖中的振態特徵換成 OpenSees 算出的值後推論，「整段」是全歷時的準確度，「峰值」是峰值的準確度。
- 這 2000 個結構約有 2/3 落在各 checkpoint 自己的訓練集，不是保留集上的比較，只能當趨勢參考。

### 資料集命名

資料集與來源資料夾名稱由以下幾段組成：

- **斷面池**
  - `TaiwanSection`：台灣常用斷面，梁柱各 9 種（Tony 使用）
  - `TaiwanMoreSection`：台灣常用斷面，梁柱各 15 種（TimeHistoryAnalysis `sections.py` 的 `SECTION_DATASET[0:8]+[15:20]`；接手初期使用）
  - `TaiwanAdjustedMoreSection`：台灣常用斷面，梁柱各 15 種（`SECTION_DATASET[0:14]`；接手後主要使用，現存 checkpoint 都是這個）
- **`MoreYFeature`**：`graph.y` 補上 momentY（6）、shearZ（6），edge feature 由 18 增為 18 + 12 = 30
- **地震強度**
  - 設計基準地震：`BSE-1`（Tony 準備）、`DBE`（接手後準備）
  - 最大考量地震：`BSE-2`（Tony 準備）、`MCE`（接手後準備）
- **`OpenSees`**：圖中原本由 PISA3D 產生的振態，改用 OpenSees 算出的振態（mode shapes）。`MCE` 與 `MCE_OpenSees` 的差別就在這裡；`2025_*` 的 `opensees_graph_inference_acc_diff.txt` 換成 OpenSees 振態前後的準確度相對差平均約 1e-7、最大不到 0.001，也印證這批資料的圖本來就是 OpenSees 振態
- **`0001-2000`、`2001-3000`**：同一批資料分段產生的結構編號範圍，訓練時以 `dataset_name` + `other_datasets` 合併

`Results\` 底下的資料夾名稱是事後整理的，與 `training_args.json` 內的 `ckpt_dir`、`dataset_name` 不一定一致（例如 `TaiwanSection_DBE1000+MCE1000` 裡的 checkpoint，`dataset_name` 是 `TaiwanSection_BSE-1`／`BSE-2`）。以 `training_args.json` 為準。

### TimeHistoryAnalysis 的其他 checkpoint

`Results\` 另有 9 個較早的 checkpoint，GraphRL 未使用，列出供查：

| 來源資料夾 | checkpoint | target | data_num | 備註（`training_args.json` 的 `comment`） |
|---|---|---|---|---|
| `TaiwanSection_DBE1000+MCE1000` | `2023_07_11__22_49_23`、`2023_07_16__11_06_12` | `acc_vel_disp_Mz_Sy` | 2000 | 較小的模型（hidden 64、1 head），地震輸入取平均或第一維 |
| `TaiwanSection_DBE1000+MCE1000` | `2023_07_20__15_43_32`、`2023_07_20__22_46_09` | `acc_vel_disp_Mz_Sy` | 2000 | 加大模型；RelAcc／AbsAcc |
| `TaiwanMoreSection_MCE` | `2023_12_05__19_09_23` | `acc_vel_disp_Mz_Sy` | 2000 | 15 種斷面，220 epoch，接續預訓練 |
| `TaiwanAdjustedMoreSection_MCE` | `2024_01_12__14_48_26`、`2024_01_14__00_07_29` | `acc_vel_disp_Mz_Sy` | 2000、3000 | 15 種調整後斷面，尚無 `MoreYFeature` |
| `TaiwanSection_MoreYFeature_DBE1000+MCE1000` | `2024_08_20__15_54_56`、`2024_08_20__16_51_02` | `acc_vel_disp_My_Mz_Sy_Sz` | 2000 | 首批 `MoreYFeature`；`neglect_beam_My_Sz` 分別為 False／True |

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
