# NonlinearDynamicAnalysisSimulator

以 GraphLSTM 代理非線性動力分析的模擬器。`load_simulator.py` 從 checkpoint 資料夾讀 `training_args.json`、`norm_dict.json` 與 `Models/model_Best.pt` 載入模型。

## trained_GraphLSTM/

訓練好的 GraphLSTM checkpoint（每個約 40 MB）。這個資料夾被 `.gitignore` 排除，不在 repo 裡，需另外取得後放到 `NonlinearDynamicAnalysisSimulator/trained_GraphLSTM/`。

| checkpoint | 訓練資料集 | data_num | 用途 |
|---|---|---|---|
| `2023_03_26__10_35_37` | — | — | 已不存在；Tony 版本的 doNDA Run 所用 |
| `2024_11_07__07_17_12` | `..._MCE_0001-2000`、`..._MCE_2001-3000` | 3000 | PISA 階段的 doNDA Run 所用（程式已不再引用） |
| `2025_04_23__13_18_19` | `..._MCE_OpenSees_0001-2000`、`..._MCE_OpenSees_2001-3000` | 2000 | 僅出現在註解掉的路徑 |
| `2025_05_19__22_59_28` | `..._MCE_OpenSees_0001-2000`、`..._MCE_OpenSees_2001-3000` | 3000 | **目前預設**（`train_PPO.py`、`get_scores_in_different_geometries.py`、`analyze_seismic_behavior.py`） |

各 checkpoint 被哪些關鍵 Run 使用，見 [開發歷程與關鍵 Run](../docs/development-history.md)。

資料集全名的共同前綴是 `Nonlinear_Dynamic_Analysis_WorldGM_TaiwanAdjustedMoreSection_MoreYFeature`。現存三個 checkpoint 的模型與訓練超參數相同（`target=acc_vel_disp_My_Mz_Sy_Sz`、300 epoch、seed 731），差別只在資料集與 `data_num`。

完整設定以各 checkpoint 內的檔案為準，這裡不重抄：

- `training_args.json`：資料集（`dataset_name` + `other_datasets`）、模型與訓練超參數
- `data_paths.json`：train / valid / test 實際抽到的結構清單

## 待補

- `MCE` 與 `MCE_OpenSees` 兩批資料的差別（產生資料的分析程式？）
- `2025_04_23` 為何只用 2000 筆，`2025_05_19` 取代它的原因
- checkpoint 的取得位置
