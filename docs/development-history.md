# 開發歷程與關鍵 Run

記錄本專案從接手至今的開發脈絡，以及各階段被 manuscript、碩論引用或值得保留的關鍵 Run，
讓之後的人能從論文中的數字找回對應的 Run，並理解每個設計決定的來由。

`Results/` 被 `.gitignore` 排除，Run 本身不在 repo 裡；這份文件只記錄路徑與引用值。
用語（Run、Testing Geometry、NDA 等）見 [CONTEXT.md](../CONTEXT.md)。

## 開發脈絡

下列各階段依時間排列。「資料夾」皆相對於 `Results/`。commit 只標得出明確對應者。

### 1. 前任開發者 Tony 的版本

- 斷面池：梁、柱各 9 種（`Structure/sections.py` 的第 1–9 種）。
- 結構分析：PISA3D。
- 修正部分參數後的紀錄存於 `AdjustedSections/`，其最佳結果被 Tony 的碩論引用（見下方 #1、#2）。
- Tony 時期的程式碼不在本 repo 的 git 歷史中；第一個 commit `d2d2feb`（2024-03-02）已是接手後的版本。

Tony 由 2D 到 3D、由固定形狀到隨機形狀逐步推進，最後才改為樓層級（story-level）設計。
下表的 Run 名稱取自當時的 `ckpt_dir`（`Results/` 底下）；除最後兩列（即 `AdjustedSections/` 的 #1、#2）外，資料夾皆已不在本機，只留下訓練參數與訓練時間。

| 階段 | Run | 回合（訓練 + 測試） | 訓練時間 | 與其他列不同的參數 |
|---|---|---|---|---|
| 2D Fixed | `2023_02_06__23_16_14__fix_shape_300_epoch_buffer_3000_batch_size_256` | 300 + 300 | 19 hr | `num_epoch=300`、`batch_size=256`、`test_frequency=1` |
| 2D Random | `2023_02_08__07_54_37__random_shape_500_epoch_buffer_3000_batch_size_256` | 500 + 100 | 35.5 hr | `num_epoch=500`、`batch_size=256` |
| 3D Fixed | `2023_03_05__22_56_53__3d_fixed_shape_epoch_200_buffer_3000_batch_size_192_gamma_099` | 200 + 40 | 37.5 hr | `num_epoch=200`、`batch_size=192`、`structure_shape='fixed'` |
| 3D Small random | `2023_03_11__21_37_52__3d_small_random_shape_epoch_300_buffer_3000_batch_size_192_gamma_099` | 300 + 60 | 79.5 hr | `num_epoch=300`、`batch_size=192`、`structure_shape='small_random'`、接續 `2023_03_10__20_42_54__3d_small_random_shape_…` 的 checkpoint 訓練（`pretrained_ckpt_dir`） |
| 3D Random | `2023_03_31__15_56_39__3d_random_shape_addYfeature_epoch_300_buffer_3000_batch_size_256_gamma_099` | 300 + 60 | 63.5 hr | `num_epoch=300`、`batch_size=256`、`structure_shape='random'`、`add_structure_geometry=True` |
| 3D Random（story-level） | `2023_05_06__10_26_07__3d_storyLevel_random_shape_…`（#1） | 300 + 60 | 4 hr | 同上，另 `add_experience_frequency=1`、`ground_motion_number=11` |
| 3D Random（story-level, doNDA） | `2023_05_06__14_31_48__3d_storyLevel_random_shape_doNDA_…`（#2） | 300 + 60 | 5.5 hr | 同上，另 `do_nonlinear_dynamic_analysis=True` |

- 各列共同參數：`buffer_size=3000`、`hidden_dim=100`、`lr=1e-05`、`num_layers=3`、`synchronize_steps=50`、`update_frequency=1`；除最後兩列外 `add_experience_frequency=5`；3D 各列 `gamma=0.99`；除 2D Fixed 外 `test_frequency=5`。
- 3D Random 起的參數都記有 `graph_lstm_dir=…/2023_03_26__10_35_37`，但只有 doNDA 那列實際啟用 NDA。
### 2. 接手後修正 bug，表現變差

- `Structure/check.py` 的強柱弱梁檢核原本為
  `reduced_stress = np.minimum(Puc/Ag, 0.3*YIELDING_STRESS)`。
  這個 0.3 上限是為了減少模型因此檢核而失敗所加，沒有規範依據（原註解亦寫明「0.3我自己訂的」）。
  修正為 `reduced_stress = torch.abs(Puc / Ag)`。修正早於 git 歷史，`d2d2feb` 已是修正後的版本。
- 修正後模型表現變差，因此嘗試了多種方法：
  - `NewStrategy/`：改變降級斷面的策略，處理 local minimum（`d2d2feb`、`07714b2`，2024-03）。
  - `AdjustedMoreSections_MaterialReward/`：以材料用量為獎勵。
  - `AdjustedMoreSections_NewReward/`：其他獎勵設計。

### 3. 擴充斷面池、參考 Hayashi & Ohsaki，表現回升

- 斷面池擴充為梁、柱各 15 種：`Structure/sections.py` 定義第 1–9 種，並以 `from Structure.sections_more import *` 匯入 `Structure/sections_more.py` 的第 10–15 種。之後的紀錄都在 `AdjustedMoreSections/` 底下。
- 參考 Hayashi & Ohsaki (2022)，在程式中加入其模型架構與方法作為選項（`32ec9a2`，2024-08-06；程式中稱為「Japan」，如 `JapanDeepQAgent`）：

  > Kazuki Hayashi, Makoto Ohsaki (2022). Graph-based reinforcement learning for discrete cross-section optimization of planar steel frames. *Advanced Engineering Informatics*, 51, 101512. ISSN 1474-0346. DOI: [10.1016/j.aei.2021.101512](https://doi.org/10.1016/j.aei.2021.101512)

- 原始程式 fork 於 [JackLi0711/GraphRL-2DFrame](https://github.com/JackLi0711/GraphRL-2DFrame)（上游 [kazukihayashi/Graph_RL_Frame](https://github.com/kazukihayashi/Graph_RL_Frame)，本機為 `D:\GraphRL_Frame_GitHub`）。
  在其 2D 平面構架環境上，把各項設定逐一由 Japan 換成 Taiwan 做對照（自 2024-04 起）：
  斷面池（`--section_type`：`Japan`／`Taiwan_OldSections`／`Taiwan_AdjustedMoreSections`）、強柱弱梁檢核（`--code_type`）、
  loss 計算（`--loss_type`）、獎勵（Original／Volume）與超參數（如 buffer 1000 vs 3000、batch 32 vs 256）。
  各實驗的 checkpoint 在該 repo 的 `result/`（被 `.gitignore` 排除，只在本機），資料夾名稱即所用設定的組合，
  例如 `Dec_JapanSection_OriginalReward_JapanLoss_JapanCOF_JapanHyperparameters_Episode5000_v100`；`result/Paper_Result/` 是作者隨上游程式附上的訓練模型（`trained_model_FrameEnv_dec`／`_inc`，與上游 `f33f1a7` 的檔案相同）。
- 本團隊自己的模型（Run 名稱中的 `TaiModifiedModel`，Tai 指台灣團隊，相對於日本研究者的模型；演算法為 Double DQN）在 `077f906`（2024-10-07）於 `RL/model.py` 移除 BatchNorm 層、Q-network 只保留一層 linear 後，表現顯著回升。

### 4. 逐步放寬結構形狀

確定斷面池後，依序在三種形狀上確認訓練表現（定義見 `RL/environment.py` 的 `structure_shape`）：

| 形狀 | 資料夾 | 跨數 | 跨距 | 層數 |
|---|---|---|---|---|
| `fixed` | `AdjustedMoreSections/FixedShape/` | 3×3 | 固定（7/11/14 m、12/8/10 m） | 3 |
| `small_random` | `AdjustedMoreSections/SmallRandomShape/` | 2–4 | 5–14 m | 2–4 |
| `random` | `AdjustedMoreSections/RandomShape/` | 2–6 | 6–8 m | 見程式 |

`random` 才是真正要的設計空間。RandomShape 在 PISA 上訓練得起來的里程碑見下方 #3、#4（`RandomShape/PISA/`）。

### 5. 結構分析軟體從 PISA 換成 OpenSees

PISA 只能在 Windows 上執行，模型訓練無法搬到 Linux server，大幅限制了迭代速度，因此改用 OpenSees（`opensees.py` 最早於 `2e5b127` 加入）。紀錄在 `RandomShape/OpenSees/`（靜力分析）。

### 6. 靜力分析換成反應譜分析

為貼近實務做法，改以反應譜分析（CQC）進行設計檢核（`a2bfcb7`，2025-03-31）。紀錄在 `RandomShape/OpenSees_RSA/`。manuscript 引用的結果見下方 #5、#6。

### 7. 更換 RL 演算法：DDQN → PPO → OC

2025-12-30 的會議盤點現況並訂出路線圖，各步驟的完成日（會議紀錄）、程式與對應的 Run 如下。
Run 皆在 `RandomShape/OpenSees_RSA/` 底下，對應關係由 Run 的訓練參數、輸出檔與 log 判斷。

| 步驟 | 完成日 | 程式（commit） | 對應 Run |
|---|---|---|---|
| 0. DDQN | 2025-12-30 前 | `RL/agent_DQN.py`（Double Q-learning 自 `d2d2feb` 即有） | `TaiModifiedModel`（#3–#6）；`DQN_Experiment_Jack/` 的 `DouDQN`（#7、#8） |
| 1. Dueling DDQN | 2025-12-30 前 | `--model_type Dueling`，首次 commit 於 `20b2adc`（2026-02-20） | `DQN_Experiment_Jack/` 的 `DuelDouDQN`（2026-01-13、01-17、02-14） |
| 2／3a. PPO（discrete actor-critic：π(a\|s)、V(s)） | 2026-03-17 | `RL/agent_PPO.py`，`20b2adc`（2026-02-20）、推論 `c29c5f8`（2026-03-17） | 2026-02-03 起的 PPO Run；#9、#10 |
| 3b. 多個 intra-option policy：π_ω(a\|s) | 2026-04-07 | `RL/agent_OC.py`（舊版，已於 issue #8 退役；與現行同名檔不同），`564aca0`（2026-04-07）、`37fcb55`（2026-05-02） | 2026-03-31 至 04-22，共 13 個 |
| 3c. Option-value critic：Q_Ω(s,ω) | 2026-05-06 | `RL/agent_OC_m3.py`（已於 issue #8 退役），`d9e4c02`（2026-05-08） | 2026-04-29 至 05-06，共 4 個 |
| 3d. Termination function：β_ω(s) | 2026-06-04 | `RL/agent_OC_m4.py`（issue #8 起改名為 `RL/agent_OC.py`），`f6dfd35`（2026-07-27） | 2026-05-15 至 06-11，共 12 個；#11、#12 |

- 3b 的 option 為隨機均勻選取、不學習，測試時逐一測每個 option；3c 起以 ε-greedy 依 Q_Ω 選 option，測試學到的 option 策略；3d 再加上學習的 β 決定何時切換 option。
- commit 常晚於實際使用（3d 晚 1–2 個月），commit 只是當時程式的快照，不等於各 Run 執行的版本（#11、#12 見註腳 ⁴）。
- 2025-11-10 至 2026-02-20 之間 repo 沒有 commit，DDQN 與 Dueling DDQN 的實驗程式在這段期間未入版控。

## 關鍵 Run

每個階段都成對比較「不做 NDA」與「做 NDA（doNDA）」。數值為**節省材料量**（初始材料量減最終材料量，愈大愈好），已與各 Run 的 `testing_record.txt`／`inferencing_record_0chance.txt` 核對。manuscript 與碩論比較的都是 Testing Geometry 上的值；推論欄只是補充紀錄，未被引用。

| # | 階段 | 出處 | NDA | 模擬器（`trained_GraphLSTM/`） | 測試節省材料量 (m³) | 推論節省材料量 (m³) | 訓練時間 |
|---|---|---|---|---|---|---|---|
| 1 | 1. Tony | Tony 碩論 | — | — | 20.08 ¹ | — | 4 hr |
| 2 | 1. Tony | Tony 碩論 | ✓ | `2023_03_26__10_35_37` ² | 21.33 ¹ | — | 5.5 hr |
| 3 | 4. PISA | 里程碑（未引用） | — | — | 63.22 | — | 383 hr |
| 4 | 4. PISA | 里程碑（未引用） | ✓ | `2024_11_07__07_17_12` | 66.48 | — | 227 hr |
| 5 | 6. OpenSees_RSA | GraphRL manuscript | — | — | 74.94 | 42.73 | 55 hr |
| 6 | 6. OpenSees_RSA | GraphRL manuscript | ✓ | `2025_05_19__22_59_28` | 66.05 | 37.63 | 99 hr |
| 7 | 7. DDQN | 碩論 | — | — | 74.49 | — | 57.5 hr |
| 8 | 7. DDQN | 碩論 | ✓ | `2025_05_19__22_59_28` | 66.73 | — | 107.1 hr |
| 9 | 7. PPO | 碩論 | — | — | 74.14 ³ | — | 20.5 hr |
| 10 | 7. PPO | 碩論 | ✓ | `2025_05_19__22_59_28` | 61.01 ³ | — | 38.5 hr |
| 11 | 7. OC | 碩論 | — | — | 58.63 ⁴ | — | 65.6 hr |
| 12 | 7. OC | 碩論 | ✓ | `2025_05_19__22_59_28` | 46.82 ⁴ ⁵ | — | 68.7 hr |

- 測試：#3–#12 為 Testing Geometry（4×4 跨、6 層、6/8 m），所有 Testing Point 的初始材料量皆為 117.69 m³。推論：3×3 跨、5 層、7/7 m 的結構。
- 訓練時間：#1–#2 為訓練 300 + 測試 60 回合，其餘為訓練 1000 + 測試 200 回合。
- ¹ #1、#2 的值是 Tony 版本測試 episode 的累積分數（log 中的 `acculmulate_score`），不是節省材料量；測試結構是 3×3 跨、5 層、6/8 m，**不是** Testing Geometry，不可與其他列直接比較。
- ² 這個模擬器 checkpoint 已不存在（見 [模擬器 README](../NonlinearDynamicAnalysisSimulator/README.md)）。
- ³ PPO 最終設計的 Story Level Sections：
  - #9：`[6, 6, 5, 3, 0, 0, 6, 6, 6, 3, 0, 0, 4, 4, 2, 1, 0, 0, 5, 4, 3, 3, 0, 0]`
  - #10：`[6, 6, 6, 3, 3, 3, 6, 6, 6, 4, 4, 4, 6, 6, 6, 5, 5, 5, 6, 6, 6, 5, 5, 5]`
- ⁴ #11、#12 由 3d（`agent_OC_m4.py`，issue #8 起改名為 `RL/agent_OC.py`）的較早工作版本訓練：β 正則化係數為 0（即名稱中的 `Reg0`）、`use_bias` 為 false，初始化方式也不同。權重以「每個 option 各一個 actor」的格式存放；在相同 `use_bias` 設定下，這與現行的「共用一層 actor」數學上等價，只是存放格式不同（現行程式無法直接載入，見 issue #14）。repo 中 commit 的版本（`f6dfd35`，2026-07-27）預設係數 1.0→0.01、`use_bias` 開啟，因此用預設設定無法重現這兩個 Run。
- ⁵ #12 未跑完：`record.log` 停在第 996 個訓練 episode，沒有 `model_Episode1000.pt`。`testing_record.txt` 於事後補到 200 筆，原始 199 筆存為 `testing_record_original.txt`；補上的那筆不影響最佳值。
- 不做 NDA 的 Run 不使用模擬器。#1 的訓練參數雖記有 `2023_03_26__10_35_37`，但未啟用 NDA。

### 完整路徑

1. `AdjustedSections/2023_05_06__10_26_07__3d_storyLevel_random_shape_addYfeature_epoch_300_buffer_3000_batch_size_256_gamma_099`
2. `AdjustedSections/2023_05_06__14_31_48__3d_storyLevel_random_shape_doNDA_addYfeature_epoch_300_buffer_3000_batch_size_256_gamma_099`
3. `AdjustedMoreSections/RandomShape/PISA/2024_10_21__TaiModifiedModel_MatReward_ResFeatures_LinearDecay010_Buffer10000_Batch256_Epoch1000`
4. `AdjustedMoreSections/RandomShape/PISA/2025_02_20__TaiModifiedModel_MatReward_doNDA_StaResFeatures_LinearDecay010_Buffer10000_Batch256_Epoch1000`
5. `AdjustedMoreSections/RandomShape/OpenSees_RSA/2025_06_05__21_45_28__TaiModifiedModel_MatReward_StaResFeatures_SoftUpdate_LinearDecay010_Buffer10000_Batch256_Epoch1000`
6. `AdjustedMoreSections/RandomShape/OpenSees_RSA/2025_06_11__22_23_53__TaiModifiedModel_MatReward_StaResFeatures_SoftUpdate_doNDA_LinearDecay010_Buffer10000_Batch256_Epoch1000`
7. `AdjustedMoreSections/RandomShape/OpenSees_RSA/DQN_Experiment_Jack/2026_01_05__11_59_47__DouDQN_MatReward_SoftUpdate_LinearDecay010_Buffer10000_Batch256_Epoch1000`
8. `AdjustedMoreSections/RandomShape/OpenSees_RSA/DQN_Experiment_Jack/2026_02_01__23_28_10__DouDQN_MatReward_SoftUpdate_DoNDA_LinearDecay010_Buffer10000_Batch256_Epoch1000`
9. `AdjustedMoreSections/RandomShape/OpenSees_RSA/2026_03_10__13_19_18__PPO_MatReward_UseGAE095_LR5e-4_ActLossCoef10_CriLossCoef001_EntroWei01to001_OptimEpoch5_Episode1000`
10. `AdjustedMoreSections/RandomShape/OpenSees_RSA/2026_03_17__17_12_00__PPO_MatReward_doNDA_UseGAE095_LR5e-4_ActLossCoef10_CriLossCoef001_EntroWei01to001_OptimEpoch5_Episode1000`
11. `AdjustedMoreSections/RandomShape/OpenSees_RSA/2026_06_08__09_21_19__OC_LR5eN4_LossCoef_OCA10_C001_B1H0Reg0Tar05_GJSD0_OptNum2_OptimEpo1_SyncFreq10_LinDecay01_Episode1000`
12. `AdjustedMoreSections/RandomShape/OpenSees_RSA/2026_06_11__09_40_07__OC_doNDA_LR5eN4_LossCoef_OCA10_C001_B1H0Reg0Tar05_GJSD0_OptNum2_OptimEpo1_SyncFreq10_LinDecay01_Episode1000`

#5–#12 在 checkpoint index 中標有 1 顆星與出處（`tools/checkpoint_index/annotations.json`）。

## 已知問題

`Structure/sections.py` 開頭註解列的第 10–15 種斷面與 `sections_more.py` 實際定義的不一致（例如註解寫梁 `(10) 500x350x16x40`，實際為 `B450x300x18x36`），追蹤於 [#6](https://github.com/JackLi0711/GraphRL-StoryLevel/issues/6)。
