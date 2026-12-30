# GraphRL-StoryLevel

以圖神經網路與強化學習做鋼構架的樓層斷面設計最佳化：agent 逐步縮減樓層斷面，每步以結構分析檢核，目標是節省材料量。非線性動力分析以 GraphLSTM 代理模型取代。

## 相關 repo

| 專案 | Tony 開發版 | Jack 開發版 | 正式發布版 |
|---|---|---|---|
| GraphRL（斷面設計最佳化） | [ton731/structure-section-optimization](https://github.com/ton731/structure-section-optimization)（private） | [JackLi0711/GraphRL-StoryLevel](https://github.com/JackLi0711/GraphRL-StoryLevel) | [CMMAi/GraphRL_Steel](https://github.com/CMMAi/GraphRL_Steel) |
| GraphLSTM（NRHA 代理模型） | [ton731/time-history-analysis](https://github.com/ton731/time-history-analysis)（private） | [JackLi0711/Time-History-Analysis](https://github.com/JackLi0711/Time-History-Analysis) | [CMMAi/GraphLSTM-nonlinear-dynamic-analysis](https://github.com/CMMAi/GraphLSTM-nonlinear-dynamic-analysis) |

本 repo 是 GraphRL 的 Jack 開發版，接續 Tony 的版本開發。

## 文件

- [CONTEXT.md](CONTEXT.md)：用語定義
- [開發歷程與關鍵 Run](docs/development-history.md)：各開發階段，以及論文引用的 Run
- [模擬器 README](NonlinearDynamicAnalysisSimulator/README.md)：GraphLSTM checkpoint 的來源與地震方向對應
- [CLAUDE.md](CLAUDE.md)：環境、執行指令、架構地圖與開發流程
