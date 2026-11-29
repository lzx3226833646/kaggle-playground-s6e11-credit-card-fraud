# Kaggle 信用卡欺诈预测

本项目使用 [Kaggle Playground S6E11 官方竞赛](https://www.kaggle.com/competitions/playground-series-s6e11)的数据预测交易欺诈风险，评分指标为 ROC-AUC。训练集有 699,960 行，其中 11,689 行为欺诈。主训练入口是 [s6e11_round4.ipynb](s6e11_round4.ipynb)。

## 结果

| 方案 | 本地五折平均 ROC-AUC | Kaggle 公开榜 ROC-AUC |
|---|---:|---:|
| 最终六模型融合 | **0.95052536** | **0.95164** |
| 上一轮五模型融合 | 0.94953776 |**0.95155** |
| 本轮最佳单模型 XGBoost | 0.94944406 | — |

最终方案相对上一版提高 0.00098760，五折均有提升。用前两折筛选方案，再用预留的后三折复核，平均提高 0.00100882。在同一份训练数据上重新划分验证折后，另外两折分别提高 0.00060636 和 0.00100422。公开榜分数来自最终 CSV 的实际提交。

## 模型与验证

- 将金额、余额等数值按整数、十分位和小数尾数分组，提取组内频率和相对邻近取值的欺诈率。
- 外层使用分层五折，固定随机种子 `4211`。每个外层训练折以内层五折生成训练行的目标统计，验证和测试特征只使用对应外层训练折拟合的统计。
- 六个融合成员覆盖 LightGBM、XGBoost、加性模型和 MLP。每折对各成员的预测排名做正态分位数变换，再等权平均。最佳单模型单独导出。
- 用干净内核在官方数据上从头复跑，复现了七个模型的全部 35 组分折预测，两份提交 CSV 逐字节一致。

## 复现

**Kaggle** · 打开[本场比赛的公开 Notebook](https://www.kaggle.com/code/pppppss/notebook8a3d8497ae)，复制到自己的 Notebook 后运行全部单元格。LightGBM 使用 CPU，XGBoost 和 MLP 在检测到可用 CUDA 时使用 GPU。Notebook 在完整五折后导出 `submission_final.csv` 和 `submission_best_single.csv`，并检查列名、ID 顺序和预测值。输出路径由首个代码单元格打印。

**本地** · 自行从 Kaggle 获取官方 ZIP，设置 `S6E11_DATA` 指向 ZIP 或解压目录，再用 VS Code 或 Jupyter 打开并运行 Notebook。将 ZIP 放在用户的 `Downloads` 目录也可自动识别。

```bash
python -m pip install -r requirements.txt
jupyter lab s6e11_round4.ipynb
```

依赖版本来自本地复跑环境，Python 为 3.13.5，PyTorch GPU 构建为 `2.9.1+cu128`。使用 GPU 时按本机 CUDA 环境安装同版本 PyTorch。比赛数据需从 [Kaggle 数据页](https://www.kaggle.com/competitions/playground-series-s6e11/data)获取。

## 实验记录

- [实验汇总](results/experiment_summary.csv)和[完整候选对照](results/experiment_comparison.csv)
- [逐折指标与训练耗时](results/fold_metrics.csv)和[相同验证折上的成对比较](results/paired_validation.csv)
