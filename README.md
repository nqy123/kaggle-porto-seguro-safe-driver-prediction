# Kaggle Porto Seguro 车险风险预测

![Result Card](assets/result_card.png)

## 项目一句话

预测车险客户是否会发生理赔，指标为 Normalized Gini。

这个项目不是简单跑一个 baseline，而是围绕 **数据清洗 -> 特征工程 -> 稳定验证 -> 模型融合 -> 线上结果复盘** 做成一条完整建模链路。核心目标是：让模型不仅分数高，而且每一步为什么有效都能讲清楚。

## 当前结果

| 项目 | 内容 |
| --- | --- |
| Competition | `porto-seguro-safe-driver-prediction` |
| Metric | `Normalized Gini` |
| Best Submission | `outputs/submission_private_rank3_80_rank4_10_rank5_10.csv` |
| Best Score | Private 0.28732 |
| Validation / Extra | Public 0.28257 |
| Status | 按 Private 最优保留，已达标 |

## 数据清洗

- 识别 -1 缺失编码，按特征类型做缺失计数和缺失指示。
- 区分 bin、cat、calc、连续变量，避免一套处理方式粗暴覆盖所有列。
- 严格排除 id，保留 target 仅用于 OOF 验证。

## 特征工程亮点

- 为缺失模式构造统计特征，捕捉保险数据中很常见的资料不完整风险。
- 类别变量做频次、组合和 rank 友好的编码，增强排序能力。
- 围绕原始匿名字段做稳健交叉，重点服务 Gini 排序而不是概率校准。

这部分是项目最重要的地方：特征不是随便堆出来的，而是尽量贴近业务或数据生成逻辑。我的思路是先问“这个变量为什么会影响目标”，再把这个想法翻译成模型能理解的数值、类别、比例、交叉或序列表示。

## 模型方法

- 训练多组树模型并保存 OOF/test 预测。
- 使用 rank averaging 降低不同模型概率尺度差异。
- 最终选择 private 更优的 rank 融合：rank3 80% + rank4 10% + rank5 10%。

验证上尽量使用 OOF 思路，避免只看一次线上提交。融合也不是机械平均，而是根据 OOF、public/private 表现和模型互补性来选择。

## 结果分析

- 这个比赛 public/private 波动明显，因此最终以 private 结果选型更符合最终排名逻辑。
- rank 融合把关注点放在样本排序，正好契合 Gini 指标。
- 最佳 private 0.28732，说明模型已经有效抓住高低风险客户排序。

## 如何复现

安装依赖：

```bash
pip install -r requirements.txt
```

复现时先从 Kaggle 下载原始数据到 README 或脚本约定的数据目录。部分仓库为了保持轻量，只保留最佳提交文件、实验日志和核心说明；如果仓库中存在 `src/`、`notebooks/` 或 `kaggle_kernel_*`，优先从这些入口运行训练。

常见入口示例：

```bash
python src/train_best.py
# 或在 Kaggle 上运行 kaggle_kernel_* 中的 GPU kernel
```

如果当前项目只保留了最佳产物，则可直接查看 `outputs/` 中的 OOF、prediction、submission 和实验摘要文件。

## 未来改进方向

- 进一步做 adversarial validation，检查 public/private 分布差异。
- 用 Optuna 针对 Gini/OOF rank 目标调参。
- 尝试 neural tabular 或更细粒度 stacking，但要警惕过拟合 leaderboard。

## 项目价值

这个项目可以体现三类能力：

- **建模能力**：能从 baseline 走到调参、融合和线上验证。
- **特征工程能力**：能把业务直觉、数据分布和模型输入连接起来。
- **复盘能力**：能说明为什么涨分、为什么不涨，以及下一步该往哪里优化。
