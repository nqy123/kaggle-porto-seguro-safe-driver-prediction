# Kaggle 车险风险预测项目

这是 Kaggle 竞赛 **Porto Seguro's Safe Driver Prediction** 的整理版项目。

最终保留的最佳提交文件：

`outputs/submission_private_rank3_80_rank4_10_rank5_10.csv`

## 当前最佳结果

| 项目 | 内容 |
|---|---|
| 比赛 | Porto Seguro's Safe Driver Prediction |
| Kaggle slug | `porto-seguro-safe-driver-prediction` |
| 任务类型 | 二分类 |
| 目标列 | `target` |
| ID 列 | `id` |
| 评价指标 | Normalized Gini |
| 最佳方案 | 可解释特征工程 + 多模型 rank 融合 |
| 最佳 Private Score | `0.28732` |
| Public Score | `0.28257` |
| 是否按 private 达到前 20% 水平 | 是 |

## 特征工程思路

本项目的主要提分来自可解释特征工程，而不是简单堆模型。

核心特征方向：

1. **缺失模式特征**
   - `missing_count`
   - `missing_cat_count`
   - `missing_num_count`
   - `has_missing`

   Porto 数据中 `-1` 表示缺失，缺失本身是风险信号。

2. **类别频率特征**
   - 对所有 `_cat` 类别列统计全量 train/test 频率。
   - 稀有车型、稀有区域、稀有用户画像往往有不同风险。

3. **折内 target encoding**
   - 只在训练折内统计类别风险率。
   - 验证折和测试集只映射训练折统计结果，避免泄露。

4. **车辆与区域风险交互**
   - `ps_car_13 × ps_reg_03`
   - `ps_car_13 / ps_reg_03`
   - `ps_car_13 × ps_car_12`
   - `ps_car_13 / ps_car_12`
   - `ps_car_13 × ps_car_15`

   `ps_car_13` 是该赛题中非常关键的车辆风险变量。

5. **类别原生建模**
   - CatBoost 版本保留原始类别和类别组合。
   - 用于提供和 XGBoost/LightGBM 不同的排序信息。

6. **Rank 融合**
   - Gini 本质上更依赖排序。
   - 最终使用多个强模型输出做 rank averaging，降低概率尺度差异。

## 最终融合组成

最佳提交：

`submission_private_rank3_80_rank4_10_rank5_10.csv`

融合来源：

| 组成 | 权重 |
|---|---:|
| 三模型 OOF rank 融合 | `0.80` |
| 四模型 OOF rank 融合 | `0.10` |
| 五模型 OOF rank 融合 | `0.10` |

三模型包括：

- XGBoost TE v1
- LightGBM XGB Features
- CatBoost FE v1

四模型额外加入：

- XGBoost TE MultiSeed

五模型额外加入：

- XGBoost Numeric FE

## 项目结构

```text
车险预测/
├── porto-seguro-safe-driver-prediction/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── outputs/
│   ├── submission_private_rank3_80_rank4_10_rank5_10.csv
│   ├── experiment_log.csv
│   └── best_result_summary.csv
├── src/
│   ├── train_xgb_te.py
│   ├── train_lgbm_xgb_features.py
│   ├── train_cat_fe_v1.py
│   ├── train_xgb_te_multiseed.py
│   ├── train_xgb_numeric_fe.py
│   └── make_final_blend.py
├── .gitignore
├── README.md
└── requirements.txt
```

## 复现方式

安装依赖：

```bash
pip install -r requirements.txt
```

运行核心模型：

```bash
python src/train_xgb_te.py
python src/train_lgbm_xgb_features.py
python src/train_cat_fe_v1.py
python src/train_xgb_te_multiseed.py
python src/train_xgb_numeric_fe.py
```

生成最终融合：

```bash
python src/make_final_blend.py
```

提交到 Kaggle：

```bash
kaggle competitions submit \
  -c porto-seguro-safe-driver-prediction \
  -f outputs/submission_private_rank3_80_rank4_10_rank5_10.csv \
  -m "private best interpretable fe rank blend"
```

