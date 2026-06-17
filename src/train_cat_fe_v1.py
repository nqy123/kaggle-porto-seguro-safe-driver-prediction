import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "porto-seguro-safe-driver-prediction"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

TARGET = "target"
ID_COL = "id"
N_SPLITS = 5
SEED = 777


def gini_from_auc(auc):
    return 2 * auc - 1


def build_cat_features(train, test):
    """CatBoost 原生类别版特征工程：保留可解释类别结构。"""
    y = train[TARGET].astype(int).reset_index(drop=True)
    train_id = train[ID_COL].copy()
    test_id = test[ID_COL].copy()

    x = train.drop(columns=[TARGET, ID_COL]).copy()
    x_test = test.drop(columns=[ID_COL]).copy()
    all_x = pd.concat([x, x_test], axis=0, ignore_index=True)

    cat_cols = [c for c in x.columns if c.endswith("_cat")]
    bin_cols = [c for c in x.columns if c.endswith("_bin")]
    calc_cols = [c for c in x.columns if c.startswith("ps_calc")]
    dense_calc_cols = [c for c in calc_cols if not c.endswith("_bin")]
    num_cols = [c for c in x.columns if c not in cat_cols + bin_cols]

    # 缺失模式：缺失数量、缺失类型，都是风险画像。
    all_x["missing_count"] = (all_x == -1).sum(axis=1)
    all_x["missing_cat_count"] = (all_x[cat_cols] == -1).sum(axis=1)
    all_x["missing_num_count"] = (all_x[num_cols] == -1).sum(axis=1)
    all_x["has_missing"] = (all_x["missing_count"] > 0).astype(int)

    # 二值变量聚合：个人/计算类风险开关数量。
    ind_bin_cols = [c for c in bin_cols if c.startswith("ps_ind")]
    calc_bin_cols = [c for c in bin_cols if c.startswith("ps_calc")]
    all_x["ind_bin_sum"] = all_x[ind_bin_cols].sum(axis=1)
    all_x["calc_bin_sum"] = all_x[calc_bin_cols].sum(axis=1)
    all_x["ind_bin_mean"] = all_x[ind_bin_cols].mean(axis=1)

    # calc 连续列摘要，降低噪声。
    all_x["calc_sum"] = all_x[dense_calc_cols].sum(axis=1)
    all_x["calc_mean"] = all_x[dense_calc_cols].mean(axis=1)
    all_x["calc_std"] = all_x[dense_calc_cols].std(axis=1)

    # 车辆与区域核心交互。
    eps = 1e-6
    reg03 = all_x["ps_reg_03"].replace(-1, np.nan)
    car12 = all_x["ps_car_12"].replace(0, np.nan)
    all_x["car13_x_reg03"] = all_x["ps_car_13"] * reg03
    all_x["car13_div_reg03"] = all_x["ps_car_13"] / (reg03 + eps)
    all_x["car13_x_car12"] = all_x["ps_car_13"] * all_x["ps_car_12"]
    all_x["car13_div_car12"] = all_x["ps_car_13"] / (car12 + eps)
    all_x["car13_x_car15"] = all_x["ps_car_13"] * all_x["ps_car_15"]
    all_x["car13_sq"] = all_x["ps_car_13"] ** 2
    all_x["car13_log1p"] = np.log1p(all_x["ps_car_13"].clip(lower=0))

    reg = all_x[["ps_reg_01", "ps_reg_02", "ps_reg_03"]].replace(-1, np.nan)
    all_x["reg_sum"] = reg.sum(axis=1)
    all_x["reg_mean"] = reg.mean(axis=1)
    all_x["reg_std"] = reg.std(axis=1)
    all_x["reg_prod"] = reg["ps_reg_01"] * reg["ps_reg_02"] * reg["ps_reg_03"]

    # 类别频率：保留稀有类别风险。
    for c in cat_cols:
        vc = all_x[c].value_counts(dropna=False)
        all_x[f"{c}_count"] = all_x[c].map(vc).astype("float32")

    # 类别组合：驾驶人画像 × 车辆画像。
    combo_pairs = [
        ("ps_ind_02_cat", "ps_ind_04_cat"),
        ("ps_ind_02_cat", "ps_ind_05_cat"),
        ("ps_ind_05_cat", "ps_car_01_cat"),
        ("ps_ind_05_cat", "ps_car_06_cat"),
        ("ps_car_01_cat", "ps_car_11_cat"),
        ("ps_car_04_cat", "ps_car_06_cat"),
        ("ps_car_06_cat", "ps_car_11_cat"),
        ("ps_car_09_cat", "ps_car_11_cat"),
    ]
    combo_cols = []
    for a, b in combo_pairs:
        col = f"{a}__{b}"
        all_x[col] = all_x[a].astype(str) + "_" + all_x[b].astype(str)
        vc = all_x[col].value_counts(dropna=False)
        all_x[f"{col}_count"] = all_x[col].map(vc).astype("float32")
        combo_cols.append(col)

    # 类别组内相对风险：同车型/群体下车辆风险指标偏离程度。
    group_cols = ["ps_car_01_cat", "ps_car_06_cat", "ps_car_11_cat", "ps_ind_05_cat"]
    stat_cols = ["ps_car_13", "ps_reg_03", "ps_car_15"]
    for g in group_cols:
        for s in stat_cols:
            tmp = all_x[s].replace(-1, np.nan)
            mean_map = tmp.groupby(all_x[g]).transform("mean")
            std_map = tmp.groupby(all_x[g]).transform("std")
            all_x[f"{s}_diff_by_{g}"] = tmp - mean_map
            all_x[f"{s}_z_by_{g}"] = (tmp - mean_map) / (std_map + eps)

    final_cat_cols = cat_cols + combo_cols
    for c in final_cat_cols:
        all_x[c] = all_x[c].astype(str).replace("-1", "Missing")

    # 数值缺失给 CatBoost 处理。
    for c in all_x.columns:
        if c not in final_cat_cols:
            all_x[c] = all_x[c].replace(-1, np.nan)
            if all_x[c].dtype == "float64":
                all_x[c] = all_x[c].astype("float32")

    x_out = all_x.iloc[: len(train)].reset_index(drop=True)
    test_out = all_x.iloc[len(train) :].reset_index(drop=True)
    cat_indices = [x_out.columns.get_loc(c) for c in final_cat_cols]
    return x_out, test_out, y, train_id, test_id, final_cat_cols, cat_indices


def fit_catboost(train_pool, valid_pool, params):
    """优先 GPU，失败自动回退 CPU。"""
    try:
        gpu_params = dict(params)
        gpu_params.update({"task_type": "GPU", "devices": "0"})
        model = CatBoostClassifier(**gpu_params)
        model.fit(train_pool, eval_set=valid_pool, use_best_model=True, verbose=200)
        return model, "gpu"
    except Exception as exc:
        print(f"[WARN] CatBoost GPU 失败，回退 CPU: {exc}")
        cpu_params = dict(params)
        cpu_params.update({"task_type": "CPU", "thread_count": -1})
        model = CatBoostClassifier(**cpu_params)
        model.fit(train_pool, eval_set=valid_pool, use_best_model=True, verbose=200)
        return model, "cpu"


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    x, x_test, y, train_id, test_id, cat_cols, cat_indices = build_cat_features(train, test)
    print(f"cat features: train={x.shape}, test={x_test.shape}, cat_cols={len(cat_cols)}")

    params = {
        "iterations": 3500,
        "learning_rate": 0.025,
        "depth": 6,
        "l2_leaf_reg": 8.0,
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "random_seed": SEED,
        "bootstrap_type": "Bernoulli",
        "subsample": 0.82,
        "random_strength": 1.2,
        "od_type": "Iter",
        "od_wait": 250,
        "allow_writing_files": False,
    }

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(x), dtype=float)
    pred = np.zeros(len(x_test), dtype=float)
    fold_scores = []
    devices = []

    test_pool = Pool(x_test, cat_features=cat_indices)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(x, y), 1):
        print(f"\n========== Fold {fold} ==========")
        train_pool = Pool(x.iloc[tr_idx], y.iloc[tr_idx], cat_features=cat_indices)
        valid_pool = Pool(x.iloc[va_idx], y.iloc[va_idx], cat_features=cat_indices)
        model, device = fit_catboost(train_pool, valid_pool, params)
        devices.append(device)

        va_pred = model.predict_proba(valid_pool)[:, 1]
        te_pred = model.predict_proba(test_pool)[:, 1]
        auc = roc_auc_score(y.iloc[va_idx], va_pred)
        gini = gini_from_auc(auc)
        print(f"fold {fold}: AUC={auc:.6f}, Gini={gini:.6f}, best_iter={model.get_best_iteration()}, device={device}")

        oof[va_idx] = va_pred
        pred += te_pred / N_SPLITS
        fold_scores.append({
            "fold": fold,
            "auc": float(auc),
            "gini": float(gini),
            "best_iteration": int(model.get_best_iteration() or params["iterations"]),
            "device": device,
        })

    oof_auc = roc_auc_score(y, oof)
    oof_gini = gini_from_auc(oof_auc)
    print(f"\nOOF AUC={oof_auc:.6f}, OOF Gini={oof_gini:.6f}")

    pd.DataFrame({ID_COL: train_id, TARGET: oof}).to_csv(OUTPUT_DIR / "oof_cat_fe_v1.csv", index=False)
    pd.DataFrame({ID_COL: test_id, TARGET: pred}).to_csv(OUTPUT_DIR / "pred_cat_fe_v1.csv", index=False)
    pd.DataFrame({ID_COL: test_id, TARGET: pred}).to_csv(OUTPUT_DIR / "submission_cat_fe_v1.csv", index=False)
    summary = {
        "model": "CatBoost FE v1",
        "fold_scores": fold_scores,
        "oof_auc": float(oof_auc),
        "oof_gini": float(oof_gini),
        "devices": devices,
        "cat_cols": cat_cols,
        "submission_file": "outputs/submission_cat_fe_v1.csv",
        "notes": "CatBoost 原生类别；缺失模式、类别频率、类别组合、组内相对风险、车辆区域交互",
    }
    (OUTPUT_DIR / "cat_fe_v1_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
