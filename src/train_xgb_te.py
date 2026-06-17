import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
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
SEED = 2024


def gini_from_auc(auc):
    return 2 * auc - 1


def build_base_features(train, test):
    """构造 XGBoost 使用的固定特征，类别列做 one-hot。"""
    y = train[TARGET].astype(int).reset_index(drop=True)
    train_id = train[ID_COL].copy()
    test_id = test[ID_COL].copy()

    x = train.drop(columns=[TARGET, ID_COL]).copy()
    x_test = test.drop(columns=[ID_COL]).copy()
    cat_cols = [c for c in x.columns if c.endswith("_cat")]
    bin_cols = [c for c in x.columns if c.endswith("_bin")]
    calc_cols = [c for c in x.columns if c.startswith("ps_calc")]
    num_cols = [c for c in x.columns if c not in cat_cols + bin_cols]

    all_x = pd.concat([x, x_test], axis=0, ignore_index=True)

    all_x["missing_count"] = (all_x == -1).sum(axis=1)
    all_x["missing_cat_count"] = (all_x[cat_cols] == -1).sum(axis=1)
    all_x["missing_num_count"] = (all_x[num_cols] == -1).sum(axis=1)

    ind_bin_cols = [c for c in bin_cols if c.startswith("ps_ind")]
    calc_bin_cols = [c for c in bin_cols if c.startswith("ps_calc")]
    if ind_bin_cols:
        all_x["ind_bin_sum"] = all_x[ind_bin_cols].sum(axis=1)
    if calc_bin_cols:
        all_x["calc_bin_sum"] = all_x[calc_bin_cols].sum(axis=1)
    dense_calc_cols = [c for c in calc_cols if not c.endswith("_bin")]
    if dense_calc_cols:
        all_x["calc_sum"] = all_x[dense_calc_cols].sum(axis=1)
        all_x["calc_mean"] = all_x[dense_calc_cols].mean(axis=1)
        all_x["calc_std"] = all_x[dense_calc_cols].std(axis=1)

    eps = 1e-6
    if {"ps_car_13", "ps_reg_03"}.issubset(all_x.columns):
        all_x["car13_x_reg03"] = all_x["ps_car_13"] * all_x["ps_reg_03"]
        all_x["car13_div_reg03"] = all_x["ps_car_13"] / (all_x["ps_reg_03"].replace(-1, np.nan) + eps)
    if {"ps_car_13", "ps_car_12"}.issubset(all_x.columns):
        all_x["car13_x_car12"] = all_x["ps_car_13"] * all_x["ps_car_12"]
        all_x["car13_div_car12"] = all_x["ps_car_13"] / (all_x["ps_car_12"].replace(0, np.nan) + eps)
    if {"ps_car_13", "ps_car_15"}.issubset(all_x.columns):
        all_x["car13_x_car15"] = all_x["ps_car_13"] * all_x["ps_car_15"]
    if {"ps_reg_01", "ps_reg_02", "ps_reg_03"}.issubset(all_x.columns):
        reg = all_x[["ps_reg_01", "ps_reg_02", "ps_reg_03"]].replace(-1, np.nan)
        all_x["reg_sum"] = reg.sum(axis=1)
        all_x["reg_mean"] = reg.mean(axis=1)
        all_x["reg_prod"] = reg["ps_reg_01"] * reg["ps_reg_02"] * reg["ps_reg_03"]

    # 频率编码。
    for c in cat_cols:
        vc = all_x[c].value_counts(dropna=False)
        all_x[f"{c}_count"] = all_x[c].map(vc).astype("float32")

    # 保存原始类别列用于折内 TE。
    raw_cats = all_x[cat_cols].copy()

    # one-hot 类别，数值缺失交给 XGBoost。
    for c in [col for col in all_x.columns if col not in cat_cols]:
        all_x[c] = all_x[c].replace(-1, np.nan)
    all_x[cat_cols] = all_x[cat_cols].astype(str)
    all_x = pd.get_dummies(all_x, columns=cat_cols, dummy_na=False, dtype=np.uint8)

    x = all_x.iloc[: len(train)].reset_index(drop=True)
    x_test = all_x.iloc[len(train) :].reset_index(drop=True)
    raw_train_cats = raw_cats.iloc[: len(train)].reset_index(drop=True)
    raw_test_cats = raw_cats.iloc[len(train) :].reset_index(drop=True)

    return x, x_test, raw_train_cats, raw_test_cats, y, train_id, test_id, cat_cols


def add_fold_te(x_tr, x_va, x_test, raw_tr, raw_va, raw_test, y_tr, cat_cols, alpha=50.0):
    """折内 target encoding，避免验证集泄露。"""
    x_tr = x_tr.copy()
    x_va = x_va.copy()
    x_test = x_test.copy()
    global_mean = float(y_tr.mean())

    for c in cat_cols:
        stats = pd.DataFrame({"cat": raw_tr[c].astype(str), "target": y_tr.values})
        agg = stats.groupby("cat")["target"].agg(["mean", "count"])
        smooth = (agg["mean"] * agg["count"] + alpha * global_mean) / (agg["count"] + alpha)
        col = f"{c}_te"
        x_tr[col] = raw_tr[c].astype(str).map(smooth).fillna(global_mean).astype("float32")
        x_va[col] = raw_va[c].astype(str).map(smooth).fillna(global_mean).astype("float32")
        x_test[col] = raw_test[c].astype(str).map(smooth).fillna(global_mean).astype("float32")

    return x_tr, x_va, x_test


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    x, x_test, raw_cats, raw_test_cats, y, train_id, test_id, cat_cols = build_base_features(train, test)
    print(f"base features: train={x.shape}, test={x_test.shape}")

    params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "eta": 0.02,
        "max_depth": 4,
        "min_child_weight": 6,
        "subsample": 0.82,
        "colsample_bytree": 0.78,
        "gamma": 0.1,
        "alpha": 8.0,
        "lambda": 1.3,
        "tree_method": "hist",
        "seed": SEED,
        "nthread": -1,
    }

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(x), dtype=float)
    pred = np.zeros(len(x_test), dtype=float)
    fold_scores = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(x, y), 1):
        print(f"\n========== Fold {fold} ==========")
        x_tr, x_va = x.iloc[tr_idx], x.iloc[va_idx]
        raw_tr, raw_va = raw_cats.iloc[tr_idx], raw_cats.iloc[va_idx]
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

        x_tr, x_va, x_te = add_fold_te(
            x_tr, x_va, x_test, raw_tr, raw_va, raw_test_cats, y_tr, cat_cols
        )

        dtrain = xgb.DMatrix(x_tr, label=y_tr, missing=np.nan)
        dvalid = xgb.DMatrix(x_va, label=y_va, missing=np.nan)
        dtest = xgb.DMatrix(x_te, missing=np.nan)

        model = xgb.train(
            params,
            dtrain,
            num_boost_round=3500,
            evals=[(dvalid, "valid")],
            early_stopping_rounds=180,
            verbose_eval=200,
        )
        va_pred = model.predict(dvalid, iteration_range=(0, model.best_iteration + 1))
        te_pred = model.predict(dtest, iteration_range=(0, model.best_iteration + 1))
        auc = roc_auc_score(y_va, va_pred)
        gini = gini_from_auc(auc)
        print(f"fold {fold}: AUC={auc:.6f}, Gini={gini:.6f}, best_iter={model.best_iteration}")

        oof[va_idx] = va_pred
        pred += te_pred / N_SPLITS
        fold_scores.append({"fold": fold, "auc": float(auc), "gini": float(gini), "best_iteration": int(model.best_iteration)})

    oof_auc = roc_auc_score(y, oof)
    oof_gini = gini_from_auc(oof_auc)
    print(f"\nOOF AUC={oof_auc:.6f}, OOF Gini={oof_gini:.6f}")

    pd.DataFrame({ID_COL: train_id, TARGET: oof}).to_csv(OUTPUT_DIR / "oof_xgb_te_v1.csv", index=False)
    pd.DataFrame({ID_COL: test_id, TARGET: pred}).to_csv(OUTPUT_DIR / "pred_xgb_te_v1.csv", index=False)
    pd.DataFrame({ID_COL: test_id, TARGET: pred}).to_csv(OUTPUT_DIR / "submission_xgb_te_v1.csv", index=False)
    summary = {
        "model": "XGBoost TE v1",
        "fold_scores": fold_scores,
        "oof_auc": float(oof_auc),
        "oof_gini": float(oof_gini),
        "submission_file": "outputs/submission_xgb_te_v1.csv",
        "notes": "one-hot + 频率编码 + 折内 target encoding + XGBoost hist",
    }
    (OUTPUT_DIR / "xgb_te_v1_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
