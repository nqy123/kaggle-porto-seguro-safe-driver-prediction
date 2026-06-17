import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from train_xgb_te import add_fold_te, build_base_features, gini_from_auc

warnings.filterwarnings("ignore")


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "porto-seguro-safe-driver-prediction"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

TARGET = "target"
ID_COL = "id"
N_SPLITS = 5
SEED = 4242


def add_numeric_fe(x, x_test):
    """只增加可解释数值交互，不改变类别编码结构。"""
    x = x.copy()
    x_test = x_test.copy()
    all_x = pd.concat([x, x_test], axis=0, ignore_index=True)
    eps = 1e-6

    pairs = [
        ("ps_car_13", "ps_reg_01"),
        ("ps_car_13", "ps_reg_02"),
        ("ps_car_13", "ps_reg_03"),
        ("ps_car_13", "ps_car_12"),
        ("ps_car_13", "ps_car_14"),
        ("ps_car_13", "ps_car_15"),
        ("ps_reg_03", "ps_car_12"),
        ("ps_reg_03", "ps_car_15"),
        ("ps_ind_03", "ps_ind_15"),
    ]
    for a, b in pairs:
        if a in all_x.columns and b in all_x.columns:
            aa = all_x[a].replace(-1, np.nan)
            bb = all_x[b].replace(-1, np.nan)
            all_x[f"{a}_plus_{b}"] = (aa + bb).astype("float32")
            all_x[f"{a}_minus_{b}"] = (aa - bb).astype("float32")
            all_x[f"{a}_times_{b}"] = (aa * bb).astype("float32")
            all_x[f"{a}_div_{b}"] = (aa / (bb.replace(0, np.nan) + eps)).astype("float32")

    # 核心车辆风险变量的非线性强度。
    if "ps_car_13" in all_x.columns:
        car13 = all_x["ps_car_13"].replace(-1, np.nan)
        all_x["ps_car_13_cube"] = (car13 ** 3).astype("float32")
        all_x["ps_car_13_sqrt"] = np.sqrt(car13.clip(lower=0)).astype("float32")
    if {"ps_car_12", "ps_car_13", "ps_car_14", "ps_car_15"}.issubset(all_x.columns):
        car = all_x[["ps_car_12", "ps_car_13", "ps_car_14", "ps_car_15"]].replace(-1, np.nan)
        all_x["car_num_sum"] = car.sum(axis=1).astype("float32")
        all_x["car_num_mean"] = car.mean(axis=1).astype("float32")
        all_x["car_num_std"] = car.std(axis=1).astype("float32")
    if {"ps_ind_01", "ps_ind_03", "ps_ind_14", "ps_ind_15"}.issubset(all_x.columns):
        ind = all_x[["ps_ind_01", "ps_ind_03", "ps_ind_14", "ps_ind_15"]].replace(-1, np.nan)
        all_x["ind_num_sum"] = ind.sum(axis=1).astype("float32")
        all_x["ind_num_mean"] = ind.mean(axis=1).astype("float32")
        all_x["ind_num_std"] = ind.std(axis=1).astype("float32")

    return all_x.iloc[: len(x)].reset_index(drop=True), all_x.iloc[len(x) :].reset_index(drop=True)


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    x, x_test, raw_cats, raw_test_cats, y, train_id, test_id, cat_cols = build_base_features(train, test)
    x, x_test = add_numeric_fe(x, x_test)
    print(f"xgb numeric-fe features: train={x.shape}, test={x_test.shape}, cat_cols={len(cat_cols)}")

    params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "eta": 0.018,
        "max_depth": 4,
        "min_child_weight": 6,
        "subsample": 0.84,
        "colsample_bytree": 0.78,
        "gamma": 0.08,
        "alpha": 8.0,
        "lambda": 1.5,
        "tree_method": "hist",
        "device": "cuda",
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
        x_tr, x_va, x_te = add_fold_te(x_tr, x_va, x_test, raw_tr, raw_va, raw_test_cats, y_tr, cat_cols, alpha=50.0)

        dtrain = xgb.DMatrix(x_tr, label=y_tr, missing=np.nan)
        dvalid = xgb.DMatrix(x_va, label=y_va, missing=np.nan)
        dtest = xgb.DMatrix(x_te, missing=np.nan)
        model = xgb.train(
            params,
            dtrain,
            num_boost_round=3400,
            evals=[(dvalid, "valid")],
            early_stopping_rounds=200,
            verbose_eval=250,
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

    pd.DataFrame({ID_COL: train_id, TARGET: oof}).to_csv(OUTPUT_DIR / "oof_xgb_numeric_fe.csv", index=False)
    pd.DataFrame({ID_COL: test_id, TARGET: pred}).to_csv(OUTPUT_DIR / "pred_xgb_numeric_fe.csv", index=False)
    pd.DataFrame({ID_COL: test_id, TARGET: pred}).to_csv(OUTPUT_DIR / "submission_xgb_numeric_fe.csv", index=False)
    summary = {
        "model": "XGBoost Numeric FE",
        "fold_scores": fold_scores,
        "oof_auc": float(oof_auc),
        "oof_gini": float(oof_gini),
        "submission_file": "outputs/submission_xgb_numeric_fe.csv",
        "notes": "保留 XGB v1 类别结构，只增加车辆/地区/个人数值交互与非线性强度特征",
    }
    (OUTPUT_DIR / "xgb_numeric_fe_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
