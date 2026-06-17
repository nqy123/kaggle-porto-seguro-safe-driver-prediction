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
SEEDS = [42, 2024, 3407]


def train_one_seed(seed, x, x_test, raw_cats, raw_test_cats, y, cat_cols):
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
        "device": "cuda",
        "seed": seed,
        "nthread": -1,
    }
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    oof = np.zeros(len(x), dtype=float)
    pred = np.zeros(len(x_test), dtype=float)
    fold_scores = []
    devices = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(x, y), 1):
        print(f"\n========== Seed {seed} Fold {fold} ==========")
        x_tr, x_va = x.iloc[tr_idx], x.iloc[va_idx]
        raw_tr, raw_va = raw_cats.iloc[tr_idx], raw_cats.iloc[va_idx]
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
        x_tr, x_va, x_te = add_fold_te(x_tr, x_va, x_test, raw_tr, raw_va, raw_test_cats, y_tr, cat_cols, alpha=50.0)

        dtrain = xgb.DMatrix(x_tr, label=y_tr, missing=np.nan)
        dvalid = xgb.DMatrix(x_va, label=y_va, missing=np.nan)
        dtest = xgb.DMatrix(x_te, missing=np.nan)

        try:
            model = xgb.train(
                params,
                dtrain,
                num_boost_round=3200,
                evals=[(dvalid, "valid")],
                early_stopping_rounds=180,
                verbose_eval=250,
            )
            device = "gpu"
        except Exception as exc:
            print(f"[WARN] XGBoost GPU 失败，回退 CPU: {exc}")
            cpu_params = dict(params)
            cpu_params["device"] = "cpu"
            model = xgb.train(
                cpu_params,
                dtrain,
                num_boost_round=3200,
                evals=[(dvalid, "valid")],
                early_stopping_rounds=180,
                verbose_eval=250,
            )
            device = "cpu"

        va_pred = model.predict(dvalid, iteration_range=(0, model.best_iteration + 1))
        te_pred = model.predict(dtest, iteration_range=(0, model.best_iteration + 1))
        auc = roc_auc_score(y_va, va_pred)
        gini = gini_from_auc(auc)
        print(f"seed {seed} fold {fold}: AUC={auc:.6f}, Gini={gini:.6f}, best_iter={model.best_iteration}, device={device}")

        oof[va_idx] = va_pred
        pred += te_pred / N_SPLITS
        fold_scores.append({"fold": fold, "auc": float(auc), "gini": float(gini), "best_iteration": int(model.best_iteration), "device": device})
        devices.append(device)

    auc = roc_auc_score(y, oof)
    gini = gini_from_auc(auc)
    print(f"\nSeed {seed} OOF AUC={auc:.6f}, OOF Gini={gini:.6f}")
    return oof, pred, {"seed": seed, "oof_auc": float(auc), "oof_gini": float(gini), "fold_scores": fold_scores, "devices": devices}


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    x, x_test, raw_cats, raw_test_cats, y, train_id, test_id, cat_cols = build_base_features(train, test)
    print(f"xgb multiseed features: train={x.shape}, test={x_test.shape}, cat_cols={len(cat_cols)}")

    all_oof = []
    all_pred = []
    summaries = []
    for seed in SEEDS:
        oof, pred, summary = train_one_seed(seed, x, x_test, raw_cats, raw_test_cats, y, cat_cols)
        all_oof.append(oof)
        all_pred.append(pred)
        summaries.append(summary)

    oof_avg = np.mean(all_oof, axis=0)
    pred_avg = np.mean(all_pred, axis=0)
    auc = roc_auc_score(y, oof_avg)
    gini = gini_from_auc(auc)
    print(f"\nMultiSeed OOF AUC={auc:.6f}, OOF Gini={gini:.6f}")

    pd.DataFrame({ID_COL: train_id, TARGET: oof_avg}).to_csv(OUTPUT_DIR / "oof_xgb_te_multiseed.csv", index=False)
    pd.DataFrame({ID_COL: test_id, TARGET: pred_avg}).to_csv(OUTPUT_DIR / "pred_xgb_te_multiseed.csv", index=False)
    pd.DataFrame({ID_COL: test_id, TARGET: pred_avg}).to_csv(OUTPUT_DIR / "submission_xgb_te_multiseed.csv", index=False)
    out = {
        "model": "XGBoost TE MultiSeed",
        "seeds": SEEDS,
        "seed_summaries": summaries,
        "oof_auc": float(auc),
        "oof_gini": float(gini),
        "submission_file": "outputs/submission_xgb_te_multiseed.csv",
        "notes": "复用 XGB v1 可解释特征，多 seed 平均降低排序方差，优先 GPU",
    }
    (OUTPUT_DIR / "xgb_te_multiseed_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
