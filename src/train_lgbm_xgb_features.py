import json
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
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
SEED = 1314


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    x, x_test, raw_cats, raw_test_cats, y, train_id, test_id, cat_cols = build_base_features(train, test)
    print(f"lgbm xgb-features: train={x.shape}, test={x_test.shape}, cat_cols={len(cat_cols)}")

    neg = int((y == 0).sum())
    pos = int((y == 1).sum())
    scale_pos_weight = neg / max(pos, 1)

    params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "learning_rate": 0.012,
        "n_estimators": 6000,
        "num_leaves": 18,
        "max_depth": 5,
        "min_child_samples": 650,
        "subsample": 0.82,
        "subsample_freq": 1,
        "colsample_bytree": 0.76,
        "reg_alpha": 1.2,
        "reg_lambda": 2.0,
        "min_split_gain": 0.005,
        "scale_pos_weight": scale_pos_weight,
        "random_state": SEED,
        "n_jobs": -1,
        "verbose": -1,
    }

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(x), dtype=float)
    pred = np.zeros(len(x_test), dtype=float)
    fold_scores = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(x, y), 1):
        print(f"\n========== Fold {fold} ==========")
        x_tr, x_va = x.iloc[tr_idx].copy(), x.iloc[va_idx].copy()
        raw_tr, raw_va = raw_cats.iloc[tr_idx].copy(), raw_cats.iloc[va_idx].copy()
        y_tr, y_va = y.iloc[tr_idx].copy(), y.iloc[va_idx].copy()
        x_tr, x_va, x_te = add_fold_te(x_tr, x_va, x_test.copy(), raw_tr, raw_va, raw_test_cats, y_tr, cat_cols, alpha=60.0)

        model = lgb.LGBMClassifier(**params)
        model.fit(
            x_tr,
            y_tr,
            eval_set=[(x_va, y_va)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(350), lgb.log_evaluation(200)],
        )
        va_pred = model.predict_proba(x_va, num_iteration=model.best_iteration_)[:, 1]
        te_pred = model.predict_proba(x_te, num_iteration=model.best_iteration_)[:, 1]
        auc = roc_auc_score(y_va, va_pred)
        gini = gini_from_auc(auc)
        print(f"fold {fold}: AUC={auc:.6f}, Gini={gini:.6f}, best_iter={model.best_iteration_}")

        oof[va_idx] = va_pred
        pred += te_pred / N_SPLITS
        fold_scores.append({"fold": fold, "auc": float(auc), "gini": float(gini), "best_iteration": int(model.best_iteration_)})

    oof_auc = roc_auc_score(y, oof)
    oof_gini = gini_from_auc(oof_auc)
    print(f"\nOOF AUC={oof_auc:.6f}, OOF Gini={oof_gini:.6f}")

    pd.DataFrame({ID_COL: train_id, TARGET: oof}).to_csv(OUTPUT_DIR / "oof_lgbm_xgb_features.csv", index=False)
    pd.DataFrame({ID_COL: test_id, TARGET: pred}).to_csv(OUTPUT_DIR / "pred_lgbm_xgb_features.csv", index=False)
    pd.DataFrame({ID_COL: test_id, TARGET: pred}).to_csv(OUTPUT_DIR / "submission_lgbm_xgb_features.csv", index=False)
    summary = {
        "model": "LightGBM XGB Features",
        "fold_scores": fold_scores,
        "oof_auc": float(oof_auc),
        "oof_gini": float(oof_gini),
        "scale_pos_weight": float(scale_pos_weight),
        "submission_file": "outputs/submission_lgbm_xgb_features.csv",
        "notes": "复用 XGB v1 的 one-hot + 频率编码 + 折内 target encoding 可解释特征；LightGBM 多样性模型",
    }
    (OUTPUT_DIR / "lgbm_xgb_features_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
