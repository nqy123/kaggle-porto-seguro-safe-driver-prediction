from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "porto-seguro-safe-driver-prediction"
OUTPUT_DIR = ROOT / "outputs"


def to_rank(values):
    ranks = rankdata(values, method="average")
    return (ranks - ranks.min()) / (ranks.max() - ranks.min())


def main():
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
    sources = {
        "rank3": OUTPUT_DIR / "submission_oof_rank_weight_xgb_lgb_cat.csv",
        "rank4": OUTPUT_DIR / "submission_oof_rank_weight_4models.csv",
        "rank5": OUTPUT_DIR / "submission_oof_rank_weight_5models.csv",
    }
    weights = {"rank3": 0.80, "rank4": 0.10, "rank5": 0.10}

    final_pred = np.zeros(len(sample), dtype=float)
    for name, path in sources.items():
        pred = pd.read_csv(path)["target"].values
        final_pred += to_rank(pred) * weights[name]

    final_pred = (final_pred - final_pred.min()) / (final_pred.max() - final_pred.min())
    submission = pd.DataFrame({"id": sample["id"].values, "target": final_pred})
    output_path = OUTPUT_DIR / "submission_private_rank3_80_rank4_10_rank5_10.csv"
    submission.to_csv(output_path, index=False)
    print(f"saved: {output_path}")


if __name__ == "__main__":
    main()
