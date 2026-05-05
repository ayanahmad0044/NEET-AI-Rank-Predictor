from __future__ import annotations

from pathlib import Path
import sys
import math

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.field_recommender import train_field_cluster_model
from models.rank_predictor import train_rank_model


def main() -> None:
    rank_csv = ROOT / "data" / "neet_marks_rank.csv"
    cutoff_csv = ROOT / "data" / "cutoffs.csv"

    if not rank_csv.exists():
        raise FileNotFoundError(
            f"Missing training file: {rank_csv}. Add marks-rank historical data."
        )
    if not cutoff_csv.exists():
        raise FileNotFoundError(
            f"Missing cutoff file: {cutoff_csv}. Add MCC/state counseling cutoffs."
        )

    rank_df = pd.read_csv(rank_csv)
    _ = pd.read_csv(cutoff_csv)  # validated by parser; used in API runtime.

    _, metrics = train_rank_model(rank_df)
    train_field_cluster_model()

    print("Training complete.")
    print(f"Linear RMSE: {metrics.linear_rmse:.2f}")
    print(f"RandomForest RMSE: {metrics.rf_rmse:.2f}")
    if math.isnan(metrics.xgb_rmse):
        print("XGBoost RMSE: skipped (xgboost package not installed)")
    else:
        print(f"XGBoost RMSE: {metrics.xgb_rmse:.2f}")
    print(f"CV RMSE Mean ± Std: {metrics.cv_rmse_mean:.2f} ± {metrics.cv_rmse_std:.2f}")
    print("Non-linear models usually perform better due to curved marks-rank relationship.")


if __name__ == "__main__":
    main()
