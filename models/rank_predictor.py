from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
try:
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover - optional dependency fallback
    XGBRegressor = None

from utils.config import MODELS_DIR, RANK_CALIBRATION_FILE, RANK_MODEL_FILE
from utils.preprocessing import clean_rank_data, create_rank_features


@dataclass
class RankModelMetrics:
    linear_rmse: float
    rf_rmse: float
    xgb_rmse: float
    cv_rmse_mean: float
    cv_rmse_std: float


FEATURES = ["marks", "marks_sq", "marks_cube", "year_norm", "category_code"]


def _build_models() -> Dict[str, object]:
    models: Dict[str, object] = {
        "linear": LinearRegression(),
        "rf": RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
    }
    if XGBRegressor is not None:
        models["xgb"] = XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            random_state=42,
        )
    return models


def train_rank_model(df_raw: pd.DataFrame) -> Tuple[object, RankModelMetrics]:
    df_clean, _ = clean_rank_data(df_raw)
    features_df = create_rank_features(df_clean)
    X = features_df[FEATURES]
    y = features_df["rank"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = _build_models()
    rmses: Dict[str, float] = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rmses[name] = mean_squared_error(y_test, pred) ** 0.5

    best_model_name = min(rmses, key=rmses.get)
    best_model = models[best_model_name]

    residuals = y_test - best_model.predict(X_test)
    residual_std = float(np.std(residuals))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, RANK_MODEL_FILE)
    joblib.dump(residual_std, RANK_CALIBRATION_FILE)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        best_model, X, y, scoring="neg_root_mean_squared_error", cv=cv
    )

    metrics = RankModelMetrics(
        linear_rmse=float(rmses["linear"]),
        rf_rmse=float(rmses["rf"]),
        xgb_rmse=float(rmses.get("xgb", float("nan"))),
        cv_rmse_mean=float(-cv_scores.mean()),
        cv_rmse_std=float(cv_scores.std()),
    )
    return best_model, metrics


def predict_rank(
    marks: float,
    year: int,
    category: str,
) -> Dict[str, float]:
    model = joblib.load(RANK_MODEL_FILE)
    residual_std = joblib.load(RANK_CALIBRATION_FILE)

    category_map = {"GEN": 0, "EWS": 1, "OBC": 2, "SC": 3, "ST": 4}
    category_code = category_map.get(category.upper(), 0)
    year_norm = year - 2026

    row = pd.DataFrame(
        [
            {
                "marks": marks,
                "marks_sq": marks**2,
                "marks_cube": marks**3,
                "year_norm": year_norm,
                "category_code": category_code,
            }
        ]
    )
    pred = float(model.predict(row[FEATURES])[0])
    pred = max(1.0, pred)

    low = max(1.0, pred - 1.96 * residual_std)
    high = pred + 1.96 * residual_std
    return {"predicted_rank": pred, "rank_low": float(low), "rank_high": float(high)}
