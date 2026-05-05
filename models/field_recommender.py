from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from utils.config import FIELD_CLUSTER_MODEL_FILE, MODELS_DIR


@dataclass
class FieldRecommendation:
    field: str
    score: float
    rationale: str


INTEREST_WEIGHTS = {
    "surgery": {"MBBS": 1.0, "BDS": 0.7, "AYUSH": 0.3, "ALLIED": 0.2},
    "clinical": {"MBBS": 0.95, "BDS": 0.65, "AYUSH": 0.5, "ALLIED": 0.3},
    "research": {"MBBS": 0.7, "BDS": 0.45, "AYUSH": 0.5, "ALLIED": 0.9},
    "public_health": {"MBBS": 0.65, "BDS": 0.45, "AYUSH": 0.6, "ALLIED": 0.85},
}


def train_field_cluster_model() -> None:
    # Synthetic profile space suitable for bootstrapping.
    synthetic = pd.DataFrame(
        {
            "rank": np.random.randint(1000, 800000, 400),
            "budget_lakh": np.random.uniform(2, 30, 400),
            "interest_code": np.random.randint(0, 4, 400),
        }
    )
    model = KMeans(n_clusters=4, random_state=42, n_init=20)
    model.fit(synthetic[["rank", "budget_lakh", "interest_code"]])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, FIELD_CLUSTER_MODEL_FILE)


def _rule_based(rank: float, budget_lakh: float) -> Dict[str, float]:
    scores = {"MBBS": 0.0, "BDS": 0.0, "AYUSH": 0.0, "ALLIED": 0.0}
    if rank <= 25000:
        scores["MBBS"] += 0.9
        scores["BDS"] += 0.5
    elif rank <= 80000:
        scores["MBBS"] += 0.5
        scores["BDS"] += 0.75
    elif rank <= 200000:
        scores["AYUSH"] += 0.85
        scores["BDS"] += 0.55
    else:
        scores["ALLIED"] += 0.95
        scores["AYUSH"] += 0.45

    if budget_lakh <= 6:
        scores["AYUSH"] += 0.35
        scores["ALLIED"] += 0.2
    elif budget_lakh >= 15:
        scores["MBBS"] += 0.25
        scores["BDS"] += 0.2
    return scores


def _cluster_bias(rank: float, budget_lakh: float, interest: str) -> Dict[str, float]:
    interest_map = {"surgery": 0, "clinical": 1, "research": 2, "public_health": 3}
    model = joblib.load(FIELD_CLUSTER_MODEL_FILE)
    cluster = int(model.predict([[rank, budget_lakh, interest_map.get(interest, 1)]])[0])

    # Simple cluster to field affinities.
    mapping = {
        0: {"MBBS": 0.8, "BDS": 0.4, "AYUSH": 0.3, "ALLIED": 0.2},
        1: {"MBBS": 0.4, "BDS": 0.7, "AYUSH": 0.6, "ALLIED": 0.3},
        2: {"MBBS": 0.35, "BDS": 0.3, "AYUSH": 0.65, "ALLIED": 0.75},
        3: {"MBBS": 0.3, "BDS": 0.25, "AYUSH": 0.4, "ALLIED": 0.9},
    }
    return mapping.get(cluster, mapping[1])


def recommend_fields(rank: float, budget_lakh: float, interest: str) -> List[FieldRecommendation]:
    rule_scores = _rule_based(rank=rank, budget_lakh=budget_lakh)
    cluster_scores = _cluster_bias(rank=rank, budget_lakh=budget_lakh, interest=interest)
    interest_scores = INTEREST_WEIGHTS.get(interest, INTEREST_WEIGHTS["clinical"])

    final = {}
    for field in ["MBBS", "BDS", "AYUSH", "ALLIED"]:
        final[field] = (
            0.45 * rule_scores[field]
            + 0.25 * cluster_scores[field]
            + 0.30 * interest_scores[field]
        )

    ranked = sorted(final.items(), key=lambda x: x[1], reverse=True)
    out: List[FieldRecommendation] = []
    for field, score in ranked:
        out.append(
            FieldRecommendation(
                field=field,
                score=float(min(score, 1.0)),
                rationale=(
                    "Hybrid score from rank fit, budget constraints, "
                    "interest alignment, and cluster profile."
                ),
            )
        )
    return out
