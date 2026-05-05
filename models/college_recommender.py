from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


@dataclass
class CollegeRecommendation:
    college_name: str
    course: str
    state: str
    category: str
    quota: str
    closing_rank: float
    admission_probability: float
    recommendation_tier: str
    matched_year: int
    match_source: str


def recommend_colleges(
    cutoff_df: pd.DataFrame,
    predicted_rank: float,
    category: str,
    quota: str,
    state: str,
    year: int,
    top_n: int = 20,
    broaden_search: bool = False,
) -> List[CollegeRecommendation]:
    base = cutoff_df.copy()
    base["category"] = base["category"].astype(str)
    base["quota"] = base["quota"].astype(str)
    base["state"] = base["state"].astype(str)
    base = base[
        (base["category"].str.upper() == category.upper())
        & (base["quota"].str.upper() == quota.upper())
    ]
    if base.empty:
        return []

    primary = base[base["year"] == year].copy()

    if quota.upper() == "STATE":
        primary = primary[primary["state"].str.upper() == state.upper()]

    frames = []
    if not primary.empty:
        primary["match_source"] = "exact_filters"
        frames.append(primary)

    if broaden_search and len(primary) < top_n:
        # Broadening strategy:
        # 1) Same year, relaxed geography.
        # 2) Nearby years, same geography.
        # 3) Nearby years, relaxed geography.
        same_year = base[base["year"] == year].copy()
        year_fallback = base[base["year"].isin([year - 1, year + 1])].copy()

        if quota.upper() == "STATE":
            same_year_other_states = same_year[same_year["state"].str.upper() != state.upper()].copy()
            if not same_year_other_states.empty:
                same_year_other_states["match_source"] = "same_year_other_state"
                frames.append(same_year_other_states)

            state_fallback = year_fallback[year_fallback["state"].str.upper() == state.upper()].copy()
            if not state_fallback.empty:
                state_fallback["match_source"] = "same_state_nearby_year"
                frames.append(state_fallback)

            wider_state = year_fallback[year_fallback["state"].str.upper() != state.upper()].copy()
            if not wider_state.empty:
                wider_state["match_source"] = "nearby_year_other_state"
                frames.append(wider_state)

            # Last fallback: AIQ same year for same category.
            aiq_same_year = cutoff_df.copy()
            aiq_same_year["category"] = aiq_same_year["category"].astype(str)
            aiq_same_year["quota"] = aiq_same_year["quota"].astype(str)
            aiq_same_year = aiq_same_year[
                (aiq_same_year["category"].str.upper() == category.upper())
                & (aiq_same_year["quota"].str.upper() == "AIQ")
                & (aiq_same_year["year"] == year)
            ].copy()
            if not aiq_same_year.empty:
                aiq_same_year["match_source"] = "aiq_same_year_fallback"
                frames.append(aiq_same_year)
        else:
            same_year["match_source"] = "aiq_same_year"
            if not same_year.empty:
                frames.append(same_year)
            year_fallback["match_source"] = "aiq_nearby_year"
            if not year_fallback.empty:
                frames.append(year_fallback)

    if not frames:
        return []

    df = pd.concat(frames, ignore_index=True).drop_duplicates(
        subset=["college_name", "course", "state", "category", "quota", "year"],
        keep="first",
    )

    margin = (df["closing_rank"].to_numpy(dtype=float) - predicted_rank) / 2000.0
    probs = _sigmoid(margin)
    df = df.assign(admission_probability=probs)
    df = df.sort_values(by="admission_probability", ascending=False).head(top_n)

    def _tier(prob: float) -> str:
        if prob >= 0.75:
            return "Safe"
        if prob >= 0.45:
            return "Moderate"
        return "Ambitious"

    rows: List[CollegeRecommendation] = []
    for _, row in df.iterrows():
        prob = float(row["admission_probability"])
        rows.append(
            CollegeRecommendation(
                college_name=row["college_name"],
                course=row["course"],
                state=row["state"],
                category=row["category"],
                quota=row["quota"],
                closing_rank=float(row["closing_rank"]),
                admission_probability=prob,
                recommendation_tier=_tier(prob),
                matched_year=int(row["year"]),
                match_source=str(row.get("match_source", "exact_filters")),
            )
        )
    return rows
