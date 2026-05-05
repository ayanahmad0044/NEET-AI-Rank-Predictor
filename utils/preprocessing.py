from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd


@dataclass
class DataQualityReport:
    total_rows: int
    dropped_rows: int
    missing_before: dict
    missing_after: dict


def normalize_year(df: pd.DataFrame, base_year: int = 2026) -> pd.DataFrame:
    out = df.copy()
    out["year_norm"] = out["year"] - base_year
    return out


def clean_rank_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, DataQualityReport]:
    required_cols = ["marks", "rank", "year", "category"]
    missing_before = df[required_cols].isna().sum().to_dict()

    out = df.copy()
    out = out.dropna(subset=["marks", "rank", "year"])
    out["category"] = out["category"].fillna("GEN")

    out["marks"] = pd.to_numeric(out["marks"], errors="coerce")
    out["rank"] = pd.to_numeric(out["rank"], errors="coerce")
    out = out.dropna(subset=["marks", "rank"])

    out = out[(out["marks"] >= 0) & (out["marks"] <= 720)]
    out = out[out["rank"] > 0]

    # Reduce heavy tail effect; inverse transform not needed for ranking use-case.
    out["log_rank"] = np.log1p(out["rank"])

    missing_after = out[required_cols].isna().sum().to_dict()
    report = DataQualityReport(
        total_rows=len(df),
        dropped_rows=len(df) - len(out),
        missing_before=missing_before,
        missing_after=missing_after,
    )
    return out, report


def create_rank_features(df: pd.DataFrame) -> pd.DataFrame:
    out = normalize_year(df)
    category_map = {"GEN": 0, "EWS": 1, "OBC": 2, "SC": 3, "ST": 4}
    out["category_code"] = out["category"].map(category_map).fillna(0)
    out["marks_sq"] = out["marks"] ** 2
    out["marks_cube"] = out["marks"] ** 3
    return out


def clean_cutoff_data(df: pd.DataFrame) -> pd.DataFrame:
    required = [
        "year",
        "category",
        "quota",
        "state",
        "college_name",
        "course",
        "closing_rank",
    ]
    out = df.copy()
    out = out.dropna(subset=["year", "category", "quota", "college_name", "course", "closing_rank"])
    out["state"] = out["state"].fillna("Unknown")
    out["closing_rank"] = pd.to_numeric(out["closing_rank"], errors="coerce")
    out = out.dropna(subset=["closing_rank"])
    out = out[out["closing_rank"] > 0]
    return normalize_year(out)
