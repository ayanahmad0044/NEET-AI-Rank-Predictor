from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException

from api.schemas import (
    CollegeItem,
    CollegePredictRequest,
    CollegePredictResponse,
    FieldItem,
    FieldRecommendRequest,
    FieldRecommendResponse,
    RankPredictRequest,
    RankPredictResponse,
)
from models.college_recommender import recommend_colleges
from models.field_recommender import recommend_fields
from models.rank_predictor import predict_rank


app = FastAPI(
    title="NEETRankAI",
    version="1.0.0",
    description="NEET cutoff predictor and college recommendation API",
)


def _load_cutoff_data() -> pd.DataFrame:
    path = Path(__file__).resolve().parent.parent / "data" / "cutoffs.csv"
    if not path.exists():
        raise FileNotFoundError("cutoffs.csv not found in data directory.")
    return pd.read_csv(path)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict-rank", response_model=RankPredictResponse)
def api_predict_rank(payload: RankPredictRequest) -> RankPredictResponse:
    try:
        pred = predict_rank(marks=payload.marks, year=payload.year, category=payload.category)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=f"Model artifacts missing: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Rank prediction failed: {exc}") from exc
    return RankPredictResponse(**pred)


@app.post("/predict-colleges", response_model=CollegePredictResponse)
def api_predict_colleges(payload: CollegePredictRequest) -> CollegePredictResponse:
    try:
        cutoff_df = _load_cutoff_data()
        recommendations = recommend_colleges(
            cutoff_df=cutoff_df,
            predicted_rank=payload.predicted_rank,
            category=payload.category,
            quota=payload.quota,
            state=payload.state,
            year=payload.year,
            top_n=payload.top_n,
            broaden_search=payload.broaden_search,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"College prediction failed: {exc}") from exc

    return CollegePredictResponse(
        recommendations=[CollegeItem(**r.__dict__) for r in recommendations]
    )


@app.post("/recommend-field", response_model=FieldRecommendResponse)
def api_recommend_field(payload: FieldRecommendRequest) -> FieldRecommendResponse:
    try:
        recommendations = recommend_fields(
            rank=payload.predicted_rank,
            budget_lakh=payload.budget_lakh,
            interest=payload.interest,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=f"Field model missing: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Field recommendation failed: {exc}") from exc

    return FieldRecommendResponse(recommendations=[FieldItem(**r.__dict__) for r in recommendations])
