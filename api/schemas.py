from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel, Field


Category = Literal["GEN", "OBC", "SC", "ST", "EWS"]
Quota = Literal["AIQ", "STATE"]
Interest = Literal["surgery", "clinical", "research", "public_health"]


class RankPredictRequest(BaseModel):
    marks: float = Field(..., ge=0, le=720)
    year: int = Field(default=2026, ge=2017, le=2100)
    category: Category = "GEN"


class RankPredictResponse(BaseModel):
    predicted_rank: float
    rank_low: float
    rank_high: float


class CollegePredictRequest(BaseModel):
    predicted_rank: float = Field(..., ge=1)
    category: Category
    state: str
    quota: Quota
    year: int = Field(default=2026, ge=2017, le=2100)
    top_n: int = Field(default=20, ge=1, le=100)
    broaden_search: bool = Field(
        default=False,
        description="If true, fallback to nearby years and wider state pool when matches are low.",
    )


class CollegeItem(BaseModel):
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


class CollegePredictResponse(BaseModel):
    recommendations: List[CollegeItem]


class FieldRecommendRequest(BaseModel):
    predicted_rank: float = Field(..., ge=1)
    budget_lakh: float = Field(..., ge=0.5, le=100)
    interest: Interest = "clinical"


class FieldItem(BaseModel):
    field: str
    score: float
    rationale: str


class FieldRecommendResponse(BaseModel):
    recommendations: List[FieldItem]
