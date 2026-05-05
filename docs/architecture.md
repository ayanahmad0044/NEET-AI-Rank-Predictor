# NEETRankAI Architecture

## Core modules

1. Rank Predictor (ML Regression)
2. College Recommendation Engine (filter + scoring)
3. Field Recommendation Engine (rule + clustering + hybrid)

## Data ingestion strategy

- NEET results (`marks`, `rank`, `year`, `category`) from historical exam data.
- MCC AIQ cutoffs (`year`, `category`, `quota`, `college_name`, `course`, `closing_rank`).
- State counseling cutoffs with same schema plus state normalization.

### Data cleaning

- Remove invalid marks (<0 or >720), rank <= 0, and duplicated rows.
- Fill missing category with `GEN`, state with `Unknown`.
- Coerce numeric columns (`marks`, `rank`, `closing_rank`) with `errors='coerce'`.
- Outlier controls for training through log-rank feature and polynomial features.

### Feature engineering

- `year_norm = year - 2026` for trend adaptation.
- `category_code` numeric encoding.
- Non-linear terms for marks: `marks_sq`, `marks_cube`.

## Model strategy

### Rank prediction

- Baseline: Linear Regression.
- Ensemble: Random Forest Regressor.
- Boosting: XGBoost Regressor.
- Selection by lowest RMSE and then 5-fold CV validation.
- Confidence range via residual standard deviation:
  - `pred +/- 1.96 * std(residuals)`.

### College recommendations

- Filter by year, category, quota, state (for STATE quota).
- Probability scoring:
  - `P(admission) = sigmoid((closing_rank - predicted_rank) / 2000)`.
- Tier mapping:
  - Safe / Moderate / Ambitious.

### Field recommendations

- Rule-based score from rank and budget.
- K-Means profile score from `(rank, budget, interest_code)`.
- Interest alignment weights.
- Hybrid weighted score:
  - `0.45 * rule + 0.25 * cluster + 0.30 * interest`.

## API surface

- `POST /predict-rank`
- `POST /predict-colleges`
- `POST /recommend-field`
- `GET /health`

## Deployment architecture

- FastAPI backend: Render/Railway/AWS ECS.
- Streamlit frontend: Streamlit Community Cloud/Render.
- React frontend: Vercel/Netlify.
- Models stored as `joblib` artifacts in object storage or mounted volume.
- PostgreSQL managed DB for cutoffs and metadata.
