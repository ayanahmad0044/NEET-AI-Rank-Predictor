# NEETRankAI - NEET Cutoff Predictor and College Recommendation System

Production-ready starter implementation for:
- rank prediction from NEET marks,
- college recommendation using cutoff intelligence,
- field recommendation via hybrid logic.

## Project structure

```text
data/        # datasets and SQL schema
models/      # model code and artifacts
api/         # FastAPI app and contracts
frontend/    # Streamlit MVP + React sample
utils/       # shared preprocessing and config
scripts/     # model training scripts
docs/        # architecture and design notes
```

## Dataset schema

### Rank dataset (`data/neet_marks_rank.csv`)
- `marks` (float)
- `rank` (int)
- `year` (int)
- `category` (GEN/OBC/SC/ST/EWS)

### Cutoff dataset (`data/cutoffs.csv`)
- `year` (int)
- `category` (GEN/OBC/SC/ST/EWS)
- `quota` (AIQ/STATE)
- `state` (string)
- `college_name` (string)
- `course` (MBBS/BDS/AYUSH/ALLIED)
- `closing_rank` (int)

## Data collection plan

1. NEET marks-rank:
   - collect historical official result aggregates from NTA/public releases.
2. AIQ cutoffs:
   - scrape/download MCC counseling rounds and normalize into one table.
3. State cutoffs:
   - ingest per-state counseling releases and map naming variants.

## Preprocessing

- numeric coercion and invalid row removal,
- missing value imputation (`category=GEN`, `state=Unknown`),
- feature engineering (`marks_sq`, `marks_cube`, `year_norm`, `category_code`),
- consistent uppercase category/quota normalization.

## ML modules

### 1) Rank Predictor
- Linear Regression (baseline)
- RandomForestRegressor
- XGBoostRegressor
- selection by RMSE
- confidence interval from residual spread

Why non-linear works better:
- marks-to-rank is not linear at high/low score regions,
- yearly shifts and category effects create non-linear interactions.

### 2) College recommendation
- deterministic filtering + probability scoring:
- `P(admission) = sigmoid((closing_rank - predicted_rank) / 2000)`

### 3) Field recommendation
- Rule-based engine
- K-Means clustering
- Hybrid weighted fusion for personalization

## API endpoints

### `POST /predict-rank`
Request:
```json
{"marks": 620, "year": 2026, "category": "GEN"}
```
Response:
```json
{"predicted_rank": 8120.4, "rank_low": 6400.2, "rank_high": 10010.8}
```

### `POST /predict-colleges`
Request:
```json
{
  "predicted_rank": 8120.4,
  "category": "GEN",
  "state": "Karnataka",
  "quota": "AIQ",
  "year": 2026,
  "top_n": 20
}
```

### `POST /recommend-field`
Request:
```json
{"predicted_rank": 8120.4, "budget_lakh": 9.5, "interest": "clinical"}
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Add:
- `data/neet_marks_rank.csv`
- `data/cutoffs.csv`

Train:
```bash
python scripts/train_models.py
```

Run API:
```bash
uvicorn api.main:app --reload
```

Run Streamlit:
```bash
streamlit run frontend/streamlit_app.py
```

## Evaluation strategy

- RMSE for rank model comparison
- 5-fold cross-validation for rank stability
- College prediction hit-rate:
  - `% of actually allotted colleges present in top-N recommendations`
- Offline backtesting by year:
  - train on years `<= Y-1`, test on year `Y`

## Advanced features included

- year trend normalization (`year_norm`)
- category-aware rank modeling
- confidence intervals on rank output
- personalized field recommendations via budget + interest + profile clusters

## Deployment blueprint

- Backend: Render / Railway / AWS ECS
- Frontend: Vercel (React) or Streamlit Cloud (MVP)
- Database: managed PostgreSQL (Supabase/RDS)
- Model artifacts: persistent volume or object storage

## Notes

- This scaffold is production-style and modular, but requires real historical datasets for reliable real-world accuracy.
