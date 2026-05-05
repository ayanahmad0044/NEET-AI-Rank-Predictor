from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models" / "artifacts"

RANK_MODEL_FILE = MODELS_DIR / "rank_predictor.joblib"
RANK_CALIBRATION_FILE = MODELS_DIR / "rank_residual_std.joblib"
FIELD_CLUSTER_MODEL_FILE = MODELS_DIR / "field_kmeans.joblib"

DEFAULT_YEAR = 2026
