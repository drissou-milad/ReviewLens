from pathlib import Path

# Project root: ReviewLens/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Trained machine learning model
MODEL_PATH = PROJECT_ROOT / "models" / "reviewlens_final.joblib"

# API configuration
API_TITLE = "ReviewLens API"
API_DESCRIPTION = "API for binary sentiment analysis of customer reviews."
API_VERSION = "1.0.0"

# Prediction constraints
MAX_REVIEW_LENGTH = 10_000
