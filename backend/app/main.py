from fastapi import FastAPI, HTTPException, status

from backend.api.routes.predictions import router as predictions_router
from backend.core.config import (
    API_DESCRIPTION,
    API_TITLE,
    API_VERSION,
)
from ml.calibrated_predictor import load_calibrated_model
from ml.predictor import load_model

app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
    telemetry={"logs": False},
)


@app.get("/", tags=["General"])
def home():
    return {
        "message": "Welcome to ReviewLens API",
        "status": "running",
    }


@app.get("/health", tags=["General"])
def health():
    """Liveness check: verify that the API process is running."""
    return {
        "status": "healthy",
    }


@app.get("/ready", tags=["General"])
def readiness():
    """Readiness check: verify that both model artifacts are available."""
    try:
        standard_model = load_model()
        calibrated_artifact = load_calibrated_model()

        if not callable(getattr(standard_model, "predict", None)):
            raise TypeError("Standard model does not support prediction.")

        vectorizer = calibrated_artifact["vectorizer"]
        classifier = calibrated_artifact["classifier"]

        if not callable(getattr(vectorizer, "transform", None)):
            raise TypeError("Calibrated vectorizer is invalid.")

        if not callable(getattr(classifier, "predict", None)):
            raise TypeError("Calibrated classifier is invalid.")

        if not callable(getattr(classifier, "predict_proba", None)):
            raise TypeError("Calibrated classifier does not support probabilities.")

        return {
            "status": "ready",
            "models": {
                "standard": "available",
                "calibrated": "available",
            },
        }

    except Exception:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="One or more models are unavailable.",
        )


app.include_router(predictions_router)
