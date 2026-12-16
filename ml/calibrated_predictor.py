from functools import lru_cache

import joblib

from backend.core.config import PROJECT_ROOT

CALIBRATED_MODEL_PATH = PROJECT_ROOT / "models" / "reviewlens_calibrated.joblib"


@lru_cache(maxsize=1)
def load_calibrated_model():
    """
    Load the calibrated model artifact once and reuse it.
    """
    if not CALIBRATED_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Calibrated model file not found: {CALIBRATED_MODEL_PATH}"
        )

    artifact = joblib.load(CALIBRATED_MODEL_PATH)

    if not isinstance(artifact, dict):
        raise TypeError("Invalid calibrated model artifact format.")

    if "vectorizer" not in artifact or "classifier" not in artifact:
        raise ValueError("Calibrated model artifact is incomplete.")

    return artifact


def predict_review_calibrated(text: str) -> dict:
    """
    Predict sentiment and return calibrated class probabilities.

    Class 0: Negative
    Class 1: Positive
    """
    if not isinstance(text, str):
        raise TypeError("Review must be a string.")

    text = text.strip()

    if not text:
        raise ValueError("Review cannot be empty.")

    artifact = load_calibrated_model()

    vectorizer = artifact["vectorizer"]
    classifier = artifact["classifier"]

    features = vectorizer.transform([text])

    prediction = int(classifier.predict(features)[0])
    probabilities = classifier.predict_proba(features)[0]

    negative_probability = float(probabilities[0])
    positive_probability = float(probabilities[1])

    sentiment = "Positive" if prediction == 1 else "Negative"

    return {
        "sentiment": sentiment,
        "label": prediction,
        "probabilities": {
            "negative": negative_probability,
            "positive": positive_probability,
        },
        "predicted_class_probability": float(probabilities[prediction]),
    }
