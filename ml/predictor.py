from functools import lru_cache

import joblib

from backend.core.config import MODEL_PATH


@lru_cache(maxsize=1)
def load_model():
    """
    Load the trained model once and reuse it.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    return joblib.load(MODEL_PATH)


def predict_review(text: str) -> dict:
    """
    Predict the sentiment of a customer review.
    """

    if not isinstance(text, str):
        raise TypeError("Review must be a string.")

    text = text.strip()

    if not text:
        raise ValueError("Review cannot be empty.")

    model = load_model()
    prediction = int(model.predict([text])[0])

    sentiment = "Positive" if prediction == 1 else "Negative"

    return {"sentiment": sentiment, "label": prediction}
