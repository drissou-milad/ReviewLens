from ml.calibrated_predictor import predict_review_calibrated
from ml.predictor import predict_review


class PredictionService:
    """
    Application service responsible for sentiment predictions.
    """

    @staticmethod
    def analyze(text: str) -> dict:
        result = predict_review(text)

        return {
            "success": True,
            "review": text.strip(),
            "sentiment": result["sentiment"],
            "label": result["label"],
        }

    @staticmethod
    def analyze_calibrated(text: str) -> dict:
        result = predict_review_calibrated(text)

        return {
            "success": True,
            "review": text.strip(),
            "sentiment": result["sentiment"],
            "label": result["label"],
            "probabilities": result["probabilities"],
            "predicted_class_probability": result["predicted_class_probability"],
        }
