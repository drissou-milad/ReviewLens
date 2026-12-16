from pydantic import BaseModel, Field

from backend.core.config import MAX_REVIEW_LENGTH


class ReviewRequest(BaseModel):
    """Input schema for a sentiment prediction."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=MAX_REVIEW_LENGTH,
        description="Customer review text",
    )


class PredictionResponse(BaseModel):
    """Output schema for a sentiment prediction."""

    success: bool
    review: str
    sentiment: str
    label: int = Field(ge=0, le=1)


class SentimentProbabilities(BaseModel):
    """Calibrated probabilities for both sentiment classes."""

    negative: float = Field(ge=0.0, le=1.0)
    positive: float = Field(ge=0.0, le=1.0)


class CalibratedPredictionResponse(BaseModel):
    """Output schema for a calibrated sentiment prediction."""

    success: bool
    review: str
    sentiment: str
    label: int = Field(ge=0, le=1)
    probabilities: SentimentProbabilities
    predicted_class_probability: float = Field(ge=0.0, le=1.0)
