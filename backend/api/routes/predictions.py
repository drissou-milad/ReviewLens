from fastapi import APIRouter, HTTPException, status

from backend.schemas.prediction import (
    CalibratedPredictionResponse,
    PredictionResponse,
    ReviewRequest,
)
from backend.services.prediction_service import PredictionService

router = APIRouter(
    prefix="/predict",
    tags=["Predictions"],
)


@router.post(
    "",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
)
def predict(request: ReviewRequest):
    try:
        return PredictionService.analyze(request.text)

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        )


@router.post(
    "/calibrated",
    response_model=CalibratedPredictionResponse,
    status_code=status.HTTP_200_OK,
)
def predict_calibrated(request: ReviewRequest):
    try:
        return PredictionService.analyze_calibrated(request.text)

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        )
