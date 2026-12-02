"""FastAPI endpoint for side-by-side Model A vs Model B comparison."""

from fastapi import APIRouter, HTTPException, status

from app.ml.model_comparison import ComparisonNotReadyError, compare_saved_models
from app.schemas.comparison import ModelComparisonResponse

router = APIRouter(prefix="/models", tags=["Model Comparison"])


@router.get("/compare", response_model=ModelComparisonResponse)
def compare_models() -> ModelComparisonResponse:
    """Compare saved Model A and Model B held-out test metrics without retraining."""
    try:
        report = compare_saved_models()
    except ComparisonNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return ModelComparisonResponse(**report)
