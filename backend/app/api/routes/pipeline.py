"""Pipeline readiness routes."""

from fastapi import APIRouter

from app.core.config import settings
from app.ml.model_a_minirocket import is_model_a_trained
from app.ml.model_b_cnn_lstm import is_model_b_trained
from app.schemas.health import PipelineStage, PipelineStatusResponse

router = APIRouter(prefix="/pipeline", tags=["Pipeline"])


@router.get("/status", response_model=PipelineStatusResponse)
def get_pipeline_status() -> PipelineStatusResponse:
    """Report real setup and pipeline status without generating fake model results."""
    saved_models = sorted(
        file.name
        for file in settings.saved_models_dir.iterdir()
        if file.is_file() and file.name != ".gitkeep"
    )
    model_a_trained = is_model_a_trained()
    model_b_trained = is_model_b_trained()
    if model_a_trained:
        saved_models.append("model_a")
    if model_b_trained:
        saved_models.append("model_b")
    saved_models = sorted(set(saved_models))

    dataset_files = [
        file
        for file in settings.data_dir.rglob("*.edf")
        if file.is_file()
    ]

    dataset_status = "ready" if dataset_files else "available"
    preprocessing_status = "ready" if dataset_files else "available"
    minirocket_status = "ready" if model_a_trained else "available"
    cnn_lstm_status = "ready" if model_b_trained else "available"
    evaluation_status = "ready" if (model_a_trained or model_b_trained) else "planned"

    stages = [
        PipelineStage(
            id="dataset_loading",
            name="EEG Dataset Loading",
            status=dataset_status,
            description="Load real PhysioNet Motor Imagery EEG recordings with MNE-Python.",
        ),
        PipelineStage(
            id="preprocessing",
            name="EEG Signal Preprocessing",
            status=preprocessing_status,
            description="8-30 Hz bandpass filtering, leakage-free splitting, and train-only normalization.",
        ),
        PipelineStage(
            id="minirocket",
            name="MiniRocket + Ridge Classifier",
            status=minirocket_status,
            description="Time-series feature transform with sktime MiniRocket and Ridge.",
        ),
        PipelineStage(
            id="cnn_lstm",
            name="CNN-LSTM Model",
            status=cnn_lstm_status,
            description="PyTorch spatio-temporal convolutional and recurrent classifier.",
        ),
        PipelineStage(
            id="evaluation",
            name="Evaluation & Confusion Matrix",
            status=evaluation_status,
            description="Accuracy, precision, recall, F1-score, and Plotly confusion matrix.",
        ),
    ]

    return PipelineStatusResponse(
        project_title=settings.project_title,
        dataset_loaded=len(dataset_files) > 0,
        models_available=saved_models,
        stages=stages,
    )
