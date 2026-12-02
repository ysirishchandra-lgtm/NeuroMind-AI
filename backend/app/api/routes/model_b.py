"""FastAPI routes for Model B: CNN-LSTM."""

from fastapi import APIRouter, Body, HTTPException, status

from app.ml.data_splitting import SplitConfig
from app.ml.dataset_loader import (
    CLASS_ID_TO_NAME,
    DEFAULT_MOTOR_IMAGERY_RUNS,
    DatasetDownloadError,
    DatasetError,
    DatasetNotFoundError,
    load_physionet_motor_imagery,
)
from app.ml.model_b_cnn_lstm import (
    ModelBConfig,
    ModelBError,
    ModelBNotTrainedError,
    load_model_b_evaluation,
    predict_with_model_b,
    train_and_evaluate_model_b,
)
from app.ml.preprocessing import PreprocessingConfig, PreprocessingError, prepare_eeg_splits
from app.schemas.model_b import (
    ModelBEvaluationResponse,
    ModelBPredictRequest,
    ModelBPredictResponse,
    ModelBTrainRequest,
)

router = APIRouter(prefix="/models/model-b", tags=["Model B - CNN-LSTM"])


@router.post("/train", response_model=ModelBEvaluationResponse)
def train_model_b(
    request: ModelBTrainRequest = Body(default_factory=ModelBTrainRequest),
) -> ModelBEvaluationResponse:
    """Train CNN-LSTM on training split, tune & early-stop on val, evaluate once on test."""
    try:
        model_cfg = ModelBConfig(
            conv1_channels=request.conv1_channels,
            conv2_channels=request.conv2_channels,
            lstm_hidden_size=request.lstm_hidden_size,
            lstm_num_layers=request.lstm_num_layers,
            batch_size=request.batch_size,
            max_epochs=request.max_epochs,
            patience=request.patience,
            weight_decay=request.weight_decay,
            learning_rate_candidates=tuple(request.learning_rate_candidates),
            dropout_candidates=tuple(request.dropout_candidates),
            random_seed=request.random_seed,
        )
        model_cfg.validate()

        dataset = load_physionet_motor_imagery(
            subject=request.subject,
            runs=DEFAULT_MOTOR_IMAGERY_RUNS,
            download=request.download,
        )
        prepared = prepare_eeg_splits(
            dataset=dataset,
            preproc_config=PreprocessingConfig(),
            split_config=SplitConfig(random_seed=request.random_seed),
        )
        report = train_and_evaluate_model_b(prepared=prepared, config=model_cfg)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except DatasetDownloadError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    except (ModelBError, PreprocessingError, DatasetError) as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    return ModelBEvaluationResponse(**report)


@router.get("/evaluate", response_model=ModelBEvaluationResponse)
def evaluate_model_b() -> ModelBEvaluationResponse:
    """Return held-out evaluation metrics and metadata for the trained Model B."""
    try:
        report = load_model_b_evaluation()
    except ModelBNotTrainedError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return ModelBEvaluationResponse(**report)


@router.post("/predict", response_model=ModelBPredictResponse)
def predict_model_b(request: ModelBPredictRequest) -> ModelBPredictResponse:
    """Predict motor imagery class using trained CNN-LSTM weights."""
    if request.epochs is None and request.use_test_sample_index is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Provide either 'epochs' tensor data or 'use_test_sample_index'.",
        )

    try:
        if request.epochs is not None:
            result = predict_with_model_b(
                epochs=request.epochs,
                already_preprocessed=request.already_preprocessed,
            )
        else:
            dataset = load_physionet_motor_imagery(
                subject=request.subject,
                runs=DEFAULT_MOTOR_IMAGERY_RUNS,
                download=False,
            )
            metadata = load_model_b_evaluation()
            seed = int(metadata["config"]["random_seed"])
            prepared = prepare_eeg_splits(
                dataset=dataset,
                preproc_config=PreprocessingConfig(),
                split_config=SplitConfig(random_seed=seed),
            )
            idx = int(request.use_test_sample_index)
            if idx < 0 or idx >= len(prepared.y_test):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"use_test_sample_index {idx} out of range [0, {len(prepared.y_test) - 1}].",
                )
            true_class_id = int(prepared.y_test[idx])
            true_label = CLASS_ID_TO_NAME[true_class_id]
            result = predict_with_model_b(
                epochs=prepared.X_test[idx : idx + 1],
                already_preprocessed=True,
            )
            result["predictions"][0]["sample_index"] = idx
            result["predictions"][0]["true_class_id"] = true_class_id
            result["predictions"][0]["true_label"] = true_label
    except ModelBNotTrainedError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except (ModelBError, PreprocessingError, DatasetError) as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    return ModelBPredictResponse(**result)
