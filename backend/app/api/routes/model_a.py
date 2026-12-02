"""FastAPI routes for Model A: MiniRocket + Ridge Classifier."""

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
from app.ml.model_a_minirocket import (
    ModelAConfig,
    ModelAError,
    ModelANotTrainedError,
    load_model_a_evaluation,
    predict_with_model_a,
    train_and_evaluate_model_a,
)
from app.ml.preprocessing import PreprocessingConfig, PreprocessingError, prepare_eeg_splits
from app.schemas.model_a import (
    ModelAEvaluationResponse,
    ModelAPredictRequest,
    ModelAPredictResponse,
    ModelATrainRequest,
)

router = APIRouter(prefix="/models/model-a", tags=["Model A - MiniRocket + Ridge"])


@router.post("/train", response_model=ModelAEvaluationResponse)
def train_model_a(
    request: ModelATrainRequest = Body(default_factory=ModelATrainRequest),
) -> ModelAEvaluationResponse:
    """Train MiniRocket + Ridge on preprocessed training split, tune on val, evaluate on test."""
    try:
        model_cfg = ModelAConfig(
            num_kernels=request.num_kernels,
            max_dilations_per_kernel=request.max_dilations_per_kernel,
            alpha_candidates=tuple(request.alpha_candidates),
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
        report = train_and_evaluate_model_a(prepared=prepared, config=model_cfg)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except DatasetDownloadError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    except (ModelAError, PreprocessingError, DatasetError) as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    return ModelAEvaluationResponse(**report)


@router.get("/evaluate", response_model=ModelAEvaluationResponse)
def evaluate_model_a() -> ModelAEvaluationResponse:
    """Return held-out evaluation metrics and metadata for the trained Model A."""
    try:
        report = load_model_a_evaluation()
    except ModelANotTrainedError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return ModelAEvaluationResponse(**report)


@router.post("/predict", response_model=ModelAPredictResponse)
def predict_model_a(request: ModelAPredictRequest) -> ModelAPredictResponse:
    """Predict motor imagery class for provided EEG epochs or a held-out test sample."""
    if request.epochs is None and request.use_test_sample_index is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Provide either 'epochs' tensor data or 'use_test_sample_index'.",
        )

    true_class_id: int | None = None
    true_label: str | None = None

    try:
        if request.epochs is not None:
            result = predict_with_model_a(
                epochs=request.epochs,
                already_preprocessed=request.already_preprocessed,
            )
        else:
            dataset = load_physionet_motor_imagery(
                subject=request.subject,
                runs=DEFAULT_MOTOR_IMAGERY_RUNS,
                download=False,
            )
            metadata = load_model_a_evaluation()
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
            result = predict_with_model_a(
                epochs=prepared.X_test[idx : idx + 1],
                already_preprocessed=True,
            )
            result["predictions"][0]["sample_index"] = idx
            result["predictions"][0]["true_class_id"] = true_class_id
            result["predictions"][0]["true_label"] = true_label
    except ModelANotTrainedError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except (ModelAError, PreprocessingError, DatasetError) as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    return ModelAPredictResponse(**result)
