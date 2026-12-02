"""FastAPI endpoints for EEG signal preprocessing and splitting."""

from fastapi import APIRouter, Body, HTTPException, status

from app.ml.data_splitting import SplitConfig, SplittingError
from app.ml.dataset_loader import (
    DEFAULT_MOTOR_IMAGERY_RUNS,
    DatasetDownloadError,
    DatasetError,
    DatasetNotFoundError,
    load_physionet_motor_imagery,
)
from app.ml.preprocessing import (
    PreprocessingConfig,
    PreprocessingError,
    prepare_eeg_splits,
)
from app.schemas.preprocessing import (
    PreprocessingConfigResponse,
    PreprocessingRunRequest,
    PreprocessingRunResponse,
)

router = APIRouter(prefix="/preprocessing", tags=["Preprocessing"])


@router.get("/config", response_model=PreprocessingConfigResponse)
def get_preprocessing_config() -> PreprocessingConfigResponse:
    """Return the default EEG preprocessing and splitting configuration."""
    p_cfg = PreprocessingConfig()
    s_cfg = SplitConfig()
    return PreprocessingConfigResponse(
        low_freq_hz=p_cfg.low_freq_hz,
        high_freq_hz=p_cfg.high_freq_hz,
        filter_order=p_cfg.filter_order,
        normalize=p_cfg.normalize,
        normalization_scope="train_only_per_channel_zscore",
        train_ratio=s_cfg.train_ratio,
        val_ratio=s_cfg.val_ratio,
        test_ratio=s_cfg.test_ratio,
        random_seed=s_cfg.random_seed,
        stratify=s_cfg.stratify,
        epoch_window_seconds={"tmin": 0.0, "tmax": 4.0},
        compatible_models=["MiniRocket + Ridge Classifier", "CNN-LSTM"],
    )


@router.post("/run", response_model=PreprocessingRunResponse)
def run_preprocessing(
    request: PreprocessingRunRequest = Body(default_factory=PreprocessingRunRequest),
) -> PreprocessingRunResponse:
    """Load EEG epochs, preprocess signals (8-30 Hz), split, and normalize on train only."""
    if request.tmax <= request.tmin:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="tmax must be greater than tmin.",
        )

    preproc_cfg = PreprocessingConfig(
        low_freq_hz=request.low_freq_hz,
        high_freq_hz=request.high_freq_hz,
        filter_order=request.filter_order,
        normalize=request.normalize,
    )
    split_cfg = SplitConfig(
        train_ratio=request.train_ratio,
        val_ratio=request.val_ratio,
        test_ratio=request.test_ratio,
        random_seed=request.random_seed,
        stratify=True,
    )

    try:
        split_cfg.validate()
        dataset = load_physionet_motor_imagery(
            subject=request.subject,
            runs=DEFAULT_MOTOR_IMAGERY_RUNS,
            tmin=request.tmin,
            tmax=request.tmax,
            download=request.download,
        )
        prepared = prepare_eeg_splits(
            dataset=dataset,
            preproc_config=preproc_cfg,
            split_config=split_cfg,
        )
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except DatasetDownloadError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    except (PreprocessingError, SplittingError, DatasetError) as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    return PreprocessingRunResponse(**prepared.get_summary())
