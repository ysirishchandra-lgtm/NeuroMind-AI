"""Pydantic schemas for EEG preprocessing configuration and execution endpoints."""

from pydantic import BaseModel, Field


class PreprocessingRunRequest(BaseModel):
    """Parameters for running EEG preprocessing and dataset splitting."""

    subject: int = Field(default=1, ge=1, le=109)
    download: bool = Field(default=False)
    tmin: float = Field(default=0.0)
    tmax: float = Field(default=4.0, gt=0.0)
    low_freq_hz: float = Field(default=8.0, gt=0.0)
    high_freq_hz: float = Field(default=30.0, gt=0.0)
    filter_order: int = Field(default=4, ge=1, le=8)
    normalize: bool = Field(default=True)
    train_ratio: float = Field(default=0.70, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)
    test_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)
    random_seed: int = Field(default=42)


class PreprocessingConfigResponse(BaseModel):
    """Default preprocessing and splitting configuration."""

    low_freq_hz: float
    high_freq_hz: float
    filter_order: int
    normalize: bool
    normalization_scope: str
    train_ratio: float
    val_ratio: float
    test_ratio: float
    random_seed: int
    stratify: bool
    epoch_window_seconds: dict[str, float]
    compatible_models: list[str]


class SplitDetail(BaseModel):
    """Sample count, array dimensions, and class counts for one split."""

    num_samples: int
    dimensions: list[int]
    class_counts: dict[str, int]


class SplitsSummary(BaseModel):
    """Train, validation, and test split details."""

    split_strategy: str
    random_seed: int
    single_subject_limitation: str | None
    train: SplitDetail
    validation: SplitDetail
    test: SplitDetail


class PreprocessingSummary(BaseModel):
    """Applied preprocessing parameters and train-fitted scaler bounds."""

    bandpass_hz: list[float]
    filter_order: int
    normalization: str
    nonfinite_values_replaced: int
    train_scaler_mean_range: list[float] | None
    train_scaler_std_range: list[float] | None


class ModelCompatibilityInfo(BaseModel):
    """How Model A and Model B consume the prepared tensors."""

    tensor_shape_format: str
    dtype: str
    minirocket_ridge: str
    cnn_lstm: str


class PreprocessingRunResponse(BaseModel):
    """Response payload returned after running EEG preprocessing."""

    subject: int
    runs: list[int]
    sampling_frequency_hz: float
    num_channels: int
    num_timepoints: int
    num_classes: int
    class_mapping: dict[str, str]
    preprocessing: PreprocessingSummary
    splits: SplitsSummary
    model_compatibility: ModelCompatibilityInfo
