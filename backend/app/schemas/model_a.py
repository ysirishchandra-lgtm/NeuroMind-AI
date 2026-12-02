"""Pydantic schemas for Model A (MiniRocket + Ridge Classifier) endpoints."""

from pydantic import BaseModel, Field


class ModelATrainRequest(BaseModel):
    """Training configuration for Model A."""

    subject: int = Field(default=1, ge=1, le=109)
    download: bool = Field(default=False)
    num_kernels: int = Field(default=10000, ge=84, le=20000)
    max_dilations_per_kernel: int = Field(default=32, ge=1, le=64)
    alpha_candidates: list[float] = Field(
        default=[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0],
        min_length=1,
    )
    random_seed: int = Field(default=42)


class ValidationCandidateResult(BaseModel):
    """Validation performance for one Ridge alpha candidate."""

    alpha: float
    accuracy: float
    f1_score: float


class ClassificationMetrics(BaseModel):
    """Genuine classification evaluation metrics and confusion matrix."""

    num_samples: int
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    precision_weighted: float
    recall_weighted: float
    f1_score_weighted: float
    confusion_matrix: list[list[int]]
    class_names: list[str]
    inference_time_seconds: float


class ModelAConfigSummary(BaseModel):
    num_kernels: int
    max_dilations_per_kernel: int
    num_extracted_features: int
    alpha_candidates: list[float]
    selected_alpha: float
    random_seed: int


class ModelADatasetSplitsSummary(BaseModel):
    train_samples: int
    validation_samples: int
    test_samples: int
    input_shape_per_sample: list[int]


class ModelASavedArtifacts(BaseModel):
    model_dir: str
    minirocket_transformer: str
    feature_scaler: str
    ridge_classifier: str
    preprocessing_scaler: str
    metadata: str


class ModelAEvaluationResponse(BaseModel):
    """Full training and evaluation report for Model A."""

    model_name: str
    subject: int
    runs: list[int]
    config: ModelAConfigSummary
    dataset_splits: ModelADatasetSplitsSummary
    training_time_seconds: float
    validation_search: list[ValidationCandidateResult]
    validation_metrics: ClassificationMetrics
    test_metrics: ClassificationMetrics
    saved_artifacts: ModelASavedArtifacts
    limitations: str


class ModelAPredictRequest(BaseModel):
    """Inference payload: either explicit EEG epoch tensor(s) or a held-out test index."""

    epochs: list[list[list[float]]] | list[list[float]] | None = Field(
        default=None,
        description="EEG epoch tensor shaped (n_epochs, 64, 641) or single epoch (64, 641).",
    )
    already_preprocessed: bool = Field(
        default=False,
        description="Set true if input epochs are already 8-30 Hz filtered and z-score scaled.",
    )
    use_test_sample_index: int | None = Field(
        default=None,
        ge=0,
        description="Optional index into Subject 1 held-out test split for real EEG inference.",
    )
    subject: int = Field(default=1, ge=1, le=109)


class SamplePrediction(BaseModel):
    sample_index: int
    predicted_class_id: int
    predicted_label: str
    confidence_scores: dict[str, float]
    true_class_id: int | None = None
    true_label: str | None = None


class ModelAPredictResponse(BaseModel):
    model_name: str
    num_samples: int
    inference_time_seconds: float
    predictions: list[SamplePrediction]
