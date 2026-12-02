"""Pydantic schemas for Model B (CNN-LSTM) endpoints."""

from pydantic import BaseModel, Field


class ModelBTrainRequest(BaseModel):
    """Training and validation-tuning configuration for Model B."""

    subject: int = Field(default=1, ge=1, le=109)
    download: bool = Field(default=False)
    conv1_channels: int = Field(default=32, ge=4, le=128)
    conv2_channels: int = Field(default=48, ge=4, le=128)
    lstm_hidden_size: int = Field(default=32, ge=4, le=256)
    lstm_num_layers: int = Field(default=1, ge=1, le=2)
    batch_size: int = Field(default=8, ge=1, le=64)
    max_epochs: int = Field(default=35, ge=1, le=100)
    patience: int = Field(default=7, ge=1, le=50)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    learning_rate_candidates: list[float] = Field(default=[1e-3, 5e-4], min_length=1)
    dropout_candidates: list[float] = Field(default=[0.3, 0.5], min_length=1)
    random_seed: int = Field(default=42)


class ModelBRuntimeInfo(BaseModel):
    device: str
    torch_version: str
    cpu_threads: int
    trainable_parameters: int


class ModelBConfigSummary(BaseModel):
    conv1_channels: int
    conv2_channels: int
    lstm_hidden_size: int
    lstm_num_layers: int
    batch_size: int
    max_epochs: int
    patience: int
    weight_decay: float
    learning_rate_candidates: list[float]
    dropout_candidates: list[float]
    selected_learning_rate: float
    selected_dropout: float
    best_epoch: int
    epochs_trained: int
    random_seed: int


class ModelBValidationCandidateResult(BaseModel):
    learning_rate: float
    dropout: float
    best_epoch: int
    epochs_trained: int
    best_val_loss: float
    accuracy: float
    f1_score: float


class EpochHistoryEntry(BaseModel):
    epoch: int
    train_loss: float
    val_loss: float
    val_accuracy: float
    val_f1_score: float


class ModelBClassificationMetrics(BaseModel):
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


class ModelBDatasetSplitsSummary(BaseModel):
    train_samples: int
    validation_samples: int
    test_samples: int
    input_shape_per_sample: list[int]


class ModelBSavedArtifacts(BaseModel):
    model_dir: str
    weights: str
    preprocessing_scaler: str
    metadata: str


class ModelBEvaluationResponse(BaseModel):
    """Full training and evaluation report for Model B (CNN-LSTM)."""

    model_name: str
    subject: int
    runs: list[int]
    runtime: ModelBRuntimeInfo
    config: ModelBConfigSummary
    dataset_splits: ModelBDatasetSplitsSummary
    training_time_seconds: float
    validation_search: list[ModelBValidationCandidateResult]
    best_epoch_history: list[EpochHistoryEntry]
    validation_metrics: ModelBClassificationMetrics
    test_metrics: ModelBClassificationMetrics
    saved_artifacts: ModelBSavedArtifacts
    limitations: str


class ModelBPredictRequest(BaseModel):
    """Inference payload: explicit EEG epoch tensor(s) or a held-out test index."""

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


class ModelBSamplePrediction(BaseModel):
    sample_index: int
    predicted_class_id: int
    predicted_label: str
    confidence_scores: dict[str, float]
    true_class_id: int | None = None
    true_label: str | None = None


class ModelBPredictResponse(BaseModel):
    model_name: str
    num_samples: int
    inference_time_seconds: float
    predictions: list[ModelBSamplePrediction]
