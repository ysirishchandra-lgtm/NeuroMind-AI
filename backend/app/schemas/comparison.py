"""Pydantic schemas for Model A vs Model B comparison endpoint."""

from pydantic import BaseModel


class DatasetContextSummary(BaseModel):
    subject: int
    runs: list[int]
    train_samples: int
    validation_samples: int
    test_samples: int
    input_shape_per_sample: list[int]
    class_names: list[str]
    splits_match: bool


class ModelComparisonEntry(BaseModel):
    model_key: str
    model_name: str
    subject: int
    runs: list[int]
    test_accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1_score: float
    weighted_f1_score: float
    training_time_seconds: float
    inference_time_seconds: float
    confusion_matrix: list[list[int]]
    class_names: list[str]
    validation_accuracy: float
    validation_f1_score: float
    limitations: str


class ComparedModelsPair(BaseModel):
    model_a: ModelComparisonEntry
    model_b: ModelComparisonEntry


class MetricDifferences(BaseModel):
    """Model A minus Model B differences across evaluation metrics and timings."""

    test_accuracy_diff: float
    macro_precision_diff: float
    macro_recall_diff: float
    macro_f1_score_diff: float
    weighted_f1_score_diff: float
    training_time_diff_seconds: float
    inference_time_diff_seconds: float


class BestModelByMetric(BaseModel):
    test_accuracy: str
    macro_precision: str
    macro_recall: str
    macro_f1_score: str
    weighted_f1_score: str
    training_speed: str
    inference_speed: str


class OverallWinnerSummary(BaseModel):
    winner_key: str
    winner_name: str
    selection_basis: str
    summary: str


class ModelComparisonResponse(BaseModel):
    """Side-by-side comparison and analysis of saved Model A and Model B results."""

    dataset_context: DatasetContextSummary
    models: ComparedModelsPair
    metric_differences: MetricDifferences
    best_model_by_metric: BestModelByMetric
    overall_winner: OverallWinnerSummary
    analysis_notes: list[str]
    report_markdown: str
