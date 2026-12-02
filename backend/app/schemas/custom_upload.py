"""Pydantic schemas for Custom EEG Upload validation and prediction endpoints."""

from pydantic import BaseModel


class UploadedFileInfo(BaseModel):
    filename: str
    file_size_bytes: int
    duration_seconds: float


class CustomEEGValidationDetails(BaseModel):
    is_valid_edf: bool
    compatible_for_prediction: bool
    sampling_frequency_hz: float
    expected_sampling_frequency_hz: float
    sfreq_matches: bool
    num_channels_found: int
    expected_num_channels: int
    channels_present: bool
    channels_reordered: bool
    missing_channels: list[str]
    annotations_status: str
    annotations_detected: list[str]
    event_mapping_mode: str
    ground_truth_available: bool
    annotation_message: str
    epochs_extracted: int
    extracted_epoch_shape: list[int] | None
    compatibility_issues: list[str]


class CustomEEGPreprocessingStatus(BaseModel):
    status: str
    bandpass_hz: list[float]
    filter_order: int
    normalization: str
    nonfinite_values_replaced: int


class CustomEEGValidationResponse(BaseModel):
    file_info: UploadedFileInfo
    validation: CustomEEGValidationDetails
    preprocessing: CustomEEGPreprocessingStatus
    available_models: list[str]
    research_notice: str


class UploadedEpochPrediction(BaseModel):
    sample_index: int
    predicted_class_id: int
    predicted_label: str
    confidence_scores: dict[str, float]


class UploadedModelPredictionResult(BaseModel):
    model_name: str
    num_samples: int
    inference_time_seconds: float
    class_summary: dict[str, int]
    predictions: list[UploadedEpochPrediction]


class UploadedModelResultsPair(BaseModel):
    model_a: UploadedModelPredictionResult | None = None
    model_b: UploadedModelPredictionResult | None = None


class CustomEEGPredictionResponse(CustomEEGValidationResponse):
    target_model: str
    model_results: UploadedModelResultsPair
