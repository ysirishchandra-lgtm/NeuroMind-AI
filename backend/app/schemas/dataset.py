"""Pydantic schemas for EEG dataset inspection endpoints."""

from pydantic import BaseModel


class EpochWindow(BaseModel):
    """Epoch start and end offsets relative to cue onset in seconds."""

    tmin: float
    tmax: float


class DatasetInfoResponse(BaseModel):
    """Detailed real statistics for the loaded PhysioNet EEGBCI dataset."""

    dataset_name: str
    subject: int
    runs: list[int]
    num_samples: int
    num_channels: int
    num_timepoints: int
    sampling_frequency_hz: float
    num_classes: int
    class_mapping: dict[str, str]
    label_distribution: dict[str, int]
    signal_dimensions: list[int]
    channel_names: list[str]
    epoch_window_seconds: EpochWindow
    files_loaded: int
