"""EEG signal preprocessing shared by MiniRocket + Ridge and CNN-LSTM.

Pipeline steps:
1. Validate EEG tensor dimensions ``(n_samples, n_channels, n_timepoints)``,
   sampling frequency, and four-class integer labels.
2. Detect and sanitize isolated NaN / Inf values before filtering (raising an error
   if an entire epoch-channel is non-finite).
3. Apply a zero-phase 8-30 Hz Butterworth bandpass filter (mu and beta bands).
4. Split data into train / validation / test sets BEFORE fitting normalization.
5. Fit per-channel mean and standard deviation ONLY on ``X_train`` and transform
   ``X_train``, ``X_val``, and ``X_test`` without data leakage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt

from app.ml.data_splitting import DatasetSplits, SplitConfig, split_eeg_dataset
from app.ml.dataset_loader import CLASS_ID_TO_NAME, LoadedEEGDataset


class PreprocessingError(Exception):
    """Raised when EEG preprocessing inputs or parameters are invalid."""


@dataclass(frozen=True)
class PreprocessingConfig:
    """Configuration for 8-30 Hz EEG filtering and train-only normalization."""

    low_freq_hz: float = 8.0
    high_freq_hz: float = 30.0
    filter_order: int = 4
    normalize: bool = True
    eps: float = 1e-8

    def validate(self, sfreq: float, n_timepoints: int) -> None:
        """Validate filter cutoff frequencies and signal length against Nyquist."""
        if sfreq <= 0.0 or not np.isfinite(sfreq):
            raise PreprocessingError(f"Sampling frequency must be positive and finite; got {sfreq}.")
        nyquist = sfreq / 2.0
        if self.low_freq_hz <= 0.0 or self.high_freq_hz <= self.low_freq_hz:
            raise PreprocessingError(
                f"Invalid bandpass range [{self.low_freq_hz}, {self.high_freq_hz}] Hz."
            )
        if self.high_freq_hz >= nyquist:
            raise PreprocessingError(
                f"high_freq_hz ({self.high_freq_hz} Hz) must be below Nyquist ({nyquist} Hz)."
            )
        if self.filter_order < 1:
            raise PreprocessingError(f"filter_order must be >= 1; got {self.filter_order}.")

        # sosfiltfilt requires signal length > padlen (3 * (2 * n_sections + 1))
        min_required_length = 3 * (2 * self.filter_order + 1) + 1
        if n_timepoints < min_required_length:
            raise PreprocessingError(
                f"Signal length ({n_timepoints} samples) is too short for "
                f"order-{self.filter_order} zero-phase filtering (need >= {min_required_length})."
            )


class ChannelStandardScaler:
    """Per-channel z-score normalizer fitted strictly on training EEG epochs."""

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = eps
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.n_channels_: int | None = None

    @property
    def is_fitted(self) -> bool:
        return self.mean_ is not None and self.std_ is not None

    def fit(self, X_train: np.ndarray) -> ChannelStandardScaler:
        """Compute per-channel mean and std across training epochs and timepoints."""
        if X_train.ndim != 3 or X_train.shape[0] == 0:
            raise PreprocessingError(
                f"Expected non-empty 3D training array for scaler.fit, got {X_train.shape}."
            )
        if not np.all(np.isfinite(X_train)):
            raise PreprocessingError("Training array contains NaN or Inf during scaler fit.")

        mean = np.mean(X_train, axis=(0, 2), keepdims=True, dtype=np.float64)
        std = np.std(X_train, axis=(0, 2), keepdims=True, dtype=np.float64)
        std = np.where(std < self.eps, 1.0, std)

        self.mean_ = mean.astype(np.float32)
        self.std_ = std.astype(np.float32)
        self.n_channels_ = int(X_train.shape[1])
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Standardize an EEG split using previously fitted training statistics."""
        if not self.is_fitted:
            raise PreprocessingError("ChannelStandardScaler must be fitted before calling transform.")
        if X.ndim != 3:
            raise PreprocessingError(f"Expected 3D EEG array for transform, got {X.shape}.")
        if X.shape[1] != self.n_channels_:
            raise PreprocessingError(
                f"Channel mismatch in scaler.transform: expected {self.n_channels_}, got {X.shape[1]}."
            )
        if not np.all(np.isfinite(X)):
            raise PreprocessingError("Input array contains NaN or Inf during scaler transform.")

        scaled = (X.astype(np.float32, copy=False) - self.mean_) / self.std_
        return scaled.astype(np.float32, copy=False)

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        """Fit on training data and return standardized training epochs."""
        return self.fit(X_train).transform(X_train)


def validate_eeg_inputs(
    X: np.ndarray,
    y: np.ndarray,
    valid_class_ids: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate EEG epoch array dimensions and four-class label integrity."""
    if not isinstance(X, np.ndarray) or X.ndim != 3:
        shape_info = getattr(X, "shape", type(X).__name__)
        raise PreprocessingError(
            f"EEG data X must be a 3D NumPy array (samples, channels, timepoints); got {shape_info}."
        )
    if any(dim <= 0 for dim in X.shape):
        raise PreprocessingError(f"EEG data X must have non-zero dimensions; got {X.shape}.")

    if not isinstance(y, np.ndarray) or y.ndim != 1:
        shape_info = getattr(y, "shape", type(y).__name__)
        raise PreprocessingError(f"Labels y must be a 1D NumPy array; got {shape_info}.")
    if y.shape[0] != X.shape[0]:
        raise PreprocessingError(
            f"Sample count mismatch: X has {X.shape[0]} samples while y has {y.shape[0]} labels."
        )
    if not np.issubdtype(y.dtype, np.integer):
        raise PreprocessingError(f"Labels y must have an integer dtype; got {y.dtype}.")

    allowed = valid_class_ids if valid_class_ids is not None else set(CLASS_ID_TO_NAME.keys())
    observed = set(int(v) for v in np.unique(y))
    unexpected = observed - allowed
    if unexpected:
        raise PreprocessingError(
            f"Unexpected class label IDs {sorted(unexpected)}. Allowed: {sorted(allowed)}."
        )

    return X.astype(np.float32, copy=False), y.astype(np.int64, copy=False)


def sanitize_nonfinite_values(X: np.ndarray) -> tuple[np.ndarray, int]:
    """Replace isolated NaN/Inf values with finite epoch-channel means.

    Raises PreprocessingError if any entire (epoch, channel) trace contains no finite values.
    """
    finite_mask = np.isfinite(X)
    if np.all(finite_mask):
        return X, 0

    nonfinite_count = int(np.size(X) - np.count_nonzero(finite_mask))
    cleaned = X.astype(np.float32, copy=True)

    # Check each (epoch, channel) trace that has at least one non-finite sample
    bad_traces = np.argwhere(~np.all(finite_mask, axis=-1))
    for epoch_idx, ch_idx in bad_traces:
        trace = cleaned[epoch_idx, ch_idx]
        trace_finite = finite_mask[epoch_idx, ch_idx]
        if not np.any(trace_finite):
            raise PreprocessingError(
                f"Epoch {epoch_idx}, channel {ch_idx} contains only NaN/Inf values."
            )
        fill_value = float(np.mean(trace[trace_finite], dtype=np.float64))
        trace[~trace_finite] = fill_value

    return cleaned, nonfinite_count


def apply_bandpass_filter(
    X: np.ndarray,
    sfreq: float,
    low_freq_hz: float = 8.0,
    high_freq_hz: float = 30.0,
    filter_order: int = 4,
) -> np.ndarray:
    """Apply zero-phase Butterworth bandpass filtering along the time axis."""
    sos = butter(
        N=filter_order,
        Wn=[low_freq_hz, high_freq_hz],
        btype="bandpass",
        fs=sfreq,
        output="sos",
    )
    filtered = sosfiltfilt(sos, X.astype(np.float64, copy=False), axis=-1)
    if not np.all(np.isfinite(filtered)):
        raise PreprocessingError("Bandpass filtering produced non-finite values.")
    return filtered.astype(np.float32)


@dataclass
class PreparedEEGData:
    """Preprocessed, leakage-free EEG splits ready for MiniRocket and CNN-LSTM."""

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    scaler: ChannelStandardScaler | None
    preproc_config: PreprocessingConfig
    split_config: SplitConfig
    splits_meta: DatasetSplits
    class_names: dict[int, str]
    channel_names: list[str]
    sfreq: float
    subject: int
    runs: list[int]
    nonfinite_values_replaced: int

    def get_summary(self) -> dict:
        """Return processed dimensions, class counts, and leakage-free configuration details."""
        n_channels = int(self.X_train.shape[1])
        n_timepoints = int(self.X_train.shape[2])
        split_summary = self.splits_meta.get_summary()

        train_mean_range = None
        train_std_range = None
        if self.scaler is not None and self.scaler.mean_ is not None and self.scaler.std_ is not None:
            train_mean_range = [
                float(np.min(self.scaler.mean_)),
                float(np.max(self.scaler.mean_)),
            ]
            train_std_range = [
                float(np.min(self.scaler.std_)),
                float(np.max(self.scaler.std_)),
            ]

        return {
            "subject": self.subject,
            "runs": self.runs,
            "sampling_frequency_hz": float(self.sfreq),
            "num_channels": n_channels,
            "num_timepoints": n_timepoints,
            "num_classes": len(self.class_names),
            "class_mapping": {str(k): v for k, v in self.class_names.items()},
            "preprocessing": {
                "bandpass_hz": [
                    self.preproc_config.low_freq_hz,
                    self.preproc_config.high_freq_hz,
                ],
                "filter_order": self.preproc_config.filter_order,
                "normalization": "per_channel_zscore_train_only"
                if self.preproc_config.normalize
                else "disabled",
                "nonfinite_values_replaced": self.nonfinite_values_replaced,
                "train_scaler_mean_range": train_mean_range,
                "train_scaler_std_range": train_std_range,
            },
            "splits": split_summary,
            "model_compatibility": {
                "tensor_shape_format": "[samples, channels, timepoints]",
                "dtype": str(self.X_train.dtype),
                "minirocket_ridge": (
                    f"Accepts 3D NumPy arrays ({self.X_train.shape[0]}, {n_channels}, {n_timepoints}) "
                    "directly in sktime MiniRocket.fit_transform(X_train)."
                ),
                "cnn_lstm": (
                    f"Accepts torch.from_numpy(X_...) tensors of shape (batch, {n_channels}, {n_timepoints}) "
                    "with int64 class targets y."
                ),
            },
        }


def prepare_eeg_splits(
    dataset: LoadedEEGDataset,
    preproc_config: PreprocessingConfig | None = None,
    split_config: SplitConfig | None = None,
    subject_ids: np.ndarray | None = None,
) -> PreparedEEGData:
    """Validate, clean, bandpass-filter, split, and train-only normalize EEG data.

    Ensures strict leakage prevention:
    1. Per-epoch bandpass filtering (no cross-sample statistics).
    2. Stratified (or subject-group) splitting BEFORE any dataset-level statistics.
    3. Channel-wise z-score normalization fitted ONLY on ``X_train``.
    """
    p_cfg = preproc_config or PreprocessingConfig()
    s_cfg = split_config or SplitConfig()

    X_valid, y_valid = validate_eeg_inputs(
        dataset.X,
        dataset.y,
        valid_class_ids=set(dataset.class_names.keys()),
    )
    p_cfg.validate(sfreq=dataset.sfreq, n_timepoints=X_valid.shape[2])

    X_clean, nonfinite_replaced = sanitize_nonfinite_values(X_valid)
    X_filtered = apply_bandpass_filter(
        X_clean,
        sfreq=dataset.sfreq,
        low_freq_hz=p_cfg.low_freq_hz,
        high_freq_hz=p_cfg.high_freq_hz,
        filter_order=p_cfg.filter_order,
    )

    splits = split_eeg_dataset(
        X=X_filtered,
        y=y_valid,
        config=s_cfg,
        subject_ids=subject_ids,
        class_names=dataset.class_names,
    )

    scaler: ChannelStandardScaler | None = None
    if p_cfg.normalize:
        scaler = ChannelStandardScaler(eps=p_cfg.eps)
        X_train = scaler.fit_transform(splits.X_train)
        X_val = scaler.transform(splits.X_val)
        X_test = scaler.transform(splits.X_test)
    else:
        X_train = splits.X_train
        X_val = splits.X_val
        X_test = splits.X_test

    return PreparedEEGData(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=splits.y_train,
        y_val=splits.y_val,
        y_test=splits.y_test,
        scaler=scaler,
        preproc_config=p_cfg,
        split_config=s_cfg,
        splits_meta=splits,
        class_names=dict(dataset.class_names),
        channel_names=list(dataset.channel_names),
        sfreq=dataset.sfreq,
        subject=dataset.subject,
        runs=list(dataset.runs),
        nonfinite_values_replaced=nonfinite_replaced,
    )
