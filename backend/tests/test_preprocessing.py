"""Tests for EEG preprocessing, leakage-free splitting, and API endpoints."""

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from app.main import app
from app.ml.data_splitting import (
    SINGLE_SUBJECT_LIMITATION_NOTE,
    SplitConfig,
    SplittingError,
    split_eeg_dataset,
)
from app.ml.dataset_loader import (
    CLASS_ID_TO_NAME,
    DEFAULT_MOTOR_IMAGERY_RUNS,
    LoadedEEGDataset,
    load_physionet_motor_imagery,
)
from app.ml.preprocessing import (
    PreprocessingConfig,
    PreprocessingError,
    apply_bandpass_filter,
    prepare_eeg_splits,
)

client = TestClient(app)


def _make_synthetic_dataset(
    n_samples: int = 40,
    n_channels: int = 4,
    n_timepoints: int = 320,
    sfreq: float = 160.0,
) -> LoadedEEGDataset:
    """Helper to build deterministic synthetic arrays for unit tests only."""
    rng = np.random.default_rng(123)
    t = np.arange(n_timepoints, dtype=np.float32) / sfreq
    # Mix 2 Hz drift + 12 Hz mu + 55 Hz high-frequency signal
    base = (
        2.0 * np.sin(2 * np.pi * 2.0 * t)
        + 1.0 * np.sin(2 * np.pi * 12.0 * t)
        + 1.5 * np.sin(2 * np.pi * 55.0 * t)
    )
    X = rng.normal(0.0, 0.05, size=(n_samples, n_channels, n_timepoints)).astype(np.float32)
    X += base[None, None, :]
    y = np.array([i % 4 for i in range(n_samples)], dtype=np.int64)
    return LoadedEEGDataset(
        X=X,
        y=y,
        class_names=dict(CLASS_ID_TO_NAME),
        channel_names=[f"Ch{i}" for i in range(n_channels)],
        sfreq=sfreq,
        tmin=0.0,
        tmax=n_timepoints / sfreq,
        subject=1,
        runs=[4, 8, 12, 6, 10, 14],
        file_paths=[],
    )


def test_validation_rejects_bad_dimensions_labels_and_frequencies() -> None:
    ds = _make_synthetic_dataset()

    bad_dim_ds = LoadedEEGDataset(**{**ds.__dict__, "X": np.zeros((10, 4), dtype=np.float32)})
    with pytest.raises(PreprocessingError, match="3D NumPy array"):
        prepare_eeg_splits(bad_dim_ds)

    bad_label_ds = LoadedEEGDataset(**{**ds.__dict__, "y": np.full(len(ds.y), 9, dtype=np.int64)})
    with pytest.raises(PreprocessingError, match="Unexpected class label IDs"):
        prepare_eeg_splits(bad_label_ds)

    with pytest.raises(PreprocessingError, match="below Nyquist"):
        prepare_eeg_splits(ds, preproc_config=PreprocessingConfig(low_freq_hz=8.0, high_freq_hz=85.0))


def test_nan_and_inf_handling() -> None:
    ds = _make_synthetic_dataset(n_samples=24)
    ds.X[0, 1, 10] = np.nan
    ds.X[3, 2, 50] = np.inf

    prepared = prepare_eeg_splits(ds)
    assert prepared.nonfinite_values_replaced == 2
    assert np.all(np.isfinite(prepared.X_train))
    assert np.all(np.isfinite(prepared.X_val))
    assert np.all(np.isfinite(prepared.X_test))

    # Entire channel trace non-finite must raise a clear error
    all_nan_ds = _make_synthetic_dataset(n_samples=24)
    all_nan_ds.X[2, 0, :] = np.nan
    with pytest.raises(PreprocessingError, match="contains only NaN/Inf"):
        prepare_eeg_splits(all_nan_ds)


def test_bandpass_filter_attenuates_out_of_band_frequencies() -> None:
    sfreq = 160.0
    t = np.arange(640, dtype=np.float64) / sfreq
    low_drift = np.sin(2 * np.pi * 1.5 * t)[None, None, :]
    in_band_mu = np.sin(2 * np.pi * 12.0 * t)[None, None, :]
    high_noise = np.sin(2 * np.pi * 55.0 * t)[None, None, :]

    filtered_low = apply_bandpass_filter(low_drift, sfreq=sfreq, low_freq_hz=8.0, high_freq_hz=30.0)
    filtered_mu = apply_bandpass_filter(in_band_mu, sfreq=sfreq, low_freq_hz=8.0, high_freq_hz=30.0)
    filtered_high = apply_bandpass_filter(high_noise, sfreq=sfreq, low_freq_hz=8.0, high_freq_hz=30.0)

    assert np.std(filtered_low) < 0.05
    assert np.std(filtered_high) < 0.05
    assert np.std(filtered_mu) > 0.60


def test_normalization_fits_strictly_on_training_split_without_leakage() -> None:
    ds_clean = _make_synthetic_dataset(n_samples=40)
    ds_perturbed = _make_synthetic_dataset(n_samples=40)

    # First find which indices belong to test split for seed=42
    baseline = prepare_eeg_splits(ds_clean, split_config=SplitConfig(random_seed=42))
    test_indices = baseline.splits_meta.test_indices

    # Inject a massive shift ONLY into test samples
    ds_perturbed.X[test_indices] += 1000.0
    perturbed = prepare_eeg_splits(ds_perturbed, split_config=SplitConfig(random_seed=42))

    # Training scaler statistics and normalized train/val splits must be identical
    np.testing.assert_allclose(baseline.scaler.mean_, perturbed.scaler.mean_, atol=1e-6)
    np.testing.assert_allclose(baseline.scaler.std_, perturbed.scaler.std_, atol=1e-6)
    np.testing.assert_allclose(baseline.X_train, perturbed.X_train, atol=1e-6)
    np.testing.assert_allclose(baseline.X_val, perturbed.X_val, atol=1e-6)

    # Training split channels should have ~0 mean and ~1 std
    train_means = np.mean(baseline.X_train, axis=(0, 2))
    train_stds = np.std(baseline.X_train, axis=(0, 2))
    np.testing.assert_allclose(train_means, 0.0, atol=1e-5)
    np.testing.assert_allclose(train_stds, 1.0, atol=1e-5)


def test_split_reproducibility_disjointness_and_multi_subject_groups() -> None:
    ds = _make_synthetic_dataset(n_samples=40)
    s1 = split_eeg_dataset(ds.X, ds.y, config=SplitConfig(random_seed=42))
    s2 = split_eeg_dataset(ds.X, ds.y, config=SplitConfig(random_seed=42))

    np.testing.assert_array_equal(s1.train_indices, s2.train_indices)
    np.testing.assert_array_equal(s1.val_indices, s2.val_indices)
    np.testing.assert_array_equal(s1.test_indices, s2.test_indices)
    assert s1.single_subject_limitation == SINGLE_SUBJECT_LIMITATION_NOTE

    train_set = set(s1.train_indices.tolist())
    val_set = set(s1.val_indices.tolist())
    test_set = set(s1.test_indices.tolist())
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)
    assert len(train_set | val_set | test_set) == 40

    # Multi-subject group split keeps each subject in exactly one split
    subject_ids = np.repeat(np.arange(1, 11), 4)
    multi = split_eeg_dataset(ds.X, ds.y, subject_ids=subject_ids)
    assert multi.split_strategy == "subject_group_split"
    assert multi.single_subject_limitation is None
    train_subs = set(subject_ids[multi.train_indices].tolist())
    val_subs = set(subject_ids[multi.val_indices].tolist())
    test_subs = set(subject_ids[multi.test_indices].tolist())
    assert train_subs.isdisjoint(val_subs)
    assert train_subs.isdisjoint(test_subs)
    assert val_subs.isdisjoint(test_subs)

    with pytest.raises(SplittingError):
        SplitConfig(train_ratio=0.5, val_ratio=0.3, test_ratio=0.3).validate()


def test_real_subject_1_preprocessing_and_api_endpoints() -> None:
    # Verify config inspection endpoint
    cfg_res = client.get("/api/preprocessing/config")
    assert cfg_res.status_code == 200
    cfg_data = cfg_res.json()
    assert cfg_data["low_freq_hz"] == 8.0
    assert cfg_data["high_freq_hz"] == 30.0
    assert cfg_data["normalization_scope"] == "train_only_per_channel_zscore"

    # Verify direct Python pipeline on real PhysioNet Subject 1 data
    dataset = load_physionet_motor_imagery(
        subject=1,
        runs=DEFAULT_MOTOR_IMAGERY_RUNS,
        download=True,
    )
    prepared = prepare_eeg_splits(dataset)

    assert prepared.X_train.ndim == 3
    assert prepared.X_train.dtype == np.float32
    assert prepared.y_train.dtype == np.int64
    assert prepared.X_train.shape[1:] == (64, 641)
    assert prepared.X_val.shape[1:] == (64, 641)
    assert prepared.X_test.shape[1:] == (64, 641)
    assert len(prepared.y_train) + len(prepared.y_val) + len(prepared.y_test) == 90

    # Check PyTorch tensor compatibility for Model B (CNN-LSTM) without training
    tensor_batch = torch.from_numpy(prepared.X_train[:4])
    assert tensor_batch.shape == (4, 64, 641)
    assert tensor_batch.dtype == torch.float32

    # Verify API run endpoint
    run_res = client.post("/api/preprocessing/run", json={"subject": 1, "download": False})
    assert run_res.status_code == 200
    run_data = run_res.json()
    assert run_data["preprocessing"]["bandpass_hz"] == [8.0, 30.0]
    assert run_data["preprocessing"]["normalization"] == "per_channel_zscore_train_only"
    assert run_data["splits"]["train"]["num_samples"] == len(prepared.y_train)
    assert run_data["splits"]["validation"]["num_samples"] == len(prepared.y_val)
    assert run_data["splits"]["test"]["num_samples"] == len(prepared.y_test)

    # Verify invalid frequency rejection
    bad_res = client.post(
        "/api/preprocessing/run",
        json={"subject": 1, "download": False, "high_freq_hz": 90.0},
    )
    assert bad_res.status_code == 422
