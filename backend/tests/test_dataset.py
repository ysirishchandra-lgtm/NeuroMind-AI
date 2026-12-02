"""Tests for PhysioNet EEGBCI dataset loader and /api/dataset/inspect endpoint."""

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.ml.dataset_loader import (
    CLASS_ID_TO_NAME,
    DEFAULT_MOTOR_IMAGERY_RUNS,
    FISTS_FEET_RUNS,
    LEFT_RIGHT_RUNS,
    RUN_EVENT_CLASS_MAP,
    DatasetDownloadError,
    DatasetNotFoundError,
    load_physionet_motor_imagery,
)

client = TestClient(app)


def test_four_class_mapping_is_consistent() -> None:
    assert CLASS_ID_TO_NAME == {
        0: "Left fist",
        1: "Right fist",
        2: "Both fists",
        3: "Both feet",
    }
    for run in LEFT_RIGHT_RUNS:
        assert RUN_EVENT_CLASS_MAP[run] == {"T1": 0, "T2": 1}
    for run in FISTS_FEET_RUNS:
        assert RUN_EVENT_CLASS_MAP[run] == {"T1": 2, "T2": 3}


def test_missing_local_files_raises_dataset_not_found(tmp_path: Path) -> None:
    with pytest.raises(DatasetNotFoundError):
        load_physionet_motor_imagery(
            subject=1,
            runs=DEFAULT_MOTOR_IMAGERY_RUNS,
            data_dir=tmp_path,
            download=False,
        )


def test_inspect_endpoint_returns_404_when_local_files_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.core import config

    monkeypatch.setattr(config.settings, "data_dir", tmp_path)
    response = client.get("/api/dataset/inspect?subject=1&download=false")
    assert response.status_code == 404
    assert "Missing local EDF files" in response.json()["detail"]


def test_inspect_endpoint_handles_download_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mne
    from app.core import config

    monkeypatch.setattr(config.settings, "data_dir", tmp_path)

    def _fail_download(*args, **kwargs):
        raise RuntimeError("Simulated network outage")

    monkeypatch.setattr(mne.datasets.eegbci, "load_data", _fail_download)

    with pytest.raises(DatasetDownloadError):
        load_physionet_motor_imagery(subject=1, data_dir=tmp_path, download=True)

    response = client.get("/api/dataset/inspect?subject=1&download=true")
    assert response.status_code == 502
    assert "Failed to download" in response.json()["detail"]


def test_inspect_endpoint_rejects_invalid_epoch_window() -> None:
    response = client.get("/api/dataset/inspect?tmin=2.0&tmax=1.0")
    assert response.status_code == 422


def test_load_real_physionet_subject_1_and_inspect_api() -> None:
    dataset = load_physionet_motor_imagery(
        subject=1,
        runs=DEFAULT_MOTOR_IMAGERY_RUNS,
        tmin=0.0,
        tmax=4.0,
        download=True,
    )

    assert dataset.X.ndim == 3
    assert dataset.y.ndim == 1
    assert dataset.X.shape[0] == dataset.y.shape[0]
    assert dataset.X.shape[0] > 0
    assert dataset.X.dtype == np.float32
    assert set(np.unique(dataset.y).tolist()) == {0, 1, 2, 3}

    info = dataset.get_info()
    assert info["subject"] == 1
    assert info["runs"] == [4, 8, 12, 6, 10, 14]
    assert info["num_classes"] == 4
    assert info["files_loaded"] == 6
    assert sum(info["label_distribution"].values()) == info["num_samples"]

    # Also verify the FastAPI inspection endpoint using cached local EDF files
    response = client.get("/api/dataset/inspect?subject=1&download=false")
    assert response.status_code == 200
    api_data = response.json()
    assert api_data["num_samples"] == info["num_samples"]
    assert api_data["num_channels"] == info["num_channels"]
    assert api_data["sampling_frequency_hz"] == info["sampling_frequency_hz"]
    assert api_data["signal_dimensions"] == info["signal_dimensions"]
    assert api_data["label_distribution"] == info["label_distribution"]
