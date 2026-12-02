"""Tests for Custom EEG Upload & Prediction (validation, security, compatibility, inference)."""

import hashlib
from pathlib import Path

import mne
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app
from app.ml.custom_eeg_upload import (
    MAX_EDF_UPLOAD_BYTES,
    CustomUploadValidationError,
    validate_upload_metadata,
)
from app.ml.dataset_loader import DEFAULT_MOTOR_IMAGERY_RUNS, find_local_eegbci_files, get_eegbci_data_dir

client = TestClient(app)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_raw_array(
    ch_names: list[str],
    sfreq: float = 160.0,
    duration_s: float = 10.0,
    annotations: list[tuple[float, float, str]] | None = None,
) -> mne.io.RawArray:
    rng = np.random.default_rng(42)
    n_times = int(sfreq * duration_s)
    data = rng.normal(0.0, 1e-5, size=(len(ch_names), n_times))
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose=False)
    if annotations:
        onsets, durations, descriptions = zip(*annotations)
        raw.set_annotations(
            mne.Annotations(onset=list(onsets), duration=list(durations), description=list(descriptions))
        )
    return raw


def test_upload_metadata_security_checks() -> None:
    assert validate_upload_metadata("../secret/../../S001R04.edf", 1024) == "S001R04.edf"

    with pytest.raises(CustomUploadValidationError, match="Unsupported file type"):
        validate_upload_metadata("payload.exe", 512)

    with pytest.raises(CustomUploadValidationError, match="empty"):
        validate_upload_metadata("empty.edf", 0)

    with pytest.raises(CustomUploadValidationError, match="50 MB"):
        validate_upload_metadata("huge.edf", MAX_EDF_UPLOAD_BYTES + 1)


def test_invalid_file_upload_endpoints_reject_bad_files() -> None:
    res_txt = client.post(
        "/api/custom-eeg/validate",
        files={"file": ("notes.txt", b"not an edf", "text/plain")},
    )
    assert res_txt.status_code == 422
    assert "Unsupported file type" in res_txt.json()["detail"]

    res_empty = client.post(
        "/api/custom-eeg/validate",
        files={"file": ("empty.edf", b"", "application/octet-stream")},
    )
    assert res_empty.status_code == 422
    assert "empty" in res_empty.json()["detail"].lower()

    res_corrupt = client.post(
        "/api/custom-eeg/validate",
        files={"file": ("corrupt.edf", b"corrupted bytes not EDF", "application/octet-stream")},
    )
    assert res_corrupt.status_code == 422
    assert "Unable to parse" in res_corrupt.json()["detail"]
    # Never expose private temp file path
    assert "AppData" not in res_corrupt.json()["detail"]
    assert "Temp" not in res_corrupt.json()["detail"]


def test_incompatible_edf_recordings_report_clear_reasons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Load expected 64 channel names from real cached EDF
    local_files = find_local_eegbci_files(1, DEFAULT_MOTOR_IMAGERY_RUNS, get_eegbci_data_dir())
    assert 4 in local_files
    ref_raw = mne.io.read_raw_edf(str(local_files[4]), preload=False, verbose=False)
    mne.datasets.eegbci.standardize(ref_raw)
    ref_channels = list(ref_raw.ch_names)

    # 1. Wrong sampling rate + missing channels + missing annotations
    def _fake_bad_edf(*args, **kwargs):
        return _make_raw_array(ch_names=["C3", "Cz", "C4"], sfreq=256.0, annotations=None)

    monkeypatch.setattr(mne.io, "read_raw_edf", _fake_bad_edf)
    res_bad = client.post(
        "/api/custom-eeg/validate",
        files={"file": ("wrong_setup.edf", b"EDF_BYTES", "application/octet-stream")},
    )
    assert res_bad.status_code == 200
    val = res_bad.json()["validation"]
    assert val["compatible_for_prediction"] is False
    assert val["sfreq_matches"] is False
    assert val["channels_present"] is False
    assert val["annotations_status"] == "missing"
    assert len(val["compatibility_issues"]) >= 3

    # Predicting on incompatible file must be rejected cleanly
    res_bad_pred = client.post(
        "/api/custom-eeg/predict",
        files={"file": ("wrong_setup.edf", b"EDF_BYTES", "application/octet-stream")},
        data={"model": "both"},
    )
    assert res_bad_pred.status_code == 422
    assert "not compatible" in res_bad_pred.json()["detail"]

    # 2. Correct channels/sfreq, unsupported annotations (never guess labels)
    def _fake_unknown_ann(*args, **kwargs):
        return _make_raw_array(
            ch_names=ref_channels,
            sfreq=160.0,
            annotations=[(1.0, 4.0, "CustomStimA"), (5.5, 4.0, "CustomStimB")],
        )

    monkeypatch.setattr(mne.io, "read_raw_edf", _fake_unknown_ann)
    res_unk = client.post(
        "/api/custom-eeg/validate",
        files={"file": ("unknown_markers.edf", b"EDF_BYTES", "application/octet-stream")},
    )
    assert res_unk.status_code == 200
    assert res_unk.json()["validation"]["compatible_for_prediction"] is False
    assert res_unk.json()["validation"]["annotations_status"] == "unsupported"
    assert "Labels will not be guessed" in res_unk.json()["validation"]["annotation_message"]

    # 3. Reordered channels + explicit class annotations work cleanly
    def _fake_reordered(*args, **kwargs):
        return _make_raw_array(
            ch_names=list(reversed(ref_channels)),
            sfreq=160.0,
            duration_s=12.0,
            annotations=[(1.0, 4.0, "Left fist"), (6.0, 4.0, "Right fist")],
        )

    monkeypatch.setattr(mne.io, "read_raw_edf", _fake_reordered)
    res_reord = client.post(
        "/api/custom-eeg/validate",
        files={"file": ("reordered.edf", b"EDF_BYTES", "application/octet-stream")},
    )
    assert res_reord.status_code == 200
    reord_val = res_reord.json()["validation"]
    assert reord_val["compatible_for_prediction"] is True
    assert reord_val["channels_reordered"] is True
    assert reord_val["ground_truth_available"] is True
    assert reord_val["epochs_extracted"] == 2


def test_real_edf_upload_validate_and_predict_preserves_saved_models() -> None:
    local_files = find_local_eegbci_files(1, DEFAULT_MOTOR_IMAGERY_RUNS, get_eegbci_data_dir())
    edf_path = local_files[4]
    edf_bytes = edf_path.read_bytes()

    # Record hashes of saved Model A and Model B artifacts before upload
    protected_files = [
        settings.saved_models_dir / "model_a" / "ridge_classifier.joblib",
        settings.saved_models_dir / "model_a" / "preprocessing_scaler.joblib",
        settings.saved_models_dir / "model_a" / "metadata.json",
        settings.saved_models_dir / "model_b" / "cnn_lstm_weights.pt",
        settings.saved_models_dir / "model_b" / "preprocessing_scaler.joblib",
        settings.saved_models_dir / "model_b" / "metadata.json",
    ]
    before_hashes = {p: _file_sha256(p) for p in protected_files}

    # 1. Validate real EDF file
    val_res = client.post(
        "/api/custom-eeg/validate",
        files={"file": ("S001R04.edf", edf_bytes, "application/octet-stream")},
    )
    assert val_res.status_code == 200
    val_data = val_res.json()
    assert val_data["file_info"]["filename"] == "S001R04.edf"
    assert val_data["validation"]["compatible_for_prediction"] is True
    assert val_data["validation"]["sampling_frequency_hz"] == 160.0
    assert val_data["validation"]["num_channels_found"] == 64
    assert val_data["validation"]["annotations_status"] == "valid_cue_markers"
    assert val_data["validation"]["ground_truth_available"] is False
    assert val_data["validation"]["epochs_extracted"] == 15
    assert val_data["validation"]["extracted_epoch_shape"] == [15, 64, 641]
    assert val_data["preprocessing"]["status"] == "ready"
    assert "unverified model outputs" in val_data["research_notice"]

    # 2. Predict using Both Models
    pred_res = client.post(
        "/api/custom-eeg/predict",
        files={"file": ("S001R04.edf", edf_bytes, "application/octet-stream")},
        data={"model": "both"},
    )
    assert pred_res.status_code == 200
    pred_data = pred_res.json()
    res_a = pred_data["model_results"]["model_a"]
    res_b = pred_data["model_results"]["model_b"]
    assert res_a is not None and res_a["num_samples"] == 15
    assert res_b is not None and res_b["num_samples"] == 15
    assert sum(res_a["class_summary"].values()) == 15
    assert sum(res_b["class_summary"].values()) == 15

    # Verify saved weights, scalers, and evaluation metadata were NOT overwritten
    for p, prev_hash in before_hashes.items():
        assert _file_sha256(p) == prev_hash, f"Protected artifact changed: {p}"


def test_upload_returns_404_when_no_models_trained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "saved_models_dir", tmp_path)
    res = client.post(
        "/api/custom-eeg/validate",
        files={"file": ("test.edf", b"dummy", "application/octet-stream")},
    )
    assert res.status_code == 404
    assert "No trained models found" in res.json()["detail"]
