"""Secure custom EDF upload validation, epoch extraction, and model inference.

Reuses the existing MNE channel standardization, preprocessing config, saved
model scalers, and Model A / Model B prediction pipelines without retraining or
modifying any saved model artifacts.
"""

from __future__ import annotations

import os
import tempfile
from collections import Counter
from pathlib import Path

import joblib
import mne
import numpy as np

from app.core.config import settings
from app.ml.dataset_loader import CLASS_ID_TO_NAME, CLASS_NAME_TO_ID
from app.ml.model_a_minirocket import (
    ModelAError,
    is_model_a_trained,
    predict_with_model_a,
)
from app.ml.model_b_cnn_lstm import (
    ModelBError,
    is_model_b_trained,
    predict_with_model_b,
)
from app.ml.preprocessing import (
    PreprocessingConfig,
    PreprocessingError,
    apply_bandpass_filter,
    sanitize_nonfinite_values,
)

MAX_EDF_UPLOAD_BYTES: int = 50 * 1024 * 1024  # 50 MB limit
ALLOWED_EXTENSIONS: tuple[str, ...] = (".edf",)
DEFAULT_EPOCH_TMIN: float = 0.0
DEFAULT_EPOCH_TMAX: float = 4.0

GENERIC_MOTOR_IMAGERY_MARKERS: tuple[str, ...] = ("T1", "T2")

RESEARCH_RELIABILITY_NOTICE = (
    "Predictions on an uploaded EEG recording are unverified model outputs, not "
    "verified ground-truth accuracy. Reliability depends on matching the training "
    "acquisition setup (64-channel 10-10 EEG montage, 160 Hz sampling rate, "
    "4.0 s motor-imagery cue windows, and 8-30 Hz bandpass characteristics)."
)


class CustomUploadError(Exception):
    """Base error for custom EDF upload handling."""


class CustomUploadValidationError(CustomUploadError):
    """Raised when an uploaded file fails security, format, or size checks."""


class CustomUploadNoTrainedModelsError(CustomUploadError):
    """Raised when no trained models are available for compatibility or inference."""


def sanitize_filename(filename: str | None) -> str:
    """Return a safe basename without directory traversal components."""
    raw_name = Path(filename or "recording.edf").name.strip()
    return raw_name or "recording.edf"


def validate_upload_metadata(filename: str | None, file_size_bytes: int) -> str:
    """Validate upload filename extension and byte size constraints."""
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise CustomUploadValidationError(
            f"Unsupported file type '{ext or 'none'}'. Only EDF (.edf) EEG files are supported."
        )
    if file_size_bytes <= 0:
        raise CustomUploadValidationError("Uploaded EDF file is empty (0 bytes).")
    if file_size_bytes > MAX_EDF_UPLOAD_BYTES:
        max_mb = MAX_EDF_UPLOAD_BYTES // (1024 * 1024)
        raise CustomUploadValidationError(
            f"Uploaded file exceeds the {max_mb} MB size limit."
        )
    return safe_name


def _load_reference_bundle(save_dir: Path | None = None) -> tuple[dict, list[str]]:
    """Load expected EEG shape/channels/sfreq from saved model scaler artifacts."""
    root = save_dir if save_dir is not None else settings.saved_models_dir
    available_models: list[str] = []
    ref_bundle: dict | None = None

    if is_model_a_trained(root):
        available_models.append("model_a")
        ref_bundle = joblib.load(root / "model_a" / "preprocessing_scaler.joblib")
    if is_model_b_trained(root):
        available_models.append("model_b")
        if ref_bundle is None:
            ref_bundle = joblib.load(root / "model_b" / "preprocessing_scaler.joblib")

    if ref_bundle is None:
        raise CustomUploadNoTrainedModelsError(
            "No trained models found. Train Model A and/or Model B before uploading EEG files."
        )

    return ref_bundle, available_models


def _inspect_annotations(raw: mne.io.BaseRaw) -> dict:
    """Inspect EDF annotations without inventing or assuming class mappings."""
    events, event_id = mne.events_from_annotations(raw, verbose=False)
    labels_present = sorted(event_id.keys())

    if len(events) == 0 or not labels_present:
        return {
            "status": "missing",
            "labels_detected": [],
            "mapping_mode": "none",
            "usable_event_id": {},
            "ground_truth_available": False,
            "message": (
                "No event annotations found in this EDF recording. Motor-imagery cue "
                "annotations (such as 'Left fist', 'Right fist', 'Both fists', "
                "'Both feet', or PhysioNet 'T1'/'T2' markers) are required to extract "
                "motor-imagery epochs without inventing labels."
            ),
        }

    # Check for explicit semantic 4-class labels first
    explicit_id_map: dict[str, int] = {}
    for label in labels_present:
        if label in CLASS_NAME_TO_ID:
            explicit_id_map[label] = event_id[label]

    if explicit_id_map:
        return {
            "status": "valid_explicit",
            "labels_detected": labels_present,
            "mapping_mode": "explicit_class_annotations",
            "usable_event_id": explicit_id_map,
            "ground_truth_available": True,
            "message": (
                f"Detected explicit motor-imagery annotations: {sorted(explicit_id_map.keys())}."
            ),
        }

    # Check for PhysioNet EEGBCI cue markers T1 / T2 (without assuming Left/Right vs Fists/Feet)
    generic_id_map: dict[str, int] = {
        marker: event_id[marker]
        for marker in GENERIC_MOTOR_IMAGERY_MARKERS
        if marker in event_id
    }
    if generic_id_map:
        return {
            "status": "valid_cue_markers",
            "labels_detected": labels_present,
            "mapping_mode": "physionet_cue_markers_unlabeled",
            "usable_event_id": generic_id_map,
            "ground_truth_available": False,
            "message": (
                "Detected PhysioNet cue markers (T1/T2). Epochs can be extracted for "
                "model inference, but ground-truth class names are not assumed because "
                "T1/T2 represent different tasks across PhysioNet run types."
            ),
        }

    return {
        "status": "unsupported",
        "labels_detected": labels_present,
        "mapping_mode": "unsupported",
        "usable_event_id": {},
        "ground_truth_available": False,
        "message": (
            f"Found annotations {labels_present}, but none match recognized motor-imagery "
            "markers ('Left fist', 'Right fist', 'Both fists', 'Both feet', or 'T1'/'T2'). "
            "Labels will not be guessed."
        ),
    }


def _process_edf_path(
    edf_path: Path,
    filename: str,
    file_size_bytes: int,
    save_dir: Path | None = None,
) -> tuple[dict, np.ndarray | None]:
    """Validate an EDF recording and extract compatible raw EEG epochs."""
    ref_bundle, available_models = _load_reference_bundle(save_dir)
    expected_sfreq = float(ref_bundle["sfreq"])
    expected_channels: list[str] = list(ref_bundle["channel_names"])
    expected_n_channels = int(ref_bundle["num_channels"])
    expected_n_times = int(ref_bundle["num_timepoints"])
    p_cfg = PreprocessingConfig(**ref_bundle["preproc_config"])

    try:
        raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose=False)
    except Exception as exc:
        raise CustomUploadValidationError(
            f"Unable to parse '{filename}' as a valid EDF EEG recording: {type(exc).__name__}."
        ) from exc

    mne.datasets.eegbci.standardize(raw)
    try:
        raw.pick(picks="eeg")
    except ValueError as exc:
        raise CustomUploadValidationError(
            f"No EEG channels were found in '{filename}'."
        ) from exc

    actual_sfreq = float(raw.info["sfreq"])
    actual_channels = list(raw.ch_names)
    duration_seconds = float(raw.n_times / actual_sfreq) if actual_sfreq > 0 else 0.0

    missing_channels = [ch for ch in expected_channels if ch not in actual_channels]
    sfreq_matches = abs(actual_sfreq - expected_sfreq) <= 1e-3
    channels_present = len(missing_channels) == 0
    channels_reordered = False

    compatibility_issues: list[str] = []
    if not sfreq_matches:
        compatibility_issues.append(
            f"Sampling rate mismatch: file is {actual_sfreq} Hz, trained models require {expected_sfreq} Hz."
        )
    if not channels_present:
        preview = ", ".join(missing_channels[:8])
        suffix = f" (+{len(missing_channels) - 8} more)" if len(missing_channels) > 8 else ""
        compatibility_issues.append(
            f"Missing {len(missing_channels)} of {expected_n_channels} expected 10-10 EEG channels: "
            f"{preview}{suffix}."
        )
    elif actual_channels[:expected_n_channels] != expected_channels or len(actual_channels) != expected_n_channels:
        raw.reorder_channels(expected_channels)
        channels_reordered = True

    ann_info = _inspect_annotations(raw)
    if not ann_info["usable_event_id"]:
        compatibility_issues.append(ann_info["message"])

    X_epochs: np.ndarray | None = None
    epochs_extracted = 0
    extracted_shape: list[int] | None = None
    preprocessing_status = "not_run"
    nonfinite_replaced = 0

    if sfreq_matches and channels_present and ann_info["usable_event_id"]:
        events, _ = mne.events_from_annotations(raw, verbose=False)
        epochs = mne.Epochs(
            raw,
            events=events,
            event_id=ann_info["usable_event_id"],
            tmin=DEFAULT_EPOCH_TMIN,
            tmax=DEFAULT_EPOCH_TMAX,
            proj=False,
            baseline=None,
            preload=True,
            verbose=False,
        )

        if len(epochs) == 0:
            compatibility_issues.append(
                f"Zero complete {DEFAULT_EPOCH_TMAX - DEFAULT_EPOCH_TMIN:.1f}s epochs could be "
                "extracted from the annotated events (recording may end too soon after cue onset)."
            )
        else:
            X_raw = epochs.get_data(copy=True).astype(np.float32)
            if X_raw.shape[1] != expected_n_channels or X_raw.shape[2] != expected_n_times:
                compatibility_issues.append(
                    f"Extracted epoch shape {list(X_raw.shape)} does not match expected "
                    f"[*, {expected_n_channels}, {expected_n_times}]."
                )
            else:
                try:
                    X_clean, nonfinite_replaced = sanitize_nonfinite_values(X_raw)
                    _ = apply_bandpass_filter(
                        X_clean,
                        sfreq=actual_sfreq,
                        low_freq_hz=p_cfg.low_freq_hz,
                        high_freq_hz=p_cfg.high_freq_hz,
                        filter_order=p_cfg.filter_order,
                    )
                    X_epochs = X_raw
                    epochs_extracted = int(X_raw.shape[0])
                    extracted_shape = [int(v) for v in X_raw.shape]
                    preprocessing_status = "ready"
                except PreprocessingError as exc:
                    compatibility_issues.append(f"Preprocessing compatibility check failed: {exc}")
                    preprocessing_status = "failed"

    compatible = (
        sfreq_matches
        and channels_present
        and bool(ann_info["usable_event_id"])
        and X_epochs is not None
        and len(compatibility_issues) == 0
    )

    validation_report = {
        "file_info": {
            "filename": filename,
            "file_size_bytes": int(file_size_bytes),
            "duration_seconds": round(duration_seconds, 3),
        },
        "validation": {
            "is_valid_edf": True,
            "compatible_for_prediction": compatible,
            "sampling_frequency_hz": actual_sfreq,
            "expected_sampling_frequency_hz": expected_sfreq,
            "sfreq_matches": sfreq_matches,
            "num_channels_found": len(actual_channels),
            "expected_num_channels": expected_n_channels,
            "channels_present": channels_present,
            "channels_reordered": channels_reordered,
            "missing_channels": missing_channels,
            "annotations_status": ann_info["status"],
            "annotations_detected": ann_info["labels_detected"],
            "event_mapping_mode": ann_info["mapping_mode"],
            "ground_truth_available": ann_info["ground_truth_available"],
            "annotation_message": ann_info["message"],
            "epochs_extracted": epochs_extracted,
            "extracted_epoch_shape": extracted_shape,
            "compatibility_issues": compatibility_issues,
        },
        "preprocessing": {
            "status": preprocessing_status,
            "bandpass_hz": [p_cfg.low_freq_hz, p_cfg.high_freq_hz],
            "filter_order": p_cfg.filter_order,
            "normalization": "saved_training_channel_scaler",
            "nonfinite_values_replaced": nonfinite_replaced,
        },
        "available_models": available_models,
        "research_notice": RESEARCH_RELIABILITY_NOTICE,
    }

    return validation_report, X_epochs


def _summarize_predictions(predictions: list[dict]) -> dict[str, int]:
    counts = Counter(item["predicted_label"] for item in predictions)
    return {
        CLASS_ID_TO_NAME[cid]: int(counts.get(CLASS_ID_TO_NAME[cid], 0))
        for cid in sorted(CLASS_ID_TO_NAME)
    }


def validate_uploaded_edf_bytes(
    content: bytes,
    filename: str | None,
    save_dir: Path | None = None,
) -> dict:
    """Securely write EDF bytes to a temp file, validate compatibility, and clean up."""
    safe_name = validate_upload_metadata(filename=filename, file_size_bytes=len(content))

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".edf", delete=False) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)

        report, _ = _process_edf_path(
            edf_path=tmp_path,
            filename=safe_name,
            file_size_bytes=len(content),
            save_dir=save_dir,
        )
        return report
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def predict_uploaded_edf_bytes(
    content: bytes,
    filename: str | None,
    target_model: str = "both",
    save_dir: Path | None = None,
) -> dict:
    """Validate uploaded EDF bytes and run saved Model A / Model B inference."""
    if target_model not in {"model_a", "model_b", "both"}:
        raise CustomUploadValidationError(
            f"Unsupported model selection '{target_model}'. Choose 'model_a', 'model_b', or 'both'."
        )

    safe_name = validate_upload_metadata(filename=filename, file_size_bytes=len(content))

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".edf", delete=False) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)

        report, X_epochs = _process_edf_path(
            edf_path=tmp_path,
            filename=safe_name,
            file_size_bytes=len(content),
            save_dir=save_dir,
        )
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    if not report["validation"]["compatible_for_prediction"] or X_epochs is None:
        issues = "; ".join(report["validation"]["compatibility_issues"])
        raise CustomUploadValidationError(
            f"Uploaded EDF file is not compatible for prediction: {issues}"
        )

    results: dict[str, dict | None] = {"model_a": None, "model_b": None}

    if target_model in {"model_a", "both"}:
        if not is_model_a_trained(save_dir):
            if target_model == "model_a":
                raise CustomUploadNoTrainedModelsError("Model A has not been trained yet.")
        else:
            try:
                res_a = predict_with_model_a(
                    epochs=X_epochs,
                    already_preprocessed=False,
                    save_dir=save_dir,
                )
                res_a["class_summary"] = _summarize_predictions(res_a["predictions"])
                results["model_a"] = res_a
            except ModelAError as exc:
                raise CustomUploadValidationError(str(exc)) from exc

    if target_model in {"model_b", "both"}:
        if not is_model_b_trained(save_dir):
            if target_model == "model_b":
                raise CustomUploadNoTrainedModelsError("Model B has not been trained yet.")
        else:
            try:
                res_b = predict_with_model_b(
                    epochs=X_epochs,
                    already_preprocessed=False,
                    save_dir=save_dir,
                )
                res_b["class_summary"] = _summarize_predictions(res_b["predictions"])
                results["model_b"] = res_b
            except ModelBError as exc:
                raise CustomUploadValidationError(str(exc)) from exc

    if results["model_a"] is None and results["model_b"] is None:
        raise CustomUploadNoTrainedModelsError(
            "Requested model(s) are not trained yet."
        )

    return {
        **report,
        "target_model": target_model,
        "model_results": results,
    }
