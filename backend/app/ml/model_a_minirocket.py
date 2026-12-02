"""Model A: MiniRocket + Ridge Classifier for Motor Imagery EEG classification.

Uses sktime's MiniRocketMultivariate for time-series feature extraction and
scikit-learn's RidgeClassifier for linear classification with L2 regularization.

Leakage prevention guarantees:
- MiniRocketMultivariate and feature StandardScaler are fitted ONLY on X_train.
- Regularization strength (alpha) is selected strictly on validation data (X_val, y_val).
- Test data (X_test, y_test) is held out and evaluated only after model selection.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler

# Prevent numba.core.errors.termcolor circular import under pytest/colorama on Windows
os.environ.setdefault("NUMBA_DISABLE_ERROR_MESSAGE_HIGHLIGHTING", "1")
import numba  # noqa: E402, F401
from sktime.transformations.panel.rocket import MiniRocketMultivariate  # noqa: E402

from app.core.config import settings
from app.ml.dataset_loader import CLASS_ID_TO_NAME
from app.ml.preprocessing import (
    ChannelStandardScaler,
    PreparedEEGData,
    PreprocessingConfig,
    PreprocessingError,
    apply_bandpass_filter,
    sanitize_nonfinite_values,
)


SMALL_DATASET_LIMITATION_NOTE = (
    "Single-subject small dataset (Subject 1: 62 train, 14 validation, 14 test epochs). "
    "High feature-to-sample ratio (MiniRocket produces thousands of features from 62 epochs) "
    "and small validation/test splits (3-4 epochs per class) can cause metric variance; "
    "results reflect within-subject performance only."
)

CLASS_IDS: list[int] = sorted(CLASS_ID_TO_NAME.keys())
CLASS_NAMES: list[str] = [CLASS_ID_TO_NAME[cid] for cid in CLASS_IDS]


class ModelAError(Exception):
    """Base exception for Model A training, evaluation, or inference errors."""


class ModelANotTrainedError(ModelAError):
    """Raised when Model A artifacts are requested before training."""


@dataclass(frozen=True)
class ModelAConfig:
    """Hyperparameters and selection grid for MiniRocket + Ridge."""

    num_kernels: int = 10000
    max_dilations_per_kernel: int = 32
    alpha_candidates: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
    random_seed: int = 42

    def validate(self) -> None:
        if self.num_kernels < 84:
            raise ModelAError(f"num_kernels must be >= 84; got {self.num_kernels}.")
        if self.max_dilations_per_kernel < 1:
            raise ModelAError(
                f"max_dilations_per_kernel must be >= 1; got {self.max_dilations_per_kernel}."
            )
        if not self.alpha_candidates or any(a <= 0.0 for a in self.alpha_candidates):
            raise ModelAError("alpha_candidates must be a non-empty sequence of positive floats.")


def get_model_a_dir(saved_models_dir: Path | None = None) -> Path:
    """Return directory where Model A artifacts are persisted."""
    root = saved_models_dir if saved_models_dir is not None else settings.saved_models_dir
    model_dir = root / "model_a"
    model_dir.mkdir(parents=True, exist_ok=True)
    return model_dir


def _to_feature_array(transformed: object) -> np.ndarray:
    """Convert MiniRocket output (DataFrame or ndarray) to float32 2D NumPy array."""
    arr = np.asarray(transformed, dtype=np.float32)
    if arr.ndim != 2:
        raise ModelAError(f"Expected 2D MiniRocket features, got shape {arr.shape}.")
    return arr


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax for decision margin scores."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    inference_time_seconds: float,
) -> dict:
    """Compute genuine multi-class classification metrics and 4x4 confusion matrix."""
    acc = float(accuracy_score(y_true, y_pred))
    precision_macro = float(
        precision_score(y_true, y_pred, labels=CLASS_IDS, average="macro", zero_division=0)
    )
    recall_macro = float(
        recall_score(y_true, y_pred, labels=CLASS_IDS, average="macro", zero_division=0)
    )
    f1_macro = float(
        f1_score(y_true, y_pred, labels=CLASS_IDS, average="macro", zero_division=0)
    )
    precision_weighted = float(
        precision_score(y_true, y_pred, labels=CLASS_IDS, average="weighted", zero_division=0)
    )
    recall_weighted = float(
        recall_score(y_true, y_pred, labels=CLASS_IDS, average="weighted", zero_division=0)
    )
    f1_weighted = float(
        f1_score(y_true, y_pred, labels=CLASS_IDS, average="weighted", zero_division=0)
    )
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_IDS).astype(int).tolist()

    return {
        "num_samples": int(len(y_true)),
        "accuracy": acc,
        "precision": precision_macro,
        "recall": recall_macro,
        "f1_score": f1_macro,
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_score_weighted": f1_weighted,
        "confusion_matrix": cm,
        "class_names": CLASS_NAMES,
        "inference_time_seconds": float(inference_time_seconds),
    }


def train_and_evaluate_model_a(
    prepared: PreparedEEGData,
    config: ModelAConfig | None = None,
    save_dir: Path | None = None,
) -> dict:
    """Train MiniRocket + Ridge exclusively on X_train, tune on X_val, evaluate on X_test.

    Saves fitted MiniRocket transformer, feature StandardScaler, RidgeClassifier,
    EEG channel scaler, and full metadata under ``backend/saved_models/model_a/``.
    """
    cfg = config or ModelAConfig()
    cfg.validate()

    model_dir = get_model_a_dir(save_dir)

    t_train_start = time.perf_counter()

    # 1. Fit MiniRocket strictly on training data (X_train)
    minirocket = MiniRocketMultivariate(
        num_kernels=cfg.num_kernels,
        max_dilations_per_kernel=cfg.max_dilations_per_kernel,
        random_state=cfg.random_seed,
    )
    Z_train_raw = _to_feature_array(minirocket.fit_transform(prepared.X_train))

    # 2. Fit feature StandardScaler strictly on training MiniRocket features
    feature_scaler = StandardScaler()
    Z_train = feature_scaler.fit_transform(Z_train_raw)

    # Transform validation data using fitted MiniRocket and feature scaler
    Z_val = feature_scaler.transform(_to_feature_array(minirocket.transform(prepared.X_val)))

    # 3. Select Ridge alpha strictly using validation performance
    best_alpha: float | None = None
    best_model: RidgeClassifier | None = None
    best_val_score: tuple[float, float] = (-1.0, -1.0)
    validation_search: list[dict] = []

    for alpha in cfg.alpha_candidates:
        candidate = RidgeClassifier(alpha=float(alpha), random_state=cfg.random_seed)
        candidate.fit(Z_train, prepared.y_train)

        t_val_start = time.perf_counter()
        val_pred = candidate.predict(Z_val)
        val_inf_time = time.perf_counter() - t_val_start

        val_metrics = compute_classification_metrics(
            prepared.y_val,
            val_pred,
            inference_time_seconds=val_inf_time,
        )
        validation_search.append(
            {
                "alpha": float(alpha),
                "accuracy": val_metrics["accuracy"],
                "f1_score": val_metrics["f1_score"],
            }
        )

        score_key = (val_metrics["f1_score"], val_metrics["accuracy"])
        if score_key > best_val_score:
            best_val_score = score_key
            best_alpha = float(alpha)
            best_model = candidate

    assert best_model is not None and best_alpha is not None
    training_time_seconds = time.perf_counter() - t_train_start

    # Final validation metrics for the selected model
    t_val_eval_start = time.perf_counter()
    Z_val_final = feature_scaler.transform(
        _to_feature_array(minirocket.transform(prepared.X_val))
    )
    y_val_pred = best_model.predict(Z_val_final)
    val_eval_time = time.perf_counter() - t_val_eval_start
    validation_metrics = compute_classification_metrics(
        prepared.y_val,
        y_val_pred,
        inference_time_seconds=val_eval_time,
    )

    # 4. Evaluate ONCE on held-out test set (transform + predict timed together)
    t_test_start = time.perf_counter()
    Z_test = feature_scaler.transform(_to_feature_array(minirocket.transform(prepared.X_test)))
    y_test_pred = best_model.predict(Z_test)
    test_inference_time = time.perf_counter() - t_test_start

    test_metrics = compute_classification_metrics(
        prepared.y_test,
        y_test_pred,
        inference_time_seconds=test_inference_time,
    )

    # 5. Persist fitted artifacts and metadata
    minirocket_path = model_dir / "minirocket_transformer.joblib"
    feature_scaler_path = model_dir / "feature_scaler.joblib"
    classifier_path = model_dir / "ridge_classifier.joblib"
    eeg_scaler_path = model_dir / "preprocessing_scaler.joblib"
    metadata_path = model_dir / "metadata.json"

    joblib.dump(minirocket, minirocket_path)
    joblib.dump(feature_scaler, feature_scaler_path)
    joblib.dump(best_model, classifier_path)
    joblib.dump(
        {
            "scaler": prepared.scaler,
            "preproc_config": asdict(prepared.preproc_config),
            "sfreq": float(prepared.sfreq),
            "num_channels": int(prepared.X_train.shape[1]),
            "num_timepoints": int(prepared.X_train.shape[2]),
            "channel_names": list(prepared.channel_names),
        },
        eeg_scaler_path,
    )

    result = {
        "model_name": "Model A: MiniRocket + Ridge Classifier",
        "subject": prepared.subject,
        "runs": prepared.runs,
        "config": {
            "num_kernels": cfg.num_kernels,
            "max_dilations_per_kernel": cfg.max_dilations_per_kernel,
            "num_extracted_features": int(Z_train.shape[1]),
            "alpha_candidates": [float(a) for a in cfg.alpha_candidates],
            "selected_alpha": best_alpha,
            "random_seed": cfg.random_seed,
        },
        "dataset_splits": {
            "train_samples": int(len(prepared.y_train)),
            "validation_samples": int(len(prepared.y_val)),
            "test_samples": int(len(prepared.y_test)),
            "input_shape_per_sample": [
                int(prepared.X_train.shape[1]),
                int(prepared.X_train.shape[2]),
            ],
        },
        "training_time_seconds": float(training_time_seconds),
        "validation_search": validation_search,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "saved_artifacts": {
            "model_dir": str(model_dir),
            "minirocket_transformer": str(minirocket_path),
            "feature_scaler": str(feature_scaler_path),
            "ridge_classifier": str(classifier_path),
            "preprocessing_scaler": str(eeg_scaler_path),
            "metadata": str(metadata_path),
        },
        "limitations": SMALL_DATASET_LIMITATION_NOTE,
    }

    metadata_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def is_model_a_trained(save_dir: Path | None = None) -> bool:
    """Return True when all required Model A saved artifacts exist on disk."""
    root = save_dir if save_dir is not None else settings.saved_models_dir
    model_dir = root / "model_a"
    required = (
        model_dir / "minirocket_transformer.joblib",
        model_dir / "feature_scaler.joblib",
        model_dir / "ridge_classifier.joblib",
        model_dir / "preprocessing_scaler.joblib",
        model_dir / "metadata.json",
    )
    return all(path.is_file() for path in required)


def load_model_a_evaluation(save_dir: Path | None = None) -> dict:
    """Load persisted Model A evaluation metrics and metadata."""
    root = save_dir if save_dir is not None else settings.saved_models_dir
    metadata_path = root / "model_a" / "metadata.json"
    if not metadata_path.is_file():
        raise ModelANotTrainedError(
            "Model A has not been trained yet. Call POST /api/models/model-a/train first."
        )
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def predict_with_model_a(
    epochs: np.ndarray,
    already_preprocessed: bool = False,
    save_dir: Path | None = None,
) -> dict:
    """Run inference on EEG epochs using saved Model A artifacts."""
    root = save_dir if save_dir is not None else settings.saved_models_dir
    model_dir = root / "model_a"

    if not is_model_a_trained(save_dir):
        raise ModelANotTrainedError(
            "Model A has not been trained yet. Call POST /api/models/model-a/train first."
        )

    X_arr = np.asarray(epochs, dtype=np.float32)
    if X_arr.ndim == 2:
        X_arr = X_arr[None, :, :]
    if X_arr.ndim != 3 or X_arr.shape[0] == 0:
        raise ModelAError(
            f"Expected EEG input of shape (n_epochs, n_channels, n_timepoints) or "
            f"(n_channels, n_timepoints); got {X_arr.shape}."
        )

    preproc_bundle = joblib.load(model_dir / "preprocessing_scaler.joblib")
    expected_channels = int(preproc_bundle["num_channels"])
    expected_timepoints = int(preproc_bundle["num_timepoints"])

    if X_arr.shape[1] != expected_channels or X_arr.shape[2] != expected_timepoints:
        raise ModelAError(
            f"Input epoch shape mismatch: expected (*, {expected_channels}, {expected_timepoints}), "
            f"got {tuple(X_arr.shape)}."
        )

    t_start = time.perf_counter()

    if not already_preprocessed:
        try:
            X_clean, _ = sanitize_nonfinite_values(X_arr)
            p_cfg = PreprocessingConfig(**preproc_bundle["preproc_config"])
            X_filt = apply_bandpass_filter(
                X_clean,
                sfreq=float(preproc_bundle["sfreq"]),
                low_freq_hz=p_cfg.low_freq_hz,
                high_freq_hz=p_cfg.high_freq_hz,
                filter_order=p_cfg.filter_order,
            )
            scaler: ChannelStandardScaler | None = preproc_bundle["scaler"]
            X_ready = scaler.transform(X_filt) if scaler is not None else X_filt
        except PreprocessingError as exc:
            raise ModelAError(f"Preprocessing failed during inference: {exc}") from exc
    else:
        if not np.all(np.isfinite(X_arr)):
            raise ModelAError("Preprocessed inference input contains NaN or Inf values.")
        X_ready = X_arr

    minirocket: MiniRocketMultivariate = joblib.load(model_dir / "minirocket_transformer.joblib")
    feature_scaler: StandardScaler = joblib.load(model_dir / "feature_scaler.joblib")
    classifier: RidgeClassifier = joblib.load(model_dir / "ridge_classifier.joblib")

    Z = feature_scaler.transform(_to_feature_array(minirocket.transform(X_ready)))
    preds = classifier.predict(Z).astype(int)
    decision_scores = np.asarray(classifier.decision_function(Z), dtype=np.float64)
    if decision_scores.ndim == 1:
        decision_scores = np.column_stack([-decision_scores, decision_scores])
    probabilities = _softmax(decision_scores)

    inference_time_seconds = time.perf_counter() - t_start

    predictions = []
    model_classes = [int(c) for c in classifier.classes_]
    for idx, pred_id in enumerate(preds):
        class_probs = {
            CLASS_ID_TO_NAME[cid]: float(probabilities[idx, col_idx])
            for col_idx, cid in enumerate(model_classes)
        }
        predictions.append(
            {
                "sample_index": idx,
                "predicted_class_id": int(pred_id),
                "predicted_label": CLASS_ID_TO_NAME[int(pred_id)],
                "confidence_scores": class_probs,
            }
        )

    return {
        "model_name": "Model A: MiniRocket + Ridge Classifier",
        "num_samples": int(X_ready.shape[0]),
        "inference_time_seconds": float(inference_time_seconds),
        "predictions": predictions,
    }
