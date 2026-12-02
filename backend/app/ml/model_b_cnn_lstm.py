"""Model B: PyTorch CNN-LSTM classifier for Motor Imagery EEG signals.

Designed for CPU-friendly execution on standard laptops with low memory usage:
- Small mini-batches (default batch_size=8)
- Compact 1D CNN spatial-temporal frontend + single-layer LSTM (hidden_size=32)
- Hyperparameter tuning and early stopping driven strictly by validation data
- Held-out test data (X_test, y_test) evaluated only once after model selection
"""

from __future__ import annotations

import copy
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np

# Ensure sklearn's bundled VC++ runtime DLLs are discoverable before importing torch on Windows.
import sklearn  # noqa: F401
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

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
    "Deep neural models (CNN-LSTM) are capacity-constrained here to reduce overfitting; "
    "small validation/test splits (3-4 epochs per class) cause discrete metric jumps and "
    "reflect within-subject generalization only."
)

CLASS_IDS: list[int] = sorted(CLASS_ID_TO_NAME.keys())
CLASS_NAMES: list[str] = [CLASS_ID_TO_NAME[cid] for cid in CLASS_IDS]


class ModelBError(Exception):
    """Base exception for Model B training, evaluation, or inference errors."""


class ModelBNotTrainedError(ModelBError):
    """Raised when Model B artifacts are requested before training."""


@dataclass(frozen=True)
class ModelBConfig:
    """CPU-friendly hyperparameters and validation tuning grid for CNN-LSTM."""

    conv1_channels: int = 32
    conv2_channels: int = 48
    lstm_hidden_size: int = 32
    lstm_num_layers: int = 1
    batch_size: int = 8
    max_epochs: int = 35
    patience: int = 7
    weight_decay: float = 1e-4
    learning_rate_candidates: tuple[float, ...] = (1e-3, 5e-4)
    dropout_candidates: tuple[float, ...] = (0.3, 0.5)
    random_seed: int = 42

    def validate(self) -> None:
        if self.conv1_channels < 4 or self.conv2_channels < 4:
            raise ModelBError("Convolutional channel counts must be >= 4.")
        if self.lstm_hidden_size < 4 or self.lstm_hidden_size > 256:
            raise ModelBError(
                f"lstm_hidden_size must be in [4, 256] for CPU efficiency; got {self.lstm_hidden_size}."
            )
        if self.lstm_num_layers < 1 or self.lstm_num_layers > 2:
            raise ModelBError(f"lstm_num_layers must be 1 or 2; got {self.lstm_num_layers}.")
        if self.batch_size < 1:
            raise ModelBError(f"batch_size must be >= 1; got {self.batch_size}.")
        if self.max_epochs < 1 or self.patience < 1:
            raise ModelBError("max_epochs and patience must be >= 1.")
        if not self.learning_rate_candidates or any(lr <= 0.0 for lr in self.learning_rate_candidates):
            raise ModelBError("learning_rate_candidates must contain positive floats.")
        if not self.dropout_candidates or any(d < 0.0 or d >= 1.0 for d in self.dropout_candidates):
            raise ModelBError("dropout_candidates must contain values in [0.0, 1.0).")


class EEGCnnLstmNet(nn.Module):
    """Compact 1D-CNN + LSTM network for 4-class Motor Imagery EEG classification."""

    def __init__(
        self,
        num_channels: int,
        num_classes: int = 4,
        conv1_channels: int = 32,
        conv2_channels: int = 48,
        lstm_hidden_size: int = 32,
        lstm_num_layers: int = 1,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(num_channels, conv1_channels, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(conv1_channels),
            nn.ELU(),
            nn.MaxPool1d(kernel_size=4, stride=4),
            nn.Dropout(p=dropout),
            nn.Conv1d(conv1_channels, conv2_channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(conv2_channels),
            nn.ELU(),
            nn.MaxPool1d(kernel_size=4, stride=4),
            nn.Dropout(p=dropout),
        )
        self.lstm = nn.LSTM(
            input_size=conv2_channels,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(lstm_hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, n_channels, n_timepoints)
        conv_out = self.features(x)
        # Convert to (batch, seq_len, features) for batch_first LSTM
        seq_in = conv_out.permute(0, 2, 1)
        lstm_out, _ = self.lstm(seq_in)
        pooled = lstm_out.mean(dim=1)
        return self.classifier(pooled)


def _set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _configure_cpu_threads() -> int:
    """Keep PyTorch CPU thread usage modest for responsive laptop execution."""
    cpu_count = os.cpu_count() or 2
    target_threads = max(1, min(4, cpu_count))
    torch.set_num_threads(target_threads)
    return target_threads


def get_model_b_dir(saved_models_dir: Path | None = None) -> Path:
    """Return directory where Model B artifacts are persisted."""
    root = saved_models_dir if saved_models_dir is not None else settings.saved_models_dir
    model_dir = root / "model_b"
    model_dir.mkdir(parents=True, exist_ok=True)
    return model_dir


def _compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    inference_time_seconds: float,
) -> dict:
    """Compute genuine multi-class evaluation metrics and 4x4 confusion matrix."""
    return {
        "num_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, labels=CLASS_IDS, average="macro", zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, labels=CLASS_IDS, average="macro", zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_true, y_pred, labels=CLASS_IDS, average="macro", zero_division=0)
        ),
        "precision_weighted": float(
            precision_score(y_true, y_pred, labels=CLASS_IDS, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_true, y_pred, labels=CLASS_IDS, average="weighted", zero_division=0)
        ),
        "f1_score_weighted": float(
            f1_score(y_true, y_pred, labels=CLASS_IDS, average="weighted", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=CLASS_IDS).astype(int).tolist(),
        "class_names": CLASS_NAMES,
        "inference_time_seconds": float(inference_time_seconds),
    }


@torch.no_grad()
def _evaluate_split(
    model: EEGCnnLstmNet,
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    criterion: nn.Module,
) -> tuple[float, np.ndarray, float]:
    """Run CPU inference on a split with low memory usage and return (loss, preds, elapsed_s)."""
    model.eval()
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X.astype(np.float32, copy=False)),
            torch.from_numpy(y.astype(np.int64, copy=False)),
        ),
        batch_size=batch_size,
        shuffle=False,
    )
    total_loss = 0.0
    total_items = 0
    preds_parts: list[np.ndarray] = []

    t_start = time.perf_counter()
    for batch_x, batch_y in loader:
        logits = model(batch_x)
        loss = criterion(logits, batch_y)
        batch_n = batch_y.size(0)
        total_loss += float(loss.item()) * batch_n
        total_items += batch_n
        preds_parts.append(torch.argmax(logits, dim=1).cpu().numpy())
    elapsed = time.perf_counter() - t_start

    y_pred = np.concatenate(preds_parts, axis=0) if preds_parts else np.empty((0,), dtype=np.int64)
    avg_loss = total_loss / max(1, total_items)
    return avg_loss, y_pred, elapsed


def _train_single_candidate(
    prepared: PreparedEEGData,
    cfg: ModelBConfig,
    learning_rate: float,
    dropout: float,
) -> dict:
    """Train one CNN-LSTM configuration on X_train with validation-only early stopping."""
    _set_deterministic_seed(cfg.random_seed)

    num_channels = int(prepared.X_train.shape[1])
    num_classes = len(prepared.class_names)
    model = EEGCnnLstmNet(
        num_channels=num_channels,
        num_classes=num_classes,
        conv1_channels=cfg.conv1_channels,
        conv2_channels=cfg.conv2_channels,
        lstm_hidden_size=cfg.lstm_hidden_size,
        lstm_num_layers=cfg.lstm_num_layers,
        dropout=dropout,
    )

    train_dataset = TensorDataset(
        torch.from_numpy(prepared.X_train.astype(np.float32, copy=False)),
        torch.from_numpy(prepared.y_train.astype(np.int64, copy=False)),
    )
    generator = torch.Generator().manual_seed(cfg.random_seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=generator,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=cfg.weight_decay,
    )

    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    history: list[dict] = []

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for batch_x, batch_y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            batch_n = batch_y.size(0)
            running_loss += float(loss.item()) * batch_n
            seen += batch_n

        train_loss = running_loss / max(1, seen)
        val_loss, val_pred, _ = _evaluate_split(
            model=model,
            X=prepared.X_val,
            y=prepared.y_val,
            batch_size=cfg.batch_size,
            criterion=criterion,
        )
        val_acc = float(accuracy_score(prepared.y_val, val_pred))
        val_f1 = float(
            f1_score(prepared.y_val, val_pred, labels=CLASS_IDS, average="macro", zero_division=0)
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "val_accuracy": val_acc,
                "val_f1_score": val_f1,
            }
        )

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = float(val_loss)
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.patience:
                break

    model.load_state_dict(best_state_dict)
    final_val_loss, final_val_pred, val_inf_time = _evaluate_split(
        model=model,
        X=prepared.X_val,
        y=prepared.y_val,
        batch_size=cfg.batch_size,
        criterion=criterion,
    )
    val_metrics = _compute_classification_metrics(
        prepared.y_val,
        final_val_pred,
        inference_time_seconds=val_inf_time,
    )

    return {
        "learning_rate": float(learning_rate),
        "dropout": float(dropout),
        "best_epoch": int(best_epoch),
        "epochs_trained": len(history),
        "best_val_loss": float(final_val_loss),
        "val_metrics": val_metrics,
        "history": history,
        "state_dict": best_state_dict,
        "model": model,
    }


def train_and_evaluate_model_b(
    prepared: PreparedEEGData,
    config: ModelBConfig | None = None,
    save_dir: Path | None = None,
) -> dict:
    """Train CNN-LSTM on X_train, tune & early-stop on X_val, evaluate once on X_test."""
    cfg = config or ModelBConfig()
    cfg.validate()
    cpu_threads = _configure_cpu_threads()
    model_dir = get_model_b_dir(save_dir)

    t_train_start = time.perf_counter()

    best_run: dict | None = None
    best_selection_key: tuple[float, float, float] = (-1.0, -1.0, float("-inf"))
    validation_search: list[dict] = []

    for lr in cfg.learning_rate_candidates:
        for dropout in cfg.dropout_candidates:
            candidate = _train_single_candidate(
                prepared=prepared,
                cfg=cfg,
                learning_rate=float(lr),
                dropout=float(dropout),
            )
            vm = candidate["val_metrics"]
            validation_search.append(
                {
                    "learning_rate": float(lr),
                    "dropout": float(dropout),
                    "best_epoch": candidate["best_epoch"],
                    "epochs_trained": candidate["epochs_trained"],
                    "best_val_loss": candidate["best_val_loss"],
                    "accuracy": vm["accuracy"],
                    "f1_score": vm["f1_score"],
                }
            )
            selection_key = (vm["f1_score"], vm["accuracy"], -candidate["best_val_loss"])
            if selection_key > best_selection_key:
                best_selection_key = selection_key
                best_run = candidate

    assert best_run is not None
    training_time_seconds = time.perf_counter() - t_train_start

    best_model: EEGCnnLstmNet = best_run["model"]
    best_model.load_state_dict(best_run["state_dict"])
    param_count = sum(p.numel() for p in best_model.parameters() if p.requires_grad)

    # Evaluate ONCE on held-out test split
    criterion = nn.CrossEntropyLoss()
    _, y_test_pred, test_inference_time = _evaluate_split(
        model=best_model,
        X=prepared.X_test,
        y=prepared.y_test,
        batch_size=cfg.batch_size,
        criterion=criterion,
    )
    test_metrics = _compute_classification_metrics(
        prepared.y_test,
        y_test_pred,
        inference_time_seconds=test_inference_time,
    )

    weights_path = model_dir / "cnn_lstm_weights.pt"
    eeg_scaler_path = model_dir / "preprocessing_scaler.joblib"
    metadata_path = model_dir / "metadata.json"

    torch.save(
        {
            "state_dict": best_run["state_dict"],
            "architecture": {
                "num_channels": int(prepared.X_train.shape[1]),
                "num_timepoints": int(prepared.X_train.shape[2]),
                "num_classes": len(prepared.class_names),
                "conv1_channels": cfg.conv1_channels,
                "conv2_channels": cfg.conv2_channels,
                "lstm_hidden_size": cfg.lstm_hidden_size,
                "lstm_num_layers": cfg.lstm_num_layers,
                "dropout": best_run["dropout"],
            },
        },
        weights_path,
    )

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
        "model_name": "Model B: CNN-LSTM",
        "subject": prepared.subject,
        "runs": prepared.runs,
        "runtime": {
            "device": "cpu",
            "torch_version": torch.__version__,
            "cpu_threads": cpu_threads,
            "trainable_parameters": int(param_count),
        },
        "config": {
            "conv1_channels": cfg.conv1_channels,
            "conv2_channels": cfg.conv2_channels,
            "lstm_hidden_size": cfg.lstm_hidden_size,
            "lstm_num_layers": cfg.lstm_num_layers,
            "batch_size": cfg.batch_size,
            "max_epochs": cfg.max_epochs,
            "patience": cfg.patience,
            "weight_decay": cfg.weight_decay,
            "learning_rate_candidates": [float(lr) for lr in cfg.learning_rate_candidates],
            "dropout_candidates": [float(d) for d in cfg.dropout_candidates],
            "selected_learning_rate": best_run["learning_rate"],
            "selected_dropout": best_run["dropout"],
            "best_epoch": best_run["best_epoch"],
            "epochs_trained": best_run["epochs_trained"],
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
        "best_epoch_history": best_run["history"],
        "validation_metrics": best_run["val_metrics"],
        "test_metrics": test_metrics,
        "saved_artifacts": {
            "model_dir": str(model_dir),
            "weights": str(weights_path),
            "preprocessing_scaler": str(eeg_scaler_path),
            "metadata": str(metadata_path),
        },
        "limitations": SMALL_DATASET_LIMITATION_NOTE,
    }

    metadata_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def is_model_b_trained(save_dir: Path | None = None) -> bool:
    """Return True when all required Model B artifacts exist on disk."""
    root = save_dir if save_dir is not None else settings.saved_models_dir
    model_dir = root / "model_b"
    required = (
        model_dir / "cnn_lstm_weights.pt",
        model_dir / "preprocessing_scaler.joblib",
        model_dir / "metadata.json",
    )
    return all(path.is_file() for path in required)


def load_model_b_evaluation(save_dir: Path | None = None) -> dict:
    """Load persisted Model B evaluation metrics and metadata."""
    root = save_dir if save_dir is not None else settings.saved_models_dir
    metadata_path = root / "model_b" / "metadata.json"
    if not metadata_path.is_file():
        raise ModelBNotTrainedError(
            "Model B has not been trained yet. Call POST /api/models/model-b/train first."
        )
    return json.loads(metadata_path.read_text(encoding="utf-8"))


@torch.no_grad()
def predict_with_model_b(
    epochs: np.ndarray,
    already_preprocessed: bool = False,
    save_dir: Path | None = None,
) -> dict:
    """Run CPU inference on EEG epochs using saved Model B weights and scaler."""
    root = save_dir if save_dir is not None else settings.saved_models_dir
    model_dir = root / "model_b"

    if not is_model_b_trained(save_dir):
        raise ModelBNotTrainedError(
            "Model B has not been trained yet. Call POST /api/models/model-b/train first."
        )

    X_arr = np.asarray(epochs, dtype=np.float32)
    if X_arr.ndim == 2:
        X_arr = X_arr[None, :, :]
    if X_arr.ndim != 3 or X_arr.shape[0] == 0:
        raise ModelBError(
            "Expected EEG input of shape (n_epochs, n_channels, n_timepoints) or "
            f"(n_channels, n_timepoints); got {X_arr.shape}."
        )

    preproc_bundle = joblib.load(model_dir / "preprocessing_scaler.joblib")
    expected_channels = int(preproc_bundle["num_channels"])
    expected_timepoints = int(preproc_bundle["num_timepoints"])

    if X_arr.shape[1] != expected_channels or X_arr.shape[2] != expected_timepoints:
        raise ModelBError(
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
            raise ModelBError(f"Preprocessing failed during inference: {exc}") from exc
    else:
        if not np.all(np.isfinite(X_arr)):
            raise ModelBError("Preprocessed inference input contains NaN or Inf values.")
        X_ready = X_arr

    checkpoint = torch.load(
        model_dir / "cnn_lstm_weights.pt",
        map_location="cpu",
        weights_only=True,
    )
    arch = checkpoint["architecture"]
    model = EEGCnnLstmNet(
        num_channels=int(arch["num_channels"]),
        num_classes=int(arch["num_classes"]),
        conv1_channels=int(arch["conv1_channels"]),
        conv2_channels=int(arch["conv2_channels"]),
        lstm_hidden_size=int(arch["lstm_hidden_size"]),
        lstm_num_layers=int(arch["lstm_num_layers"]),
        dropout=float(arch["dropout"]),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    logits = model(torch.from_numpy(X_ready.astype(np.float32, copy=False)))
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    preds = np.argmax(probs, axis=1).astype(int)

    inference_time_seconds = time.perf_counter() - t_start

    predictions = []
    for idx, pred_id in enumerate(preds):
        class_probs = {
            CLASS_ID_TO_NAME[cid]: float(probs[idx, cid])
            for cid in CLASS_IDS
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
        "model_name": "Model B: CNN-LSTM",
        "num_samples": int(X_ready.shape[0]),
        "inference_time_seconds": float(inference_time_seconds),
        "predictions": predictions,
    }
