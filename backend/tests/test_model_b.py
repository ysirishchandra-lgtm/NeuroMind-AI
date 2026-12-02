"""Tests for Model B (PyTorch CNN-LSTM) and its FastAPI endpoints."""

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.ml.data_splitting import SplitConfig
from app.ml.dataset_loader import (
    CLASS_ID_TO_NAME,
    DEFAULT_MOTOR_IMAGERY_RUNS,
    LoadedEEGDataset,
    load_physionet_motor_imagery,
)
from app.ml.model_b_cnn_lstm import (
    ModelBConfig,
    ModelBError,
    ModelBNotTrainedError,
    load_model_b_evaluation,
    predict_with_model_b,
    train_and_evaluate_model_b,
)
from app.ml.preprocessing import prepare_eeg_splits

client = TestClient(app)


def _make_synthetic_dataset(
    n_samples: int = 32,
    n_channels: int = 8,
    n_timepoints: int = 160,
    sfreq: float = 160.0,
) -> LoadedEEGDataset:
    rng = np.random.default_rng(11)
    t = np.arange(n_timepoints, dtype=np.float32) / sfreq
    X = rng.normal(0.0, 0.2, size=(n_samples, n_channels, n_timepoints)).astype(np.float32)
    y = np.array([i % 4 for i in range(n_samples)], dtype=np.int64)

    for idx, label in enumerate(y):
        freq = 10.0 + 4.0 * label
        X[idx] += np.sin(2 * np.pi * freq * t)[None, :]

    return LoadedEEGDataset(
        X=X,
        y=y,
        class_names=dict(CLASS_ID_TO_NAME),
        channel_names=[f"Ch{i}" for i in range(n_channels)],
        sfreq=sfreq,
        tmin=0.0,
        tmax=n_timepoints / sfreq,
        subject=1,
        runs=list(DEFAULT_MOTOR_IMAGERY_RUNS),
        file_paths=[],
    )


def test_model_b_evaluate_and_predict_return_404_before_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.core import config

    monkeypatch.setattr(config.settings, "saved_models_dir", tmp_path)

    with pytest.raises(ModelBNotTrainedError):
        load_model_b_evaluation(save_dir=tmp_path)

    eval_res = client.get("/api/models/model-b/evaluate")
    assert eval_res.status_code == 404

    pred_res = client.post("/api/models/model-b/predict", json={"use_test_sample_index": 0})
    assert pred_res.status_code == 404


def test_model_b_never_leaks_test_data_during_training_tuning_or_early_stopping(
    tmp_path: Path,
) -> None:
    ds_a = _make_synthetic_dataset()
    ds_b = _make_synthetic_dataset()

    prep_a = prepare_eeg_splits(ds_a, split_config=SplitConfig(random_seed=42))
    test_indices = prep_a.splits_meta.test_indices
    ds_b.X[test_indices] += 500.0
    prep_b = prepare_eeg_splits(ds_b, split_config=SplitConfig(random_seed=42))

    cfg = ModelBConfig(
        conv1_channels=16,
        conv2_channels=24,
        lstm_hidden_size=16,
        batch_size=8,
        max_epochs=6,
        patience=3,
        learning_rate_candidates=(1e-3, 5e-4),
        dropout_candidates=(0.3,),
        random_seed=42,
    )
    res_a = train_and_evaluate_model_b(prep_a, config=cfg, save_dir=tmp_path / "run_a")
    res_b = train_and_evaluate_model_b(prep_b, config=cfg, save_dir=tmp_path / "run_b")

    assert res_a["config"]["selected_learning_rate"] == res_b["config"]["selected_learning_rate"]
    assert res_a["config"]["best_epoch"] == res_b["config"]["best_epoch"]
    assert res_a["validation_search"] == res_b["validation_search"]
    assert res_a["best_epoch_history"] == res_b["best_epoch_history"]
    assert res_a["validation_metrics"]["accuracy"] == res_b["validation_metrics"]["accuracy"]
    assert (
        res_a["validation_metrics"]["confusion_matrix"]
        == res_b["validation_metrics"]["confusion_matrix"]
    )

    for path_str in res_a["saved_artifacts"].values():
        assert Path(path_str).exists()

    with pytest.raises(ModelBError, match="shape mismatch"):
        predict_with_model_b(
            epochs=np.zeros((1, 2, 160), dtype=np.float32),
            save_dir=tmp_path / "run_a",
        )

    pred = predict_with_model_b(
        epochs=prep_a.X_test[:2],
        already_preprocessed=True,
        save_dir=tmp_path / "run_a",
    )
    assert pred["num_samples"] == 2
    for item in pred["predictions"]:
        assert item["predicted_class_id"] in {0, 1, 2, 3}
        assert pytest.approx(sum(item["confidence_scores"].values()), abs=1e-5) == 1.0


def test_real_subject_1_model_b_train_evaluate_predict_and_pipeline_status() -> None:
    train_res = client.post(
        "/api/models/model-b/train",
        json={
            "subject": 1,
            "download": False,
            "conv1_channels": 32,
            "conv2_channels": 48,
            "lstm_hidden_size": 32,
            "lstm_num_layers": 1,
            "batch_size": 8,
            "max_epochs": 35,
            "patience": 7,
            "learning_rate_candidates": [0.001, 0.0005],
            "dropout_candidates": [0.3, 0.5],
            "random_seed": 42,
        },
    )
    assert train_res.status_code == 200
    train_data = train_res.json()

    assert train_data["runtime"]["device"] == "cpu"
    assert train_data["dataset_splits"]["train_samples"] == 62
    assert train_data["dataset_splits"]["validation_samples"] == 14
    assert train_data["dataset_splits"]["test_samples"] == 14
    assert train_data["dataset_splits"]["input_shape_per_sample"] == [64, 641]
    assert train_data["training_time_seconds"] > 0.0
    assert train_data["config"]["best_epoch"] >= 1

    tm = train_data["test_metrics"]
    assert tm["num_samples"] == 14
    assert 0.0 <= tm["accuracy"] <= 1.0
    assert 0.0 <= tm["precision"] <= 1.0
    assert 0.0 <= tm["recall"] <= 1.0
    assert 0.0 <= tm["f1_score"] <= 1.0
    assert tm["inference_time_seconds"] >= 0.0
    cm = np.array(tm["confusion_matrix"])
    assert cm.shape == (4, 4)
    assert int(cm.sum()) == 14

    for key, artifact_path in train_data["saved_artifacts"].items():
        assert Path(artifact_path).exists(), f"Missing artifact {key}: {artifact_path}"

    eval_res = client.get("/api/models/model-b/evaluate")
    assert eval_res.status_code == 200
    assert eval_res.json()["test_metrics"] == tm

    pred_res = client.post(
        "/api/models/model-b/predict",
        json={"use_test_sample_index": 0, "subject": 1},
    )
    assert pred_res.status_code == 200
    pred_data = pred_res.json()
    assert pred_data["num_samples"] == 1
    assert pred_data["predictions"][0]["predicted_class_id"] in {0, 1, 2, 3}
    assert pred_data["predictions"][0]["true_class_id"] in {0, 1, 2, 3}

    raw_ds = load_physionet_motor_imagery(subject=1, download=False)
    raw_pred_res = client.post(
        "/api/models/model-b/predict",
        json={"epochs": raw_ds.X[0].tolist(), "already_preprocessed": False},
    )
    assert raw_pred_res.status_code == 200
    assert raw_pred_res.json()["predictions"][0]["predicted_class_id"] in {0, 1, 2, 3}

    pipe_res = client.get("/api/pipeline/status")
    assert pipe_res.status_code == 200
    pipe_data = pipe_res.json()
    assert "model_b" in pipe_data["models_available"]
    cnn_stage = next(s for s in pipe_data["stages"] if s["id"] == "cnn_lstm")
    assert cnn_stage["status"] == "ready"
