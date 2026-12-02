"""Tests for Model A vs Model B comparison logic and GET /api/models/compare."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.ml.model_a_minirocket import load_model_a_evaluation
from app.ml.model_b_cnn_lstm import load_model_b_evaluation
from app.ml.model_comparison import ComparisonNotReadyError, compare_saved_models

client = TestClient(app)


def _write_fake_metadata(
    base_dir: Path,
    subdir: str,
    model_name: str,
    acc: float,
    prec: float,
    rec: float,
    f1: float,
    f1_w: float,
    train_time: float,
    inf_time: float,
    cm: list[list[int]],
) -> None:
    model_dir = base_dir / subdir
    model_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_name": model_name,
        "subject": 1,
        "runs": [4, 8, 12, 6, 10, 14],
        "dataset_splits": {
            "train_samples": 62,
            "validation_samples": 14,
            "test_samples": 14,
            "input_shape_per_sample": [64, 641],
        },
        "training_time_seconds": train_time,
        "validation_metrics": {
            "accuracy": acc,
            "f1_score": f1,
        },
        "test_metrics": {
            "num_samples": 14,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "precision_weighted": prec,
            "recall_weighted": acc,
            "f1_score_weighted": f1_w,
            "confusion_matrix": cm,
            "class_names": ["Left fist", "Right fist", "Both fists", "Both feet"],
            "inference_time_seconds": inf_time,
        },
        "limitations": "Test fixture metadata.",
    }
    (model_dir / "metadata.json").write_text(json.dumps(payload), encoding="utf-8")


def test_compare_returns_404_when_models_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.core import config

    monkeypatch.setattr(config.settings, "saved_models_dir", tmp_path)

    with pytest.raises(ComparisonNotReadyError, match="Model A"):
        compare_saved_models(save_dir=tmp_path)

    res_empty = client.get("/api/models/compare")
    assert res_empty.status_code == 404
    assert "Model A" in res_empty.json()["detail"]
    assert "Model B" in res_empty.json()["detail"]

    # Only Model A present -> Model B still missing
    _write_fake_metadata(
        tmp_path,
        "model_a",
        "Model A: MiniRocket + Ridge Classifier",
        0.7,
        0.7,
        0.7,
        0.7,
        0.7,
        2.0,
        0.2,
        [[3, 1, 0, 0], [0, 2, 1, 0], [0, 0, 2, 1], [0, 0, 1, 3]],
    )
    res_partial = client.get("/api/models/compare")
    assert res_partial.status_code == 404
    assert "Model B" in res_partial.json()["detail"]
    assert "Model A" not in res_partial.json()["detail"]


def test_compare_identifies_winner_and_tie_correctly(tmp_path: Path) -> None:
    cm_high = [[4, 0, 0, 0], [0, 3, 0, 0], [0, 0, 3, 0], [0, 0, 0, 4]]
    cm_low = [[1, 1, 1, 1], [0, 1, 1, 1], [0, 1, 1, 1], [0, 1, 1, 2]]

    # Scenario 1: Model B wins on classification metrics
    b_wins_dir = tmp_path / "b_wins"
    _write_fake_metadata(
        b_wins_dir, "model_a", "Model A: MiniRocket + Ridge Classifier",
        0.40, 0.35, 0.38, 0.36, 0.37, 2.0, 0.3, cm_low,
    )
    _write_fake_metadata(
        b_wins_dir, "model_b", "Model B: CNN-LSTM",
        0.90, 0.91, 0.89, 0.90, 0.90, 10.0, 0.02, cm_high,
    )
    comp_b = compare_saved_models(save_dir=b_wins_dir)
    assert comp_b["overall_winner"]["winner_key"] == "model_b"
    assert comp_b["best_model_by_metric"]["test_accuracy"] == "Model B: CNN-LSTM"
    assert comp_b["best_model_by_metric"]["training_speed"] == "Model A: MiniRocket + Ridge Classifier"
    assert comp_b["best_model_by_metric"]["inference_speed"] == "Model B: CNN-LSTM"

    # Scenario 2: Exact tie
    tie_dir = tmp_path / "tie"
    _write_fake_metadata(
        tie_dir, "model_a", "Model A: MiniRocket + Ridge Classifier",
        0.50, 0.50, 0.50, 0.50, 0.50, 2.0, 0.05, cm_low,
    )
    _write_fake_metadata(
        tie_dir, "model_b", "Model B: CNN-LSTM",
        0.50, 0.50, 0.50, 0.50, 0.50, 2.0, 0.05, cm_low,
    )
    comp_tie = compare_saved_models(save_dir=tie_dir)
    assert comp_tie["overall_winner"]["winner_key"] == "tie"
    assert comp_tie["best_model_by_metric"]["test_accuracy"] == "Tie"


def test_compare_endpoint_matches_actual_saved_metadata() -> None:
    meta_a = load_model_a_evaluation()
    meta_b = load_model_b_evaluation()

    response = client.get("/api/models/compare")
    assert response.status_code == 200
    data = response.json()

    assert data["dataset_context"]["splits_match"] is True
    assert data["dataset_context"]["train_samples"] == 62
    assert data["dataset_context"]["validation_samples"] == 14
    assert data["dataset_context"]["test_samples"] == 14

    ma = data["models"]["model_a"]
    mb = data["models"]["model_b"]

    assert ma["test_accuracy"] == pytest.approx(meta_a["test_metrics"]["accuracy"])
    assert ma["macro_precision"] == pytest.approx(meta_a["test_metrics"]["precision"])
    assert ma["macro_recall"] == pytest.approx(meta_a["test_metrics"]["recall"])
    assert ma["macro_f1_score"] == pytest.approx(meta_a["test_metrics"]["f1_score"])
    assert ma["weighted_f1_score"] == pytest.approx(meta_a["test_metrics"]["f1_score_weighted"])
    assert ma["confusion_matrix"] == meta_a["test_metrics"]["confusion_matrix"]
    assert ma["training_time_seconds"] == pytest.approx(meta_a["training_time_seconds"])
    assert ma["inference_time_seconds"] == pytest.approx(
        meta_a["test_metrics"]["inference_time_seconds"]
    )

    assert mb["test_accuracy"] == pytest.approx(meta_b["test_metrics"]["accuracy"])
    assert mb["macro_precision"] == pytest.approx(meta_b["test_metrics"]["precision"])
    assert mb["macro_recall"] == pytest.approx(meta_b["test_metrics"]["recall"])
    assert mb["macro_f1_score"] == pytest.approx(meta_b["test_metrics"]["f1_score"])
    assert mb["weighted_f1_score"] == pytest.approx(meta_b["test_metrics"]["f1_score_weighted"])
    assert mb["confusion_matrix"] == meta_b["test_metrics"]["confusion_matrix"]
    assert mb["training_time_seconds"] == pytest.approx(meta_b["training_time_seconds"])
    assert mb["inference_time_seconds"] == pytest.approx(
        meta_b["test_metrics"]["inference_time_seconds"]
    )

    assert "# NeuroMind AI — Model Comparison Report" in data["report_markdown"]
    assert data["overall_winner"]["winner_key"] in {"model_a", "model_b", "tie"}
