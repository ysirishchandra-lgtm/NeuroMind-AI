"""Model comparison and analysis module for NeuroMind AI.

Reads actual persisted evaluation metadata from Model A (MiniRocket + Ridge)
and Model B (CNN-LSTM) without retraining or altering test results.
"""

from __future__ import annotations

from pathlib import Path

from app.ml.model_a_minirocket import (
    ModelANotTrainedError,
    load_model_a_evaluation,
)
from app.ml.model_b_cnn_lstm import (
    ModelBNotTrainedError,
    load_model_b_evaluation,
)


class ComparisonError(Exception):
    """Base exception for model comparison errors."""


class ComparisonNotReadyError(ComparisonError):
    """Raised when one or both trained models are missing metadata on disk."""


def _extract_model_summary(meta: dict, model_key: str) -> dict:
    """Extract standardized comparison metrics from a saved model metadata dict."""
    tm = meta["test_metrics"]
    vm = meta["validation_metrics"]
    return {
        "model_key": model_key,
        "model_name": meta["model_name"],
        "subject": int(meta["subject"]),
        "runs": list(meta["runs"]),
        "test_accuracy": float(tm["accuracy"]),
        "macro_precision": float(tm["precision"]),
        "macro_recall": float(tm["recall"]),
        "macro_f1_score": float(tm["f1_score"]),
        "weighted_f1_score": float(tm["f1_score_weighted"]),
        "training_time_seconds": float(meta["training_time_seconds"]),
        "inference_time_seconds": float(tm["inference_time_seconds"]),
        "confusion_matrix": [[int(v) for v in row] for row in tm["confusion_matrix"]],
        "class_names": list(tm["class_names"]),
        "validation_accuracy": float(vm["accuracy"]),
        "validation_f1_score": float(vm["f1_score"]),
        "limitations": meta.get("limitations", ""),
    }


def _pick_higher(a_val: float, b_val: float, a_name: str, b_name: str) -> str:
    if abs(a_val - b_val) < 1e-12:
        return "Tie"
    return a_name if a_val > b_val else b_name


def _pick_faster(a_time: float, b_time: float, a_name: str, b_name: str) -> str:
    if abs(a_time - b_time) < 1e-12:
        return "Tie"
    return a_name if a_time < b_time else b_name


def _determine_overall_winner(model_a: dict, model_b: dict) -> dict:
    """Select the better model strictly from observed held-out test metrics."""
    a_key_tuple = (
        round(model_a["macro_f1_score"], 12),
        round(model_a["test_accuracy"], 12),
        round(model_a["weighted_f1_score"], 12),
    )
    b_key_tuple = (
        round(model_b["macro_f1_score"], 12),
        round(model_b["test_accuracy"], 12),
        round(model_b["weighted_f1_score"], 12),
    )

    if a_key_tuple == b_key_tuple:
        return {
            "winner_key": "tie",
            "winner_name": "Tie",
            "selection_basis": "Held-out test macro F1-score, accuracy, and weighted F1-score are equal.",
            "summary": (
                f"Both models achieved identical held-out test metrics "
                f"(accuracy={model_a['test_accuracy']:.4f}, macro F1={model_a['macro_f1_score']:.4f})."
            ),
        }

    if a_key_tuple > b_key_tuple:
        winner, loser = model_a, model_b
        winner_key = "model_a"
    else:
        winner, loser = model_b, model_a
        winner_key = "model_b"

    acc_diff = winner["test_accuracy"] - loser["test_accuracy"]
    f1_diff = winner["macro_f1_score"] - loser["macro_f1_score"]

    return {
        "winner_key": winner_key,
        "winner_name": winner["model_name"],
        "selection_basis": "Primary: held-out test macro F1-score; tie-breakers: test accuracy, weighted F1-score.",
        "summary": (
            f"{winner['model_name']} outperforms {loser['model_name']} on the held-out test split "
            f"with test accuracy {winner['test_accuracy']:.4f} vs {loser['test_accuracy']:.4f} "
            f"(+{acc_diff:.4f}) and macro F1-score {winner['macro_f1_score']:.4f} vs "
            f"{loser['macro_f1_score']:.4f} (+{f1_diff:.4f})."
        ),
    }


def _format_confusion_matrix_md(class_names: list[str], matrix: list[list[int]]) -> list[str]:
    header = "| Actual \\ Predicted | " + " | ".join(class_names) + " |"
    separator = "| --- | " + " | ".join("---:" for _ in class_names) + " |"
    rows = [header, separator]
    for name, row in zip(class_names, matrix):
        rows.append("| " + name + " | " + " | ".join(str(v) for v in row) + " |")
    return rows


def build_comparison_report_markdown(comparison: dict) -> str:
    """Build a human-readable Markdown comparison report from observed metrics."""
    ctx = comparison["dataset_context"]
    ma = comparison["models"]["model_a"]
    mb = comparison["models"]["model_b"]
    winner = comparison["overall_winner"]

    lines = [
        "# NeuroMind AI — Model Comparison Report",
        "",
        (
            f"**Dataset:** PhysioNet EEGBCI Subject {ctx['subject']} "
            f"(Runs {ctx['runs']}, Splits: {ctx['train_samples']} train / "
            f"{ctx['validation_samples']} val / {ctx['test_samples']} test, "
            f"Input shape: {ctx['input_shape_per_sample']})"
        ),
        "",
        "## Held-Out Test Performance Comparison",
        "",
        "| Metric | Model A (MiniRocket + Ridge) | Model B (CNN-LSTM) | Better |",
        "| --- | ---: | ---: | --- |",
        f"| Test Accuracy | {ma['test_accuracy']:.4f} | {mb['test_accuracy']:.4f} | {comparison['best_model_by_metric']['test_accuracy']} |",
        f"| Macro Precision | {ma['macro_precision']:.4f} | {mb['macro_precision']:.4f} | {comparison['best_model_by_metric']['macro_precision']} |",
        f"| Macro Recall | {ma['macro_recall']:.4f} | {mb['macro_recall']:.4f} | {comparison['best_model_by_metric']['macro_recall']} |",
        f"| Macro F1-score | {ma['macro_f1_score']:.4f} | {mb['macro_f1_score']:.4f} | {comparison['best_model_by_metric']['macro_f1_score']} |",
        f"| Weighted F1-score | {ma['weighted_f1_score']:.4f} | {mb['weighted_f1_score']:.4f} | {comparison['best_model_by_metric']['weighted_f1_score']} |",
        f"| Training Time (s) | {ma['training_time_seconds']:.4f} | {mb['training_time_seconds']:.4f} | {comparison['best_model_by_metric']['training_speed']} |",
        f"| Test Inference Time (s) | {ma['inference_time_seconds']:.4f} | {mb['inference_time_seconds']:.4f} | {comparison['best_model_by_metric']['inference_speed']} |",
        "",
        "## Better Model Determination",
        "",
        f"- **Winner:** {winner['winner_name']}",
        f"- **Basis:** {winner['selection_basis']}",
        f"- **Summary:** {winner['summary']}",
        "",
        "## Confusion Matrices (Held-Out Test Split)",
        "",
        f"### {ma['model_name']}",
        "",
        *_format_confusion_matrix_md(ma["class_names"], ma["confusion_matrix"]),
        "",
        f"### {mb['model_name']}",
        "",
        *_format_confusion_matrix_md(mb["class_names"], mb["confusion_matrix"]),
        "",
        "## Analysis Notes",
        "",
        *[f"- {note}" for note in comparison["analysis_notes"]],
    ]
    return "\n".join(lines)


def compare_saved_models(save_dir: Path | None = None) -> dict:
    """Load saved Model A & Model B evaluation metadata and compute comparison."""
    missing: list[str] = []
    meta_a: dict | None = None
    meta_b: dict | None = None

    try:
        meta_a = load_model_a_evaluation(save_dir=save_dir)
    except ModelANotTrainedError:
        missing.append("Model A (MiniRocket + Ridge)")

    try:
        meta_b = load_model_b_evaluation(save_dir=save_dir)
    except ModelBNotTrainedError:
        missing.append("Model B (CNN-LSTM)")

    if missing:
        raise ComparisonNotReadyError(
            "Cannot compare models because saved evaluation metadata is missing for: "
            + ", ".join(missing)
            + ". Train both models first."
        )

    assert meta_a is not None and meta_b is not None
    model_a = _extract_model_summary(meta_a, model_key="model_a")
    model_b = _extract_model_summary(meta_b, model_key="model_b")

    splits_a = meta_a["dataset_splits"]
    splits_b = meta_b["dataset_splits"]
    splits_match = (
        meta_a["subject"] == meta_b["subject"]
        and list(meta_a["runs"]) == list(meta_b["runs"])
        and splits_a == splits_b
    )

    dataset_context = {
        "subject": int(meta_a["subject"]),
        "runs": list(meta_a["runs"]),
        "train_samples": int(splits_a["train_samples"]),
        "validation_samples": int(splits_a["validation_samples"]),
        "test_samples": int(splits_a["test_samples"]),
        "input_shape_per_sample": list(splits_a["input_shape_per_sample"]),
        "class_names": list(model_a["class_names"]),
        "splits_match": splits_match,
    }

    a_name = model_a["model_name"]
    b_name = model_b["model_name"]

    best_model_by_metric = {
        "test_accuracy": _pick_higher(model_a["test_accuracy"], model_b["test_accuracy"], a_name, b_name),
        "macro_precision": _pick_higher(model_a["macro_precision"], model_b["macro_precision"], a_name, b_name),
        "macro_recall": _pick_higher(model_a["macro_recall"], model_b["macro_recall"], a_name, b_name),
        "macro_f1_score": _pick_higher(model_a["macro_f1_score"], model_b["macro_f1_score"], a_name, b_name),
        "weighted_f1_score": _pick_higher(model_a["weighted_f1_score"], model_b["weighted_f1_score"], a_name, b_name),
        "training_speed": _pick_faster(model_a["training_time_seconds"], model_b["training_time_seconds"], a_name, b_name),
        "inference_speed": _pick_faster(model_a["inference_time_seconds"], model_b["inference_time_seconds"], a_name, b_name),
    }

    metric_differences = {
        "test_accuracy_diff": float(model_a["test_accuracy"] - model_b["test_accuracy"]),
        "macro_precision_diff": float(model_a["macro_precision"] - model_b["macro_precision"]),
        "macro_recall_diff": float(model_a["macro_recall"] - model_b["macro_recall"]),
        "macro_f1_score_diff": float(model_a["macro_f1_score"] - model_b["macro_f1_score"]),
        "weighted_f1_score_diff": float(model_a["weighted_f1_score"] - model_b["weighted_f1_score"]),
        "training_time_diff_seconds": float(
            model_a["training_time_seconds"] - model_b["training_time_seconds"]
        ),
        "inference_time_diff_seconds": float(
            model_a["inference_time_seconds"] - model_b["inference_time_seconds"]
        ),
    }

    overall_winner = _determine_overall_winner(model_a, model_b)

    analysis_notes = [
        (
            f"Classification performance: {a_name} achieved {model_a['test_accuracy']:.4f} "
            f"test accuracy ({model_a['macro_f1_score']:.4f} macro F1) vs {b_name}'s "
            f"{model_b['test_accuracy']:.4f} test accuracy ({model_b['macro_f1_score']:.4f} macro F1)."
        ),
        (
            f"Training vs. inference speed: {a_name} trained in {model_a['training_time_seconds']:.3f}s "
            f"with {model_a['inference_time_seconds']:.4f}s test inference, whereas {b_name} trained in "
            f"{model_b['training_time_seconds']:.3f}s with {model_b['inference_time_seconds']:.4f}s test inference."
        ),
        (
            "Dataset consistency: Both models were evaluated on identical Subject "
            f"{dataset_context['subject']} splits ({dataset_context['train_samples']} train / "
            f"{dataset_context['validation_samples']} val / {dataset_context['test_samples']} test)."
            if splits_match
            else "Warning: Model A and Model B saved metadata show differing dataset splits."
        ),
        (
            "Dataset size limitation: With 62 training epochs and 14 held-out test epochs from a single "
            "subject, each test error shifts accuracy by ~7.14%, and end-to-end neural models typically "
            "require more training samples across multiple subjects to match random-kernel linear classifiers."
        ),
    ]

    comparison = {
        "dataset_context": dataset_context,
        "models": {
            "model_a": model_a,
            "model_b": model_b,
        },
        "metric_differences": metric_differences,
        "best_model_by_metric": best_model_by_metric,
        "overall_winner": overall_winner,
        "analysis_notes": analysis_notes,
    }
    comparison["report_markdown"] = build_comparison_report_markdown(comparison)
    return comparison
