"""Leakage-free train, validation, and test splitting for Motor Imagery EEG data.

Supports both:
- Subject-wise (group-aware) splitting when multiple subjects are provided.
- Stratified epoch-level splitting when working with a single subject (e.g., Subject 1).

Single-subject limitation:
    When only one subject is present in the dataset, all epochs originate from the
    same individual and recording session. Stratified epoch splitting prevents
    direct train/val/test epoch overlap and preserves class balance, but evaluation
    metrics measure within-subject performance only and do not reflect cross-subject
    generalization.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from app.ml.dataset_loader import CLASS_ID_TO_NAME


SINGLE_SUBJECT_LIMITATION_NOTE = (
    "Single-subject dataset (Subject 1 only): train, validation, and test epochs "
    "come from the same participant and recording session. Stratified epoch-level "
    "splitting prevents sample leakage across splits, but results reflect within-subject "
    "generalization only and cannot estimate cross-subject performance."
)


class SplittingError(Exception):
    """Raised when dataset splitting configuration or inputs are invalid."""


@dataclass(frozen=True)
class SplitConfig:
    """Configuration for reproducible train / validation / test dataset splits."""

    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42
    stratify: bool = True

    def validate(self) -> None:
        """Ensure split ratios are strictly positive and sum to 1.0."""
        ratios = (self.train_ratio, self.val_ratio, self.test_ratio)
        if any(r <= 0.0 or r >= 1.0 for r in ratios):
            raise SplittingError(
                f"All split ratios must be strictly between 0 and 1; got {ratios}."
            )
        total = sum(ratios)
        if abs(total - 1.0) > 1e-6:
            raise SplittingError(
                f"train_ratio + val_ratio + test_ratio must equal 1.0; got {total:.6f}."
            )


@dataclass
class DatasetSplits:
    """Container holding leakage-free train, validation, and test arrays."""

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray
    split_strategy: str
    random_seed: int
    single_subject_limitation: str | None
    class_names: dict[int, str]

    @staticmethod
    def _count_classes(y: np.ndarray, class_names: dict[int, str]) -> dict[str, int]:
        unique_ids, counts = np.unique(y, return_counts=True)
        count_map = {int(cid): int(cnt) for cid, cnt in zip(unique_ids, counts)}
        return {
            class_names[cid]: count_map.get(cid, 0)
            for cid in sorted(class_names)
        }

    def get_summary(self) -> dict:
        """Return exact sample counts, dimensions, and class distributions per split."""
        return {
            "split_strategy": self.split_strategy,
            "random_seed": self.random_seed,
            "single_subject_limitation": self.single_subject_limitation,
            "train": {
                "num_samples": int(len(self.y_train)),
                "dimensions": list(self.X_train.shape),
                "class_counts": self._count_classes(self.y_train, self.class_names),
            },
            "validation": {
                "num_samples": int(len(self.y_val)),
                "dimensions": list(self.X_val.shape),
                "class_counts": self._count_classes(self.y_val, self.class_names),
            },
            "test": {
                "num_samples": int(len(self.y_test)),
                "dimensions": list(self.X_test.shape),
                "class_counts": self._count_classes(self.y_test, self.class_names),
            },
        }


def _can_stratify(y: np.ndarray, test_size: float | int) -> bool:
    """Check whether every class has enough samples for stratified splitting."""
    _, counts = np.unique(y, return_counts=True)
    if len(counts) < 2 or np.any(counts < 2):
        return False
    n_test = int(np.ceil(len(y) * test_size)) if isinstance(test_size, float) else int(test_size)
    return n_test >= len(counts)


def split_eeg_dataset(
    X: np.ndarray,
    y: np.ndarray,
    config: SplitConfig | None = None,
    subject_ids: np.ndarray | None = None,
    class_names: dict[int, str] | None = None,
) -> DatasetSplits:
    """Split EEG epochs into reproducible train, validation, and test sets.

    Parameters
    ----------
    X:
        EEG epochs array of shape ``(n_samples, n_channels, n_timepoints)``.
    y:
        Integer class labels of shape ``(n_samples,)``.
    config:
        Optional :class:`SplitConfig` (defaults to 70% train / 15% val / 15% test, seed 42).
    subject_ids:
        Optional 1D array of subject IDs of shape ``(n_samples,)``. When 3 or more
        unique subjects are present, splitting is performed strictly by subject group
        to prevent cross-subject leakage.
    class_names:
        Optional mapping from class ID to human-readable class name.
    """
    cfg = config or SplitConfig()
    cfg.validate()
    labels_map = dict(class_names or CLASS_ID_TO_NAME)

    if X.ndim != 3:
        raise SplittingError(f"Expected 3D EEG tensor (samples, channels, timepoints), got {X.shape}.")
    if y.ndim != 1 or len(y) != X.shape[0]:
        raise SplittingError(
            f"Label array shape {y.shape} does not match sample count {X.shape[0]}."
        )
    if len(y) < 6:
        raise SplittingError(f"Need at least 6 samples to create train/val/test splits; got {len(y)}.")

    indices = np.arange(len(y), dtype=np.int64)

    unique_subjects = np.unique(subject_ids) if subject_ids is not None else np.array([1])
    if subject_ids is not None:
        if subject_ids.ndim != 1 or len(subject_ids) != len(y):
            raise SplittingError(
                f"subject_ids shape {subject_ids.shape} must match sample count {len(y)}."
            )

    if len(unique_subjects) >= 3 and subject_ids is not None:
        # Group-wise splitting ensures no subject appears in more than one split.
        gss_test = GroupShuffleSplit(
            n_splits=1,
            test_size=cfg.test_ratio,
            random_state=cfg.random_seed,
        )
        train_val_pos, test_idx = next(gss_test.split(indices, y, groups=subject_ids))
        train_val_indices = indices[train_val_pos]

        val_rel_ratio = cfg.val_ratio / (cfg.train_ratio + cfg.val_ratio)
        gss_val = GroupShuffleSplit(
            n_splits=1,
            test_size=val_rel_ratio,
            random_state=cfg.random_seed,
        )
        train_rel_pos, val_rel_pos = next(
            gss_val.split(
                train_val_indices,
                y[train_val_indices],
                groups=subject_ids[train_val_indices],
            )
        )
        train_idx = train_val_indices[train_rel_pos]
        val_idx = train_val_indices[val_rel_pos]
        split_strategy = "subject_group_split"
        limitation_note = None
    else:
        stratify_outer = y if (cfg.stratify and _can_stratify(y, cfg.test_ratio)) else None
        train_val_idx, test_idx = train_test_split(
            indices,
            test_size=cfg.test_ratio,
            random_state=cfg.random_seed,
            stratify=stratify_outer,
        )

        val_rel_ratio = cfg.val_ratio / (cfg.train_ratio + cfg.val_ratio)
        y_train_val = y[train_val_idx]
        stratify_inner = (
            y_train_val
            if (cfg.stratify and _can_stratify(y_train_val, val_rel_ratio))
            else None
        )
        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=val_rel_ratio,
            random_state=cfg.random_seed,
            stratify=stratify_inner,
        )
        split_strategy = (
            "stratified_epoch_split"
            if stratify_outer is not None and stratify_inner is not None
            else "random_epoch_split"
        )
        limitation_note = SINGLE_SUBJECT_LIMITATION_NOTE

    return DatasetSplits(
        X_train=X[train_idx],
        X_val=X[val_idx],
        X_test=X[test_idx],
        y_train=y[train_idx],
        y_val=y[val_idx],
        y_test=y[test_idx],
        train_indices=np.sort(train_idx),
        val_indices=np.sort(val_idx),
        test_indices=np.sort(test_idx),
        split_strategy=split_strategy,
        random_seed=cfg.random_seed,
        single_subject_limitation=limitation_note,
        class_names=labels_map,
    )
