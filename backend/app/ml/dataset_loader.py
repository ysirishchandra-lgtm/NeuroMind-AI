"""Real EEG dataset loader for PhysioNet EEG Motor Movement/Imagery (EEGBCI).

Loads Subject 1 motor imagery runs using MNE-Python and builds a consistent
four-class dataset suitable for both MiniRocket + Ridge and CNN-LSTM models.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import mne
import numpy as np

from app.core.config import settings

# Consistent 4-class label mapping shared by all downstream ML models.
CLASS_ID_TO_NAME: dict[int, str] = {
    0: "Left fist",
    1: "Right fist",
    2: "Both fists",
    3: "Both feet",
}

CLASS_NAME_TO_ID: dict[str, int] = {
    name: class_id for class_id, name in CLASS_ID_TO_NAME.items()
}

# PhysioNet EEGBCI motor imagery runs:
# - Runs 4, 8, 12: imagery of left fist (T1) vs right fist (T2)
# - Runs 6, 10, 14: imagery of both fists (T1) vs both feet (T2)
LEFT_RIGHT_RUNS: tuple[int, ...] = (4, 8, 12)
FISTS_FEET_RUNS: tuple[int, ...] = (6, 10, 14)
DEFAULT_MOTOR_IMAGERY_RUNS: tuple[int, ...] = LEFT_RIGHT_RUNS + FISTS_FEET_RUNS

RUN_EVENT_CLASS_MAP: dict[int, dict[str, int]] = {
    **{run: {"T1": 0, "T2": 1} for run in LEFT_RIGHT_RUNS},
    **{run: {"T1": 2, "T2": 3} for run in FISTS_FEET_RUNS},
}


class DatasetError(Exception):
    """Base exception for EEG dataset loading errors."""


class DatasetDownloadError(DatasetError):
    """Raised when downloading PhysioNet EEG files fails."""


class DatasetNotFoundError(DatasetError):
    """Raised when expected EEG recording files are missing."""


@dataclass
class LoadedEEGDataset:
    """Prepared motor imagery EEG epochs shared by MiniRocket and CNN-LSTM."""

    X: np.ndarray
    y: np.ndarray
    class_names: dict[int, str]
    channel_names: list[str]
    sfreq: float
    tmin: float
    tmax: float
    subject: int
    runs: list[int]
    file_paths: list[str]

    def get_info(self) -> dict:
        """Compute exact summary statistics from the loaded EEG epochs."""
        unique_ids, counts = np.unique(self.y, return_counts=True)
        count_by_id = {int(cid): int(cnt) for cid, cnt in zip(unique_ids, counts)}
        label_distribution = {
            self.class_names[cid]: count_by_id.get(cid, 0)
            for cid in sorted(self.class_names)
        }

        n_samples, n_channels, n_timepoints = self.X.shape
        return {
            "dataset_name": "PhysioNet EEG Motor Movement/Imagery (EEGBCI)",
            "subject": self.subject,
            "runs": self.runs,
            "num_samples": int(n_samples),
            "num_channels": int(n_channels),
            "num_timepoints": int(n_timepoints),
            "sampling_frequency_hz": float(self.sfreq),
            "num_classes": len(self.class_names),
            "class_mapping": {str(k): v for k, v in self.class_names.items()},
            "label_distribution": label_distribution,
            "signal_dimensions": [int(n_samples), int(n_channels), int(n_timepoints)],
            "channel_names": self.channel_names,
            "epoch_window_seconds": {"tmin": float(self.tmin), "tmax": float(self.tmax)},
            "files_loaded": len(self.file_paths),
        }


def get_eegbci_data_dir(base_data_dir: Path | None = None) -> Path:
    """Return the local directory used to store PhysioNet EEGBCI recordings."""
    root = base_data_dir if base_data_dir is not None else settings.data_dir
    eeg_dir = root / "physionet_eegbci"
    eeg_dir.mkdir(parents=True, exist_ok=True)
    return eeg_dir


def find_local_eegbci_files(
    subject: int,
    runs: Iterable[int],
    data_dir: Path,
) -> dict[int, Path]:
    """Locate already-downloaded EEGBCI EDF files for a subject and run list."""
    subject_folder = f"S{subject:03d}"
    found: dict[int, Path] = {}
    for run in runs:
        filename = f"{subject_folder}R{run:02d}.edf"
        matches = list(data_dir.rglob(filename))
        if matches:
            found[run] = matches[0]
    return found


def _download_or_locate_runs(
    subject: int,
    runs: list[int],
    data_dir: Path,
    download: bool,
) -> dict[int, Path]:
    """Resolve EDF paths for all requested runs, downloading if permitted."""
    if download:
        try:
            raw_paths = mne.datasets.eegbci.load_data(
                subject=subject,
                runs=runs,
                path=str(data_dir),
                update_path=False,
                verbose=False,
            )
        except Exception as exc:
            raise DatasetDownloadError(
                f"Failed to download PhysioNet EEGBCI data for subject {subject}, "
                f"runs {runs}: {exc}"
            ) from exc

        resolved: dict[int, Path] = {}
        for run, path_str in zip(runs, raw_paths):
            path = Path(path_str)
            if not path.is_file():
                raise DatasetNotFoundError(
                    f"Expected downloaded EDF file not found for run {run}: {path}"
                )
            resolved[run] = path
        return resolved

    local_files = find_local_eegbci_files(subject=subject, runs=runs, data_dir=data_dir)
    missing = [run for run in runs if run not in local_files]
    if missing:
        raise DatasetNotFoundError(
            f"Missing local EDF files for subject {subject}, runs {missing} in {data_dir}. "
            "Trigger a load with download=True to fetch them."
        )
    return local_files


def _extract_run_epochs(
    edf_path: Path,
    run: int,
    tmin: float,
    tmax: float,
) -> tuple[np.ndarray, np.ndarray, list[str], float]:
    """Read one EEGBCI EDF recording and return (X, y, channel_names, sfreq)."""
    if run not in RUN_EVENT_CLASS_MAP:
        raise DatasetError(
            f"Unsupported motor imagery run {run}. Supported runs: {sorted(RUN_EVENT_CLASS_MAP)}"
        )

    try:
        raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose=False)
    except Exception as exc:
        raise DatasetError(f"Failed to read EDF file {edf_path}: {exc}") from exc

    mne.datasets.eegbci.standardize(raw)
    raw.pick(picks="eeg")

    events, annotation_event_id = mne.events_from_annotations(raw, verbose=False)
    run_mapping = RUN_EVENT_CLASS_MAP[run]

    # Build an event_id dict using unified class names and remap MNE event codes
    # so Left/Right fist (runs 4,8,12) and Both fists/feet (runs 6,10,14) never collide.
    target_event_id: dict[str, int] = {}
    remapped_events = events.copy()
    keep_mask = np.zeros(len(events), dtype=bool)

    for annotation_label, unified_class_id in run_mapping.items():
        if annotation_label not in annotation_event_id:
            continue
        orig_code = annotation_event_id[annotation_label]
        matched = events[:, 2] == orig_code
        if not np.any(matched):
            continue
        remapped_events[matched, 2] = unified_class_id
        keep_mask |= matched
        target_event_id[CLASS_ID_TO_NAME[unified_class_id]] = unified_class_id

    if not target_event_id:
        raise DatasetError(
            f"No motor imagery events (T1/T2) found in {edf_path.name} for run {run}."
        )

    filtered_events = remapped_events[keep_mask]
    epochs = mne.Epochs(
        raw,
        events=filtered_events,
        event_id=target_event_id,
        tmin=tmin,
        tmax=tmax,
        proj=False,
        baseline=None,
        preload=True,
        verbose=False,
    )

    if len(epochs) == 0:
        raise DatasetError(
            f"Zero valid epochs extracted from {edf_path.name} for window [{tmin}, {tmax}]s."
        )

    X_run = epochs.get_data(copy=True).astype(np.float32)
    y_run = epochs.events[:, 2].astype(np.int64)
    return X_run, y_run, list(epochs.ch_names), float(epochs.info["sfreq"])


def load_physionet_motor_imagery(
    subject: int = 1,
    runs: Iterable[int] = DEFAULT_MOTOR_IMAGERY_RUNS,
    tmin: float = 0.0,
    tmax: float = 4.0,
    data_dir: Path | None = None,
    download: bool = True,
) -> LoadedEEGDataset:
    """Load real PhysioNet EEGBCI motor imagery epochs for a subject and run list.

    Parameters
    ----------
    subject:
        PhysioNet EEGBCI subject ID (default: 1).
    runs:
        Motor imagery run numbers (default: 4, 8, 12, 6, 10, 14).
    tmin, tmax:
        Epoch start and end time in seconds relative to cue onset.
    data_dir:
        Optional base data directory (defaults to backend/data).
    download:
        Whether to download missing EDF files from PhysioNet via MNE.
    """
    run_list = list(runs)
    if not run_list:
        raise DatasetError("At least one motor imagery run must be specified.")

    eeg_dir = get_eegbci_data_dir(data_dir)
    run_paths = _download_or_locate_runs(
        subject=subject,
        runs=run_list,
        data_dir=eeg_dir,
        download=download,
    )

    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    expected_channels: list[str] | None = None
    expected_sfreq: float | None = None
    expected_n_times: int | None = None
    loaded_files: list[str] = []

    for run in run_list:
        edf_path = run_paths[run]
        X_run, y_run, ch_names, sfreq = _extract_run_epochs(
            edf_path=edf_path,
            run=run,
            tmin=tmin,
            tmax=tmax,
        )

        if expected_channels is None:
            expected_channels = ch_names
            expected_sfreq = sfreq
            expected_n_times = X_run.shape[2]
        else:
            if ch_names != expected_channels:
                raise DatasetError(
                    f"Channel mismatch in run {run}: expected {len(expected_channels)} channels, "
                    f"got {len(ch_names)}."
                )
            if sfreq != expected_sfreq:
                raise DatasetError(
                    f"Sampling frequency mismatch in run {run}: expected {expected_sfreq} Hz, "
                    f"got {sfreq} Hz."
                )
            # Align timepoints if an EDF boundary differs by 1 sample due to rounding
            min_times = min(expected_n_times, X_run.shape[2])
            if X_run.shape[2] != expected_n_times:
                X_parts = [part[:, :, :min_times] for part in X_parts]
                X_run = X_run[:, :, :min_times]
                expected_n_times = min_times

        X_parts.append(X_run)
        y_parts.append(y_run)
        loaded_files.append(str(edf_path))

    X = np.concatenate(X_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)

    return LoadedEEGDataset(
        X=X,
        y=y,
        class_names=dict(CLASS_ID_TO_NAME),
        channel_names=expected_channels or [],
        sfreq=expected_sfreq or 0.0,
        tmin=tmin,
        tmax=tmax,
        subject=subject,
        runs=run_list,
        file_paths=loaded_files,
    )
