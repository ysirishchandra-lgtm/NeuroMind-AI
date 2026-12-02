"""Dataset loading and inspection routes."""

from fastapi import APIRouter, HTTPException, Query, status

from app.ml.dataset_loader import (
    DEFAULT_MOTOR_IMAGERY_RUNS,
    DatasetDownloadError,
    DatasetError,
    DatasetNotFoundError,
    load_physionet_motor_imagery,
)
from app.schemas.dataset import DatasetInfoResponse

router = APIRouter(prefix="/dataset", tags=["Dataset"])


@router.get("/inspect", response_model=DatasetInfoResponse)
def inspect_dataset(
    subject: int = Query(default=1, ge=1, le=109, description="PhysioNet EEGBCI subject ID"),
    download: bool = Query(
        default=True,
        description="Download missing Subject EDF files from PhysioNet if not cached locally",
    ),
    tmin: float = Query(default=0.0, description="Epoch start time in seconds"),
    tmax: float = Query(default=4.0, gt=0.0, description="Epoch end time in seconds"),
) -> DatasetInfoResponse:
    """Load real PhysioNet motor imagery EEG epochs and return dataset statistics."""
    if tmax <= tmin:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="tmax must be greater than tmin.",
        )

    try:
        dataset = load_physionet_motor_imagery(
            subject=subject,
            runs=DEFAULT_MOTOR_IMAGERY_RUNS,
            tmin=tmin,
            tmax=tmax,
            download=download,
        )
    except DatasetNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except DatasetDownloadError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    except DatasetError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return DatasetInfoResponse(**dataset.get_info())
