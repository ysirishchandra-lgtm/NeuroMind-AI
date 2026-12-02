"""FastAPI multipart upload endpoints for Custom EEG Upload & Prediction."""

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from app.ml.custom_eeg_upload import (
    MAX_EDF_UPLOAD_BYTES,
    CustomUploadNoTrainedModelsError,
    CustomUploadValidationError,
    predict_uploaded_edf_bytes,
    validate_uploaded_edf_bytes,
)
from app.schemas.custom_upload import (
    CustomEEGPredictionResponse,
    CustomEEGValidationResponse,
)

router = APIRouter(prefix="/custom-eeg", tags=["Custom EEG Upload"])


async def _read_upload_bounded(upload: UploadFile) -> bytes:
    """Stream upload in chunks so oversized files fail immediately without excessive RAM use."""
    chunks: list[bytes] = []
    total_bytes = 0
    chunk_size = 1024 * 1024  # 1 MB

    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > MAX_EDF_UPLOAD_BYTES:
            max_mb = MAX_EDF_UPLOAD_BYTES // (1024 * 1024)
            raise CustomUploadValidationError(
                f"Uploaded file exceeds the {max_mb} MB size limit."
            )
        chunks.append(chunk)

    return b"".join(chunks)


@router.post("/validate", response_model=CustomEEGValidationResponse)
async def validate_custom_eeg(
    file: UploadFile = File(..., description="EEG recording in EDF (.edf) format"),
) -> CustomEEGValidationResponse:
    """Validate an uploaded EDF recording and inspect channel, sampling, and epoch compatibility."""
    try:
        content = await _read_upload_bounded(file)
        report = validate_uploaded_edf_bytes(content=content, filename=file.filename)
    except CustomUploadNoTrainedModelsError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except CustomUploadValidationError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    finally:
        await file.close()

    return CustomEEGValidationResponse(**report)


@router.post("/predict", response_model=CustomEEGPredictionResponse)
async def predict_custom_eeg(
    file: UploadFile = File(..., description="EEG recording in EDF (.edf) format"),
    model: str = Form(
        default="both",
        description="Target model: 'model_a', 'model_b', or 'both'",
    ),
) -> CustomEEGPredictionResponse:
    """Validate an uploaded EDF recording and predict epochs using saved Model A / Model B."""
    try:
        content = await _read_upload_bounded(file)
        report = predict_uploaded_edf_bytes(
            content=content,
            filename=file.filename,
            target_model=model,
        )
    except CustomUploadNoTrainedModelsError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except CustomUploadValidationError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    finally:
        await file.close()

    return CustomEEGPredictionResponse(**report)
