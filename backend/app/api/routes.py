from io import BytesIO
import logging

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
import torch

from ..core.config import (
    ALLOWED_FORMATS,
    FRUIT_REVIEW_THRESHOLD,
    MAX_IMAGE_DIMENSION,
    MAX_IMAGE_PIXELS,
    MAX_UPLOAD_BYTES,
    QUALITY_REVIEW_THRESHOLD,
)
from ..schemas.prediction import PredictionResponse
from ..services.preprocessing import preprocess_image


router = APIRouter()
logger = logging.getLogger(__name__)


async def read_upload_limited(file: UploadFile) -> bytes:
    chunks: list[bytes] = []
    total_size = 0
    while True:
        chunk = await file.read(min(64 * 1024, MAX_UPLOAD_BYTES + 1 - total_size))
        if not chunk:
            break
        total_size += len(chunk)
        if total_size > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Image exceeds the 10 MB maximum size",
            )
        chunks.append(chunk)
    return b"".join(chunks)


@router.get("/")
def root() -> dict[str, str]:
    return {
        "name": "AgroGrade AI",
        "description": "Fruit type and quality image classification API",
        "docs": "/docs",
    }


@router.get("/health")
def health(request: Request) -> dict[str, object]:
    model_service = request.app.state.model_service
    return {
        "status": "ok",
        "model_loaded": model_service.loaded,
        "device": str(model_service.device),
        "cuda_available": torch.cuda.is_available(),
    }


@router.post("/api/v1/predict", response_model=PredictionResponse)
async def predict(request: Request, file: UploadFile | None = File(default=None)) -> dict:
    if file is None:
        raise HTTPException(status_code=400, detail="No image file was provided")
    if not file.filename:
        await file.close()
        raise HTTPException(status_code=400, detail="The uploaded file has no filename")

    try:
        content = await read_upload_limited(file)
        if not content:
            raise HTTPException(status_code=400, detail="The uploaded file is empty")

        with Image.open(BytesIO(content)) as image:
            image_format = image.format
            width, height = image.size
            if image_format not in ALLOWED_FORMATS:
                raise HTTPException(
                    status_code=415,
                    detail="Unsupported image format. Use JPEG, PNG, or WebP",
                )
            if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
                raise HTTPException(status_code=400, detail="Image dimensions are too large")
            if width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=400, detail="Image dimensions are too large")
            image.verify()
    except HTTPException:
        raise
    except Image.DecompressionBombError:
        raise HTTPException(status_code=400, detail="Image dimensions are too large")
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=400, detail="Invalid or corrupted image")
    finally:
        await file.close()

    try:
        tensor_data = await run_in_threadpool(preprocess_image, content)
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=400, detail="Invalid or corrupted image")
    except Exception:
        logger.exception("Image preprocessing failed")
        raise HTTPException(status_code=500, detail="Image preprocessing failed")

    model_service = request.app.state.model_service
    try:
        prediction = await run_in_threadpool(model_service.predict, tensor_data)
    except Exception:
        logger.exception("Model inference failed")
        raise HTTPException(status_code=500, detail="Model inference failed")

    fruit_review_required = (
        prediction["fruit"]["confidence"] < FRUIT_REVIEW_THRESHOLD
    )
    quality_review_required = (
        prediction["quality"]["confidence"] < QUALITY_REVIEW_THRESHOLD
    )
    reasons = []
    if fruit_review_required:
        reasons.append("Fruit prediction score is below the configured review threshold.")
    if quality_review_required:
        reasons.append("Quality prediction score is below the configured review threshold.")

    return {
        "success": True,
        "filename": file.filename,
        "prediction": prediction,
        "device": str(model_service.device),
        "review": {
            "required": fruit_review_required or quality_review_required,
            "fruit_review_required": fruit_review_required,
            "quality_review_required": quality_review_required,
            "reasons": reasons,
        },
    }
