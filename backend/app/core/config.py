import os
import math
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / "backend" / ".env")

MODEL_ARCHITECTURE = os.getenv("MODEL_ARCHITECTURE", "resnet18").strip().lower()
if MODEL_ARCHITECTURE not in {"resnet18", "cnn"}:
    raise ValueError("MODEL_ARCHITECTURE must be either 'resnet18' or 'cnn'")

default_checkpoint = (
    "resnet18_best.pth" if MODEL_ARCHITECTURE == "resnet18" else "best_model.pth"
)
configured_checkpoint = os.getenv("MODEL_CHECKPOINT_PATH")
CHECKPOINT_PATH = (
    Path(configured_checkpoint)
    if configured_checkpoint
    else PROJECT_ROOT / "models" / default_checkpoint
)
if not CHECKPOINT_PATH.is_absolute():
    CHECKPOINT_PATH = PROJECT_ROOT / CHECKPOINT_PATH
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_IMAGE_DIMENSION = 10_000
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


def _read_threshold(name: str, default: float) -> float:
    value = os.getenv(name, str(default))
    try:
        threshold = float(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a number between 0 and 1") from error
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError(f"{name} must be a finite number between 0 and 1")
    return threshold


FRUIT_REVIEW_THRESHOLD = _read_threshold("FRUIT_REVIEW_THRESHOLD", 0.60)
QUALITY_REVIEW_THRESHOLD = _read_threshold("QUALITY_REVIEW_THRESHOLD", 0.60)

DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", ",".join(DEFAULT_CORS_ORIGINS)).split(",")
    if origin.strip()
]

for origin in CORS_ORIGINS:
    parsed_origin = urlsplit(origin)
    if (
        parsed_origin.scheme not in {"http", "https"}
        or not parsed_origin.netloc
        or parsed_origin.username is not None
        or parsed_origin.password is not None
        or parsed_origin.path not in {"", "/"}
        or parsed_origin.query
        or parsed_origin.fragment
    ):
        raise ValueError(f"Invalid CORS origin: {origin}")
    try:
        parsed_origin.port
    except ValueError as error:
        raise ValueError(f"Invalid CORS origin: {origin}") from error
