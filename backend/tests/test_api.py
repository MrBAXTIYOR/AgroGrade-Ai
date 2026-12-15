from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image
import torch

from app.core.config import CHECKPOINT_PATH
from app.core.config import _read_threshold
from app.main import app
from app.services import model_service as model_service_module
from app.services.model_service import ModelService
from app.services.preprocessing import preprocess_image


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def make_image_bytes(image_format: str = "JPEG") -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (64, 48), (150, 80, 30)).save(buffer, format=image_format)
    return buffer.getvalue()


def test_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["name"] == "AgroGrade AI"


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["device"] in {"cpu", "cuda"}


def test_valid_image_prediction(client):
    response = client.post(
        "/api/v1/predict",
        files={"file": ("fruit.jpg", make_image_bytes("JPEG"), "image/jpeg")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["prediction"]["fruit"]["label"] in {
        "apple", "banana", "guava", "lime", "orange", "pomegranate"
    }
    assert body["prediction"]["quality"]["label"] in {"good", "mixed", "bad"}
    assert 0.0 <= body["prediction"]["fruit"]["confidence"] <= 1.0
    assert 0.0 <= body["prediction"]["quality"]["confidence"] <= 1.0
    assert body["review"]["required"] == (
        body["review"]["fruit_review_required"]
        or body["review"]["quality_review_required"]
    )
    assert body["review"]["fruit_review_required"] == (
        body["prediction"]["fruit"]["confidence"] < 0.60
    )
    assert body["review"]["quality_review_required"] == (
        body["prediction"]["quality"]["confidence"] < 0.60
    )


def test_empty_upload(client):
    response = client.post(
        "/api/v1/predict",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )
    assert response.status_code == 400


def test_invalid_image(client):
    response = client.post(
        "/api/v1/predict",
        files={"file": ("broken.jpg", b"not an image", "image/jpeg")},
    )
    assert response.status_code == 400


def test_unsupported_format(client):
    buffer = BytesIO()
    Image.new("RGB", (20, 20), "red").save(buffer, format="GIF")
    response = client.post(
        "/api/v1/predict",
        files={"file": ("fruit.gif", buffer.getvalue(), "image/gif")},
    )
    assert response.status_code == 415


def test_file_too_large(client):
    response = client.post(
        "/api/v1/predict",
        files={"file": ("large.jpg", b"x" * (10 * 1024 * 1024 + 1), "image/jpeg")},
    )
    assert response.status_code == 413


def test_cpu_fallback_loads_checkpoint(monkeypatch):
    monkeypatch.setattr(model_service_module, "DEVICE", torch.device("cpu"))
    service = ModelService(CHECKPOINT_PATH)
    service.load()
    assert service.loaded is True
    assert service.device.type == "cpu"
    assert service.model is not None
    assert service.model.training is False
    prediction = service.predict(preprocess_image(make_image_bytes()))
    assert prediction["fruit"]["label"] in {
        "apple", "banana", "guava", "lime", "orange", "pomegranate"
    }


@pytest.mark.parametrize("value", ["not-a-number", "-0.1", "1.1", "nan", "inf"])
def test_invalid_review_threshold_fails_clearly(monkeypatch, value):
    monkeypatch.setenv("TEST_REVIEW_THRESHOLD", value)
    with pytest.raises(ValueError, match="TEST_REVIEW_THRESHOLD"):
        _read_threshold("TEST_REVIEW_THRESHOLD", 0.6)
