import csv
from io import BytesIO

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
import torch

from app.core.config import CHECKPOINT_PATH
from app.core.config import _read_threshold
from app.core.config import PROJECT_ROOT
from app.main import app
from app.services import model_service as model_service_module
from app.services.model_service import ModelService
from app.services.resnet18 import IMAGENET_MEAN, IMAGENET_STD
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


def test_real_validation_image_api_predictions_for_each_fruit(client):
    examples = {}
    manifest_path = PROJECT_ROOT / "data" / "splits" / "validation.csv"
    with manifest_path.open(newline="", encoding="utf-8") as manifest:
        for row in csv.DictReader(manifest):
            examples.setdefault(row["fruit"], PROJECT_ROOT / row["image_path"])

    assert set(examples) == {
        "apple", "banana", "guava", "lime", "orange", "pomegranate"
    }
    for image_path in examples.values():
        response = client.post(
            "/api/v1/predict",
            files={"file": (image_path.name, image_path.read_bytes(), "image/jpeg")},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["success"] is True
        assert set(body["prediction"]) == {"fruit", "quality"}
        assert set(body["prediction"]["fruit"]["probabilities"]) == {
            "apple", "banana", "guava", "lime", "orange", "pomegranate"
        }
        assert set(body["prediction"]["quality"]["probabilities"]) == {
            "good", "mixed", "bad"
        }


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


def test_resnet_service_applies_imagenet_normalization(monkeypatch):
    monkeypatch.setattr(model_service_module, "DEVICE", torch.device("cpu"))
    service = ModelService(CHECKPOINT_PATH, architecture="resnet18")
    service.load()
    captured = {}

    def capture_input(module, inputs):
        captured["input"] = inputs[0].detach().clone()

    hook = service.model.backbone.conv1.register_forward_pre_hook(
        capture_input
    )
    try:
        service.predict(np.zeros((1, 3, 256, 256), dtype=np.float32))
    finally:
        hook.remove()

    expected = -torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1) / torch.tensor(
        IMAGENET_STD
    ).view(1, 3, 1, 1)
    assert torch.allclose(captured["input"][:, :, 0, 0], expected[:, :, 0, 0])


def test_legacy_cnn_checkpoint_remains_loadable():
    checkpoint = PROJECT_ROOT / "models" / "best_model.pth"
    service = ModelService(checkpoint, architecture="cnn")
    service.load()
    assert isinstance(service.model, model_service_module.AgroGradeCNN)


@pytest.mark.parametrize("value", ["not-a-number", "-0.1", "1.1", "nan", "inf"])
def test_invalid_review_threshold_fails_clearly(monkeypatch, value):
    monkeypatch.setenv("TEST_REVIEW_THRESHOLD", value)
    with pytest.raises(ValueError, match="TEST_REVIEW_THRESHOLD"):
        _read_threshold("TEST_REVIEW_THRESHOLD", 0.6)
