from pathlib import Path
from typing import Any

import torch
from torch import nn

from ..core.config import CHECKPOINT_PATH


FRUIT_CLASSES = ["apple", "banana", "guava", "lime", "orange", "pomegranate"]
QUALITY_CLASSES = ["good", "mixed", "bad"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class AgroGradeCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fruit_classifier = nn.Linear(128, 6)
        self.quality_classifier = nn.Linear(128, 3)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fruit_classifier(x), self.quality_classifier(x)


class ModelService:
    def __init__(self, checkpoint_path: Path = CHECKPOINT_PATH) -> None:
        self.checkpoint_path = checkpoint_path
        self.device = DEVICE
        self.model: AgroGradeCNN | None = None
        self.loaded = False

    def load(self) -> None:
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {self.checkpoint_path}")

        try:
            model = AgroGradeCNN()
            checkpoint = torch.load(
                str(self.checkpoint_path),
                map_location=self.device,
                weights_only=True,
            )
            if not isinstance(checkpoint, dict):
                raise TypeError("Checkpoint must contain a model state dictionary")
            model.load_state_dict(checkpoint)
            model.to(self.device)
            model.eval()
            self.model = model
            self.loaded = True
        except Exception as error:
            self.loaded = False
            raise RuntimeError(f"Failed to load model checkpoint: {error}") from error

    def predict(self, tensor_data: Any) -> dict[str, dict[str, float | str]]:
        if not self.loaded or self.model is None:
            raise RuntimeError("Model is not loaded")

        tensor = torch.as_tensor(tensor_data, dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            fruit_logits, quality_logits = self.model(tensor)
            fruit_probs = torch.softmax(fruit_logits, dim=1)[0].detach().cpu().numpy()
            quality_probs = torch.softmax(quality_logits, dim=1)[0].detach().cpu().numpy()

        fruit_index = int(fruit_probs.argmax())
        quality_index = int(quality_probs.argmax())
        return {
            "fruit": {
                "label": FRUIT_CLASSES[fruit_index],
                "confidence": float(fruit_probs[fruit_index]),
                "probabilities": {
                    label: float(fruit_probs[index])
                    for index, label in enumerate(FRUIT_CLASSES)
                },
            },
            "quality": {
                "label": QUALITY_CLASSES[quality_index],
                "confidence": float(quality_probs[quality_index]),
                "probabilities": {
                    label: float(quality_probs[index])
                    for index, label in enumerate(QUALITY_CLASSES)
                },
            },
        }
