import torch
from torch import nn
from torchvision import models


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ResNet18MultiTask(nn.Module):
    def __init__(
        self,
        pretrained: bool = True,
        fruit_classes: int = 6,
        quality_classes: int = 3,
    ) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        self.backbone.fc = nn.Identity()
        self.fruit_classifier = nn.Linear(512, fruit_classes)
        self.quality_classifier = nn.Linear(512, quality_classes)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(images)
        return self.fruit_classifier(features), self.quality_classifier(features)

    def set_stage(self, stage: str) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        for parameter in self.fruit_classifier.parameters():
            parameter.requires_grad = True
        for parameter in self.quality_classifier.parameters():
            parameter.requires_grad = True

        if stage == "finetune":
            for parameter in self.backbone.layer4.parameters():
                parameter.requires_grad = True

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            for module in self.backbone.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm) and all(
                    not parameter.requires_grad
                    for parameter in module.parameters(recurse=False)
                ):
                    module.eval()
        return self
