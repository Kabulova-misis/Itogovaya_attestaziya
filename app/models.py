"""Архитектуры: простая CNN и ResNet18 с замороженным backbone."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class SimpleCNN(nn.Module):
    """Свёрточная сеть по схеме из задания (вариант А)."""

    def __init__(self, num_classes: int = 10, dropout: float = 0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class ResNet18Head(nn.Module):
    """Transfer Learning: ResNet18, базовые слои заморожены."""

    def __init__(self, num_classes: int = 10, dropout: float = 0.5, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        for param in backbone.parameters():
            param.requires_grad = False
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Fashion-MNIST: 1 канал → 3 канала для ImageNet-весов.
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        features = self.backbone(x)
        return self.head(features)


def build_model(architecture: str, num_classes: int = 10, dropout: float = 0.5,
                pretrained: bool = True) -> nn.Module:
    architecture = architecture.lower()
    if architecture in {"simple_cnn", "cnn", "simple"}:
        return SimpleCNN(num_classes=num_classes, dropout=dropout)
    if architecture in {"resnet18", "resnet18_tl", "resnet"}:
        return ResNet18Head(num_classes=num_classes, dropout=dropout, pretrained=pretrained)
    raise ValueError(f"Неизвестная архитектура: {architecture}")


def count_parameters(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}
