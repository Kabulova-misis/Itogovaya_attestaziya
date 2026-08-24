"""Тесты ядра: архитектуры, препроцессинг, API-контракт."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from app.models import SimpleCNN, ResNet18Head, build_model, count_parameters
from app.preprocess import array_to_tensor_cnn, _split_indices


def test_simple_cnn_forward_shape():
    model = SimpleCNN(num_classes=10, dropout=0.5)
    x = torch.randn(2, 1, 28, 28)
    y = model(x)
    assert y.shape == (2, 10)


def test_resnet_accepts_grayscale_batch():
    model = ResNet18Head(num_classes=10, dropout=0.5, pretrained=False)
    x = torch.randn(2, 1, 64, 64)
    y = model(x)
    assert y.shape == (2, 10)


def test_resnet_backbone_frozen():
    model = ResNet18Head(num_classes=10, pretrained=False)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert all(n.startswith("head.") for n in trainable)
    stats = count_parameters(model)
    assert stats["trainable"] < stats["total"]


def test_split_ratios():
    tr, va, te = _split_indices(1000, seed=42)
    assert (len(tr), len(va), len(te)) == (700, 150, 150)
    assert not (set(tr) & set(va))
    assert not (set(tr) & set(te))
    assert not (set(va) & set(te))
    assert len(set(tr) | set(va) | set(te)) == 1000


def test_split_is_deterministic():
    assert (_split_indices(1000, seed=42)[2] == _split_indices(1000, seed=42)[2]).all()
    assert not (_split_indices(1000, seed=42)[2] == _split_indices(1000, seed=7)[2]).all()


def test_array_to_tensor_cnn_range_and_size():
    img = np.random.randint(0, 255, size=(40, 30), dtype=np.uint8)
    t, _ = array_to_tensor_cnn(img)
    assert t.shape == (1, 1, 28, 28)
    assert float(t.min()) >= 0.0
    assert float(t.max()) <= 1.0


def test_auto_invert_dark_on_white():
    img = np.full((28, 28), 255, dtype=np.uint8)
    img[8:20, 10:18] = 20
    t, inverted = array_to_tensor_cnn(img)
    assert inverted is True
    assert float(t.mean()) < 0.5
    assert float(t[0, 0, 14, 14]) > 0.5


def test_build_model_unknown():
    with pytest.raises(ValueError):
        build_model("nope")
