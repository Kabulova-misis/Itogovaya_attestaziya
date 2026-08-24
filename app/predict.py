"""Инференс: загрузка модели и предсказание по изображению."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from app.config import CLASS_NAMES, load_chosen, model_file
from app.models import build_model
from app.preprocess import array_to_tensor_cnn, array_to_tensor_resnet


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def get_model():
    cfg = load_chosen()
    path = model_file(cfg)
    model = build_model(
        cfg["architecture"],
        num_classes=int(cfg["num_classes"]),
        dropout=float(cfg["dropout"]),
        pretrained=False,
    )
    if not path.exists():
        raise FileNotFoundError(
            f"Файл модели не найден: {path}. Сначала выполните обучение "
            "(scripts/train_all.py или ноутбук)."
        )
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(_device())
    model.eval()
    return model, cfg


def clear_model_cache() -> None:
    get_model.cache_clear()


def load_image_bytes(data: bytes) -> np.ndarray:
    from io import BytesIO

    img = Image.open(BytesIO(data))
    img = img.convert("L")  # grayscale для Fashion-MNIST
    return np.array(img)


def predict_array(image: np.ndarray, invert: bool | None = None) -> dict:
    model, cfg = get_model()
    arch = str(cfg["architecture"]).lower()
    if arch in {"resnet18", "resnet18_tl", "resnet"}:
        tensor, was_inverted = array_to_tensor_resnet(
            image, int(cfg.get("resnet_image_size", 64)), invert=invert
        )
    else:
        tensor, was_inverted = array_to_tensor_cnn(image, invert=invert)
    device = _device()
    tensor = tensor.to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    pred_idx = int(probs.argmax())
    ranking = sorted(
        [
            {"class": CLASS_NAMES[i], "probability": float(probs[i])}
            for i in range(len(CLASS_NAMES))
        ],
        key=lambda x: x["probability"],
        reverse=True,
    )
    return {
        "predicted_class": CLASS_NAMES[pred_idx],
        "predicted_index": pred_idx,
        "confidence": float(probs[pred_idx]),
        "probabilities": {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))},
        "top3": ranking[:3],
        "inverted": was_inverted,
    }


def predict_bytes(data: bytes, invert: bool | None = None) -> dict:
    return predict_array(load_image_bytes(data), invert=invert)


def model_info() -> dict:
    cfg = load_chosen()
    path = model_file(cfg)
    return {
        "architecture": cfg["architecture"],
        "num_classes": cfg["num_classes"],
        "class_names": CLASS_NAMES,
        "dropout": cfg["dropout"],
        "learning_rate": cfg["learning_rate"],
        "batch_size": cfg["batch_size"],
        "image_size": cfg.get("image_size", 28),
        "model_path": str(path.relative_to(path.parents[1]) if path.exists() else path),
        "model_exists": path.exists(),
        "device": _device(),
        "dataset": "Fashion-MNIST",
        "metrics": _read_metrics(),
    }


def _read_metrics() -> dict | None:
    from app.config import REPORTS

    p = REPORTS / "test_metrics.json"
    if not p.exists():
        return None
    import json

    data = json.loads(p.read_text(encoding="utf-8"))
    return {
        "accuracy": data.get("accuracy"),
        "f1_macro": data.get("f1_macro"),
        "precision_macro": data.get("precision_macro"),
        "recall_macro": data.get("recall_macro"),
    }
