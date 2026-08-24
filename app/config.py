"""Конфигурация сервиса: выбранные параметры читаются из исследования."""

from __future__ import annotations

import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
REPORTS = BASE_DIR / "reports"
ARTIFACTS = BASE_DIR / "artifacts"
CHOSEN_PATH = REPORTS / "chosen_config.json"

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

DEFAULTS = {
    "architecture": "simple_cnn",
    "image_size": 28,
    "resnet_image_size": 64,
    "dropout": 0.5,
    "learning_rate": 0.001,
    "batch_size": 64,
    "num_classes": 10,
    "seed": 42,
    "model_path": "artifacts/best_model.pth",
    "normalize_mean": 0.2860,
    "normalize_std": 0.3530,
}


def load_chosen() -> dict:
    cfg = dict(DEFAULTS)
    if CHOSEN_PATH.exists():
        data = json.loads(CHOSEN_PATH.read_text(encoding="utf-8"))
        cfg.update(data)
    # Переменные окружения имеют приоритет над файлом исследования.
    for key in list(cfg.keys()):
        env_key = f"CV_{key.upper()}"
        if env_key in os.environ:
            raw = os.environ[env_key]
            if isinstance(cfg[key], float):
                cfg[key] = float(raw)
            elif isinstance(cfg[key], int):
                cfg[key] = int(raw)
            else:
                cfg[key] = raw
    return cfg


def model_file(cfg: dict | None = None) -> Path:
    cfg = cfg or load_chosen()
    path = Path(cfg["model_path"])
    if not path.is_absolute():
        path = BASE_DIR / path
    return path
