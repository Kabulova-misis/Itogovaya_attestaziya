"""Контракт HTTP-слоя: страница, предсказание, валидация."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

client = TestClient(app)
SAMPLE = Path(__file__).resolve().parent.parent / "data" / "samples" / "class_8_Bag.png"
SAMPLE_SHIRT = Path(__file__).resolve().parent.parent / "data" / "samples" / "class_6_Shirt.png"


def test_index_renders():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Распознавание одежды" in resp.text


def test_model_info():
    resp = client.get("/model/info")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["class_names"]) == 10
    assert body["model_exists"] is True


def test_predict_returns_all_probabilities():
    assert SAMPLE.exists(), f"нет сэмпла {SAMPLE}"
    resp = client.post("/predict", files={"file": ("bag.png", SAMPLE.read_bytes(), "image/png")})
    assert resp.status_code == 200
    body = resp.json()
    assert body["predicted_class"] == "Bag"
    assert len(body["probabilities"]) == 10
    assert len(body["top3"]) == 3
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-4


def test_rejects_wrong_extension():
    resp = client.post("/predict", files={"file": ("note.txt", b"hello", "text/plain")})
    assert resp.status_code == 400


def test_rejects_broken_png():
    resp = client.post("/predict", files={"file": ("fake.png", b"not-a-png", "image/png")})
    assert resp.status_code == 400


def test_batch_reports_per_file_status():
    files = [
        ("files", ("ok.png", SAMPLE.read_bytes(), "image/png")),
        ("files", ("bad.txt", b"x", "text/plain")),
    ]
    body = client.post("/predict/batch", files=files).json()
    assert body["count"] == 2
    assert body["items"][0]["ok"] is True
    assert body["items"][1]["ok"] is False


def _inverted_sample() -> bytes:
    """Тот же кадр, но тёмный объект на белом — как обычное фото товара."""
    orig = Image.open(SAMPLE_SHIRT).convert("L")
    buf = io.BytesIO()
    Image.fromarray(255 - np.array(orig)).save(buf, format="PNG")
    return buf.getvalue()


def test_auto_invert_triggers_on_white_background():
    data = _inverted_sample()
    body = client.post("/predict", files={"file": ("t.png", data, "image/png")}).json()
    assert body["inverted"] is True
    assert body["predicted_class"] == "Shirt"


def test_invert_off_is_honored_through_form_field():
    """UI шлёт invert полем формы — значение обязано влиять на результат."""
    data = _inverted_sample()
    auto = client.post("/predict", files={"file": ("t.png", data, "image/png")}).json()
    off = client.post(
        "/predict",
        files={"file": ("t.png", data, "image/png")},
        data={"invert": "false"},
    ).json()
    assert auto["inverted"] is True
    assert off["inverted"] is False
    assert off["confidence"] != auto["confidence"]


def test_invert_rejects_garbage():
    data = _inverted_sample()
    resp = client.post(
        "/predict",
        files={"file": ("t.png", data, "image/png")},
        data={"invert": "нет-конечно"},
    )
    assert resp.status_code == 400
