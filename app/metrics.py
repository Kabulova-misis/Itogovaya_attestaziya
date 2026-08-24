"""Метрики и разбор ошибок классификации."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

from app.config import CLASS_NAMES


@torch.no_grad()
def collect_predictions(model: nn.Module, loader: DataLoader, device: str) -> dict:
    model.eval()
    model.to(device)
    y_true, y_pred, y_prob = [], [], []
    for inputs, targets in loader:
        inputs = inputs.to(device)
        logits = model(inputs)
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)
        y_true.extend(targets.cpu().numpy().tolist())
        y_pred.extend(preds.cpu().numpy().tolist())
        y_prob.extend(probs.cpu().numpy().tolist())
    return {
        "y_true": np.array(y_true),
        "y_pred": np.array(y_pred),
        "y_prob": np.array(y_prob),
    }


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_micro": float(precision_score(y_true, y_pred, average="micro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_micro": float(recall_score(y_true, y_pred, average="micro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_micro": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "per_class": classification_report(
            y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def analyze_errors(y_true, y_pred, y_prob, top_n: int = 8) -> dict:
    cm = confusion_matrix(y_true, y_pred)
    pairs = []
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            if i != j and cm[i, j] > 0:
                pairs.append(
                    {
                        "true": CLASS_NAMES[i],
                        "pred": CLASS_NAMES[j],
                        "count": int(cm[i, j]),
                    }
                )
    pairs.sort(key=lambda x: x["count"], reverse=True)

    wrong = np.where(y_true != y_pred)[0]
    margins = []
    for idx in wrong:
        true_p = float(y_prob[idx, y_true[idx]])
        pred_p = float(y_prob[idx, y_pred[idx]])
        margins.append(
            {
                "index": int(idx),
                "true": CLASS_NAMES[int(y_true[idx])],
                "pred": CLASS_NAMES[int(y_pred[idx])],
                "true_prob": true_p,
                "pred_prob": pred_p,
                "margin": pred_p - true_p,
            }
        )
    margins.sort(key=lambda x: x["margin"], reverse=True)

    return {
        "n_errors": int(len(wrong)),
        "error_rate": float(len(wrong) / max(len(y_true), 1)),
        "top_confused_pairs": pairs[:top_n],
        "high_confidence_errors": margins[:top_n],
        "note": (
            "Типичные путаницы — визуально близкие классы одежды "
            "(Shirt / T-shirt/top, Pullover / Coat)."
        ),
    }


def dump_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
