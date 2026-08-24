"""Финализация артефактов из уже обученных чекпойнтов (без повторного обучения)."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import CLASS_NAMES, BASE_DIR
from app.experiments import GRID
from app.metrics import analyze_errors, collect_predictions, compute_metrics, dump_json
from app.models import build_model, count_parameters
from app.preprocess import build_loaders, load_raw_pil
from app.train import set_seed
from scripts.train_all import (
    ARTIFACTS,
    FIGURES,
    REPORTS,
    plot_confusion,
    plot_history,
    save_prediction_examples,
    write_manifest,
)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for cfg in GRID:
        ckpt = ARTIFACTS / f"{cfg['name']}.pth"
        if not ckpt.exists():
            print("skip missing", ckpt)
            continue
        print("eval", cfg["name"])
        set_seed(42)
        loaders = build_loaders(cfg["architecture"], batch_size=cfg["batch_size"], seed=42)
        model = build_model(cfg["architecture"], dropout=cfg["dropout"], pretrained=False)
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        preds = collect_predictions(model, loaders["val"], device)
        metrics = compute_metrics(preds["y_true"], preds["y_pred"])
        params = count_parameters(model)
        hist_path = REPORTS / f"history_{cfg['name']}.json"
        hist = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else {}
        if hist and not (FIGURES / f"history_{cfg['name']}.png").exists():
            plot_history(hist, cfg["name"], FIGURES / f"history_{cfg['name']}.png")
        rows.append(
            {
                **cfg,
                "val_accuracy": metrics["accuracy"],
                "val_f1_macro": metrics["f1_macro"],
                "best_val_loss": min(hist.get("val_loss", [float("nan")])),
                "epochs_run": len(hist.get("train_loss", [])),
                "train_sec": round(sum(hist.get("epoch_sec", [])), 2),
                "params_total": params["total"],
                "params_trainable": params["trainable"],
                "checkpoint": str(ckpt.relative_to(BASE_DIR)).replace("\\", "/"),
            }
        )
        print("  f1=", metrics["f1_macro"], "acc=", metrics["accuracy"])

    if not rows:
        raise SystemExit("нет чекпойнтов")

    fieldnames = list(rows[0].keys())
    with (REPORTS / "tuning.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    best_per_arch: dict[str, dict] = {}
    for row in rows:
        arch = row["architecture"]
        if arch not in best_per_arch or row["val_f1_macro"] > best_per_arch[arch]["val_f1_macro"]:
            best_per_arch[arch] = row
    with (REPORTS / "comparison.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(list(best_per_arch.values()))

    winner = max(rows, key=lambda r: r["val_f1_macro"])
    print("WINNER", winner["name"], winner["val_f1_macro"])

    set_seed(42)
    loaders = build_loaders(winner["architecture"], batch_size=int(winner["batch_size"]), seed=42)
    model = build_model(winner["architecture"], dropout=float(winner["dropout"]), pretrained=False)
    state = torch.load(BASE_DIR / winner["checkpoint"], map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    preds = collect_predictions(model, loaders["test"], device)
    test_metrics = compute_metrics(preds["y_true"], preds["y_pred"])
    errors = analyze_errors(preds["y_true"], preds["y_pred"], preds["y_prob"])
    dump_json(test_metrics, REPORTS / "test_metrics.json")
    dump_json(errors, REPORTS / "error_analysis.json")
    plot_confusion(np.array(test_metrics["confusion_matrix"]), FIGURES / "confusion_matrix.png")
    torch.save(state, ARTIFACTS / "best_model.pth")

    model.to(device).eval()
    sample, _ = next(iter(loaders["test"]))
    sample = sample[:1].to(device)
    with torch.no_grad():
        for _ in range(5):
            model(sample)
        t0 = time.perf_counter()
        for _ in range(50):
            model(sample)
        latency_ms = (time.perf_counter() - t0) / 50 * 1000

    chosen = {
        "architecture": winner["architecture"],
        "dropout": float(winner["dropout"]),
        "learning_rate": float(winner["lr"]),
        "batch_size": int(winner["batch_size"]),
        "num_classes": 10,
        "seed": 42,
        "image_size": 28,
        "resnet_image_size": 64,
        "model_path": "artifacts/best_model.pth",
        "winner_name": winner["name"],
        "val_f1_macro": float(winner["val_f1_macro"]),
        "test_accuracy": test_metrics["accuracy"],
        "test_f1_macro": test_metrics["f1_macro"],
        "inference_latency_ms": round(latency_ms, 3),
        "normalize_mean": 0.2860,
        "normalize_std": 0.3530,
        "split": {"train": 0.7, "val": 0.15, "test": 0.15},
        "dataset": "Fashion-MNIST",
    }
    dump_json(chosen, REPORTS / "chosen_config.json")
    save_prediction_examples(loaders, preds)
    write_manifest()
    print("DONE", chosen)


if __name__ == "__main__":
    main()
