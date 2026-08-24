"""Полный прогон обучения: сравнение архитектур и тюнинг.

Запись артефактов в reports/ и figures/. Лучшая модель — artifacts/best_model.pth.
Конфигурация-победитель — reports/chosen_config.json.
"""

from __future__ import annotations

import csv
import hashlib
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
from PIL import Image
from torchvision import datasets

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import CLASS_NAMES, BASE_DIR
from app.experiments import GRID, EPOCHS, PATIENCE, QUICK_EPOCHS, QUICK_PATIENCE
from app.metrics import analyze_errors, collect_predictions, compute_metrics, dump_json
from app.models import build_model, count_parameters
from app.preprocess import DATA_DIR, build_loaders, load_raw_pil
from app.train import set_seed, train_model

REPORTS = BASE_DIR / "reports"
FIGURES = BASE_DIR / "figures"
ARTIFACTS = BASE_DIR / "artifacts"
SAMPLES = BASE_DIR / "data" / "samples"


def ensure_dirs() -> None:
    for p in (REPORTS, FIGURES, ARTIFACTS, SAMPLES, DATA_DIR):
        p.mkdir(parents=True, exist_ok=True)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest() -> None:
    """Манифест ключевых файлов датасета Fashion-MNIST."""
    raw_root = DATA_DIR / "FashionMNIST" / "raw"
    rows = []
    if raw_root.exists():
        for path in sorted(raw_root.glob("*")):
            if path.is_file():
                rows.append(
                    {
                        "path": str(path.relative_to(BASE_DIR / "data")).replace("\\", "/"),
                        "format": path.suffix.lstrip(".") or "bin",
                        "bytes": path.stat().st_size,
                        "sha256": file_sha256(path),
                        "source": "torchvision.datasets.FashionMNIST",
                        "license": "MIT (Zalando Research)",
                    }
                )
    # Примеры для демо
    for path in sorted(SAMPLES.glob("*.png")):
        rows.append(
            {
                "path": str(path.relative_to(BASE_DIR / "data")).replace("\\", "/"),
                "format": "png",
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
                "source": "derived-from-FashionMNIST-test",
                "license": "MIT (Zalando Research)",
            }
        )
    man = BASE_DIR / "data" / "manifest.csv"
    with man.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["path", "format", "bytes", "sha256", "source", "license"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"manifest: {len(rows)} files -> {man}")


def export_samples() -> None:
    train_ds, test_ds = load_raw_pil(download=True)
    # По одному примеру на класс из тестовой части
    seen = set()
    for i in range(len(test_ds)):
        img, label = test_ds[i]
        if label in seen:
            continue
        seen.add(label)
        out = SAMPLES / f"class_{label}_{CLASS_NAMES[label].replace('/', '-')}.png"
        img.save(out)
        if len(seen) == 10:
            break
    print(f"samples: {len(seen)} class examples")


def eda() -> dict:
    train_ds, test_ds = load_raw_pil(download=True)
    labels = np.concatenate([train_ds.targets.numpy(), test_ds.targets.numpy()])
    # яркость
    bright = []
    contrast = []
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(train_ds), size=2000, replace=False)
    for i in sample_idx:
        arr = np.array(train_ds[i][0], dtype=np.float32) / 255.0
        bright.append(float(arr.mean()))
        contrast.append(float(arr.std()))

    counts = {CLASS_NAMES[i]: int((labels == i).sum()) for i in range(10)}
    report = {
        "dataset": "Fashion-MNIST",
        "source": "https://github.com/zalandoresearch/fashion-mnist",
        "n_train_official": len(train_ds),
        "n_test_official": len(test_ds),
        "n_total": len(train_ds) + len(test_ds),
        "image_size": [28, 28],
        "channels": 1,
        "n_classes": 10,
        "class_counts": counts,
        "balanced": max(counts.values()) == min(counts.values()),
        "brightness_mean": float(np.mean(bright)),
        "brightness_std": float(np.std(bright)),
        "contrast_mean": float(np.mean(contrast)),
        "contrast_std": float(np.std(contrast)),
        "split": "70/15/15 stratified-by-seed over combined official sets",
        "seed": 42,
    }
    dump_json(report, REPORTS / "eda.json")

    # график распределения
    fig, ax = plt.subplots(figsize=(10, 4))
    names = list(counts.keys())
    vals = [counts[n] for n in names]
    sns.barplot(x=names, y=vals, ax=ax, color="#0f6a5a")
    ax.set_title("Распределение классов (train+test)")
    ax.set_ylabel("число изображений")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_class_dist.png", dpi=120)
    plt.close(fig)

    # примеры
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    seen = {}
    for i in range(len(train_ds)):
        img, label = train_ds[i]
        if label in seen:
            continue
        seen[label] = img
        if len(seen) == 10:
            break
    for i, ax in enumerate(axes.ravel()):
        ax.imshow(seen[i], cmap="gray")
        ax.set_title(CLASS_NAMES[i], fontsize=8)
        ax.axis("off")
    fig.suptitle("Примеры по классам")
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_samples.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    sns.histplot(bright, ax=axes[0], color="#0f6a5a", bins=30)
    axes[0].set_title("Яркость (mean pixel)")
    sns.histplot(contrast, ax=axes[1], color="#8a5a2b", bins=30)
    axes[1].set_title("Контраст (std pixel)")
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_brightness.png", dpi=120)
    plt.close(fig)
    return report


def plot_history(history: dict, title: str, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].plot(history["train_loss"], label="train")
    axes[0].plot(history["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[1].plot(history["train_acc"], label="train")
    axes[1].plot(history["val_acc"], label="val")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_confusion(cm, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Матрица ошибок (test)")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def draw_architectures() -> None:
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.axis("off")
    ax.text(0.01, 0.6, "SimpleCNN\n28x28x1 → Conv32 → Pool → Conv64 → Pool → Conv128 → Pool\n→ Dense128 → Dropout → Dense10", fontsize=10, family="monospace")
    ax.text(0.01, 0.15, "ResNet18-TL\n28x28 → RGB 64x64 → frozen ResNet18 → Dropout → Dense256 → Dropout → Dense10", fontsize=10, family="monospace")
    ax.set_title("Архитектуры")
    fig.tight_layout()
    fig.savefig(FIGURES / "arch_overview.png", dpi=120)
    plt.close(fig)


def _row_from_existing(cfg: dict, device: str) -> dict | None:
    """Переиспользовать уже обученный чекпойнт, если он есть."""
    ckpt = ARTIFACTS / f"{cfg['name']}.pth"
    hist_path = REPORTS / f"history_{cfg['name']}.json"
    if not ckpt.exists():
        return None
    set_seed(42)
    loaders = build_loaders(cfg["architecture"], batch_size=cfg["batch_size"], seed=42)
    model = build_model(cfg["architecture"], dropout=cfg["dropout"], pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    preds = collect_predictions(model, loaders["val"], device)
    metrics = compute_metrics(preds["y_true"], preds["y_pred"])
    params = count_parameters(model)
    hist = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else {}
    return {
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


def run_grid(quick: bool = False, force: bool = False) -> list[dict]:
    """Сетка экспериментов. quick=True — меньше эпох для отладки."""
    epochs = QUICK_EPOCHS if quick else EPOCHS
    patience = QUICK_PATIENCE if quick else PATIENCE
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, "force:", force)

    configs = list(GRID)
    if quick:
        configs = [c for c in configs if c["architecture"] == "simple_cnn"][:2]
        configs += [c for c in GRID if c["architecture"] == "resnet18"][:1]

    rows = []
    for cfg in configs:
        print("\n===", cfg["name"], "===")
        reused = None if force else _row_from_existing(cfg, device)
        if reused is not None:
            print("reuse checkpoint", reused["checkpoint"], "val_f1=", reused["val_f1_macro"])
            rows.append(reused)
            continue
        set_seed(42)
        loaders = build_loaders(cfg["architecture"], batch_size=cfg["batch_size"], seed=42)
        model = build_model(cfg["architecture"], dropout=cfg["dropout"], pretrained=not quick)
        params = count_parameters(model)
        ckpt = ARTIFACTS / f"{cfg['name']}.pth"
        t0 = time.perf_counter()
        result = train_model(
            model,
            loaders["train"],
            loaders["val"],
            epochs=epochs,
            lr=cfg["lr"],
            patience=patience,
            device=device,
            checkpoint_path=ckpt,
        )
        train_sec = time.perf_counter() - t0
        preds = collect_predictions(model, loaders["val"], device)
        metrics = compute_metrics(preds["y_true"], preds["y_pred"])
        plot_history(result["history"], cfg["name"], FIGURES / f"history_{cfg['name']}.png")
        dump_json(result["history"], REPORTS / f"history_{cfg['name']}.json")
        row = {
            **cfg,
            "val_accuracy": metrics["accuracy"],
            "val_f1_macro": metrics["f1_macro"],
            "best_val_loss": result["best_val_loss"],
            "epochs_run": result["epochs_run"],
            "train_sec": round(train_sec, 2),
            "params_total": params["total"],
            "params_trainable": params["trainable"],
            "checkpoint": str(ckpt.relative_to(BASE_DIR)).replace("\\", "/"),
        }
        rows.append(row)
        print("val f1_macro:", metrics["f1_macro"], "acc:", metrics["accuracy"])

    # tuning.csv — полная сетка; comparison.csv — лучшая конфигурация на архитектуру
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
    comparison_rows = list(best_per_arch.values())
    with (REPORTS / "comparison.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(comparison_rows)

    # победитель по val F1 из полной сетки (tuning)
    winner = max(rows, key=lambda r: r["val_f1_macro"])
    print("\nWINNER:", winner["name"], winner["val_f1_macro"])

    # финальная оценка на тесте
    set_seed(42)
    loaders = build_loaders(winner["architecture"], batch_size=winner["batch_size"], seed=42)
    model = build_model(winner["architecture"], dropout=winner["dropout"], pretrained=False)
    state = torch.load(BASE_DIR / winner["checkpoint"], map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    preds = collect_predictions(model, loaders["test"], device)
    test_metrics = compute_metrics(preds["y_true"], preds["y_pred"])
    errors = analyze_errors(preds["y_true"], preds["y_pred"], preds["y_prob"])
    dump_json(test_metrics, REPORTS / "test_metrics.json")
    dump_json(errors, REPORTS / "error_analysis.json")
    plot_confusion(np.array(test_metrics["confusion_matrix"]), FIGURES / "confusion_matrix.png")

    # сохранить лучшую модель под стабильным именем
    best_path = ARTIFACTS / "best_model.pth"
    torch.save(state, best_path)

    # latency
    model.to(device).eval()
    sample, _ = next(iter(loaders["test"]))
    sample = sample[:1].to(device)
    # warmup
    with torch.no_grad():
        for _ in range(5):
            model(sample)
        t0 = time.perf_counter()
        for _ in range(50):
            model(sample)
        latency_ms = (time.perf_counter() - t0) / 50 * 1000

    chosen = {
        "architecture": winner["architecture"],
        "dropout": winner["dropout"],
        "learning_rate": winner["lr"],
        "batch_size": winner["batch_size"],
        "num_classes": 10,
        "seed": 42,
        "image_size": 28,
        "resnet_image_size": 64,
        "model_path": "artifacts/best_model.pth",
        "winner_name": winner["name"],
        "val_f1_macro": winner["val_f1_macro"],
        "test_accuracy": test_metrics["accuracy"],
        "test_f1_macro": test_metrics["f1_macro"],
        "inference_latency_ms": round(latency_ms, 3),
        "normalize_mean": 0.2860,
        "normalize_std": 0.3530,
        "split": {"train": 0.7, "val": 0.15, "test": 0.15},
        "dataset": "Fashion-MNIST",
    }
    dump_json(chosen, REPORTS / "chosen_config.json")

    # примеры ошибок / успехов для презентации
    save_prediction_examples(loaders, preds)
    return rows


def save_prediction_examples(loaders, preds) -> None:
    """Сохраняет несколько верных и неверных примеров."""
    # Нужны исходные PIL — возьмём из test subset индексов через raw
    from app.preprocess import _split_indices, ConcatFashion

    train_part, test_part = load_raw_pil(download=False)
    combined = ConcatFashion([train_part, test_part])
    _, _, test_idx = _split_indices(len(combined), seed=42)
    y_true = preds["y_true"]
    y_pred = preds["y_pred"]

    correct = np.where(y_true == y_pred)[0][:4]
    wrong = np.where(y_true != y_pred)[0][:4]

    def panel(indices, title, path):
        fig, axes = plt.subplots(1, len(indices), figsize=(10, 2.8))
        if len(indices) == 1:
            axes = [axes]
        for ax, li in zip(axes, indices):
            global_i = test_idx[int(li)]
            img, _ = combined[int(global_i)]
            ax.imshow(img, cmap="gray")
            ax.set_title(f"t:{CLASS_NAMES[int(y_true[li])]}\np:{CLASS_NAMES[int(y_pred[li])]}", fontsize=8)
            ax.axis("off")
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)

    if len(correct):
        panel(correct, "Верные предсказания", FIGURES / "examples_correct.png")
    if len(wrong):
        panel(wrong, "Ошибочные предсказания", FIGURES / "examples_errors.png")


def main() -> None:
    quick = "--quick" in sys.argv
    force = "--force" in sys.argv
    ensure_dirs()
    print("EDA…")
    eda()
    export_samples()
    draw_architectures()
    print("Training grid…")
    run_grid(quick=quick, force=force)
    write_manifest()
    print("DONE")


if __name__ == "__main__":
    main()
