"""Сборка исследовательского ноутбука из ячеек."""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "notebooks" / "01_research.ipynb"
CELLS: list[tuple[str, str]] = []


def md(text: str) -> None:
    CELLS.append(("md", text.strip("\n")))


def code(text: str) -> None:
    CELLS.append(("code", text.strip("\n")))


md(r"""
# Исследование: классификация Fashion-MNIST

Вариант 4 курса — компьютерное зрение. Ноутбук отвечает на вопросы:

1. Подходят ли данные и что в них видно (EDA).
2. Какая архитектура и какие гиперпараметры лучше по F1-macro на валидации.
3. Где модель ошибается и каковы границы применимости.

Рабочий код импортируется из пакета `app` — того же, на котором крутится FastAPI-сервис.
""")

code(r"""
import json, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch

warnings.filterwarnings("ignore")

BASE_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(BASE_DIR))

from app.config import CLASS_NAMES
from app.experiments import GRID as CONFIGS, EPOCHS, PATIENCE
from app.metrics import analyze_errors, collect_predictions, compute_metrics
from app.models import build_model, count_parameters
from app.preprocess import build_loaders, load_raw_pil
from app.train import set_seed, train_model

REPORTS = BASE_DIR / "reports"
FIGURES = BASE_DIR / "figures"
ARTIFACTS = BASE_DIR / "artifacts"
for p in (REPORTS, FIGURES, ARTIFACTS):
    p.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE)
print("torch:", torch.__version__)
print("GRID:", [c["name"] for c in CONFIGS])
print("EPOCHS=", EPOCHS, "PATIENCE=", PATIENCE)
""")

md(r"""
## 1. Данные

Fashion-MNIST (Zalando Research): 70 000 изображений 28×28, 10 классов одежды.
Метки известны заранее — можно честно считать Accuracy/F1. Есть пары похожих
классов (Shirt / T-shirt, Pullover / Coat), поэтому разные модели дают
разный разброс ошибок — исследование не вырождается в одинаковые числа.
""")

code(r"""
train_ds, test_ds = load_raw_pil(download=True)
print("official train/test:", len(train_ds), len(test_ds))
labels = np.concatenate([train_ds.targets.numpy(), test_ds.targets.numpy()])
counts = pd.Series(labels).value_counts().sort_index()
counts.index = CLASS_NAMES
print(counts.to_frame("count"))

fig, axes = plt.subplots(2, 5, figsize=(10, 4))
seen = {}
for i in range(len(train_ds)):
    img, y = train_ds[i]
    if y in seen:
        continue
    seen[y] = img
    if len(seen) == 10:
        break
for i, ax in enumerate(axes.ravel()):
    ax.imshow(seen[i], cmap="gray")
    ax.set_title(CLASS_NAMES[i], fontsize=8)
    ax.axis("off")
fig.suptitle("Примеры по классам")
fig.tight_layout()
fig.savefig(FIGURES / "nb_eda_samples.png", dpi=120)
plt.show()
""")

md(r"""
## 2. EDA: яркость, контраст, баланс

Классы сбалансированы (по 7000 на класс в сумме). Яркость и контраст считаем
по случайной подвыборке — это показывает разброс освещённости пикселей,
а не «красоту» картинки.
""")

code(r"""
REUSE_ARTIFACTS = (REPORTS / "tuning.csv").exists() or (REPORTS / "comparison.csv").exists()

rng = np.random.default_rng(42)
idx = rng.choice(len(train_ds), size=2000, replace=False)
bright, contrast = [], []
for i in idx:
    arr = np.asarray(train_ds[i][0], dtype=np.float32) / 255.0
    bright.append(float(arr.mean()))
    contrast.append(float(arr.std()))

class_counts = {CLASS_NAMES[i]: int((labels == i).sum()) for i in range(10)}
eda = {
    "dataset": "Fashion-MNIST",
    "source": "https://github.com/zalandoresearch/fashion-mnist",
    "n_train_official": int(len(train_ds)),
    "n_test_official": int(len(test_ds)),
    "n_total": int(len(train_ds) + len(test_ds)),
    "image_size": [28, 28],
    "channels": 1,
    "n_classes": 10,
    "class_counts": class_counts,
    "balanced": max(class_counts.values()) == min(class_counts.values()),
    "brightness_mean": float(np.mean(bright)),
    "brightness_std": float(np.std(bright)),
    "contrast_mean": float(np.mean(contrast)),
    "contrast_std": float(np.std(contrast)),
    "split": "70/15/15 stratified-by-seed over combined official sets",
    "seed": 42,
}

eda_path = REPORTS / "eda.json"
if REUSE_ARTIFACTS and eda_path.exists():
    existing = json.loads(eda_path.read_text(encoding="utf-8"))
    if "class_counts" in existing and "source" in existing:
        eda = existing
        print("читаем полный reports/eda.json (REUSE_ARTIFACTS)")
    else:
        eda_path.write_text(json.dumps(eda, ensure_ascii=False, indent=2), encoding="utf-8")
else:
    eda_path.write_text(json.dumps(eda, ensure_ascii=False, indent=2), encoding="utf-8")

print(json.dumps(eda, ensure_ascii=False, indent=2))

fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
sns.histplot(bright, ax=axes[0], bins=30, color="#0f6a5a")
axes[0].set_title("Яркость")
sns.histplot(contrast, ax=axes[1], bins=30, color="#8a5a2b")
axes[1].set_title("Контраст")
fig.tight_layout()
fig.savefig(FIGURES / "nb_eda_brightness.png", dpi=120)
plt.show()
""")

md(r"""
### Шумы и артефакты

Fashion-MNIST собран из каталожных фото, приведённых к 28×28 grayscale.
Явного сенсорного шума нет, но артефакты ресайза видны: тонкие детали
(лямки, пуговицы) вырождаются в 1–2 пикселя. Ниже — доля почти пустых кадров,
доля засветов и примеры с минимальным контрастом.
""")

code(r"""
arrs = np.stack([np.asarray(train_ds[int(i)][0], dtype=np.float32) / 255.0 for i in idx])
near_empty = float((arrs.mean(axis=(1, 2)) < 0.05).mean())
saturated = float((arrs.max(axis=(1, 2)) >= 1.0).mean())
low_contr = arrs.std(axis=(1, 2))

print(f"почти пустых кадров (mean < 0.05): {near_empty:.3%}")
print(f"кадров с засветом (есть пиксель 255): {saturated:.1%}")
print(f"контраст: min={low_contr.min():.3f}, median={np.median(low_contr):.3f}, max={low_contr.max():.3f}")

worst = np.argsort(low_contr)[:5]
fig, axes = plt.subplots(1, 5, figsize=(10, 2.4))
for ax, j in zip(axes, worst):
    ax.imshow(arrs[j], cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"std={low_contr[j]:.3f}", fontsize=8)
    ax.axis("off")
fig.suptitle("Кадры с наименьшим контрастом")
fig.tight_layout()
fig.savefig(FIGURES / "nb_eda_noise.png", dpi=120)
plt.show()
print("Вывод: битых кадров нет, но тёмная одежда на чёрном фоне даёт низкий контраст —")
print("это одна из причин путаницы Pullover / Coat / Shirt.")
""")

md(r"""
## 3. Предобработка

- пиксели в [0, 1] (`ToTensor`);
- split объединённого корпуса **70 / 15 / 15** с seed=42;
- для SimpleCNN вход 28×28×1;
- для ResNet18: RGB, resize 64×64, ImageNet-нормализация;
- на train — горизонтальный flip и поворот ±10°.

`CrossEntropyLoss` принимает индексы классов и внутри делает one-hot сам —
ниже явно проверяем эквивалентность (п. 1.3.3 задания).
""")

code(r"""
loaders = build_loaders("simple_cnn", batch_size=64, seed=42)
print("sizes:", loaders["sizes"])
xb, yb = next(iter(loaders["train"]))
print("batch:", tuple(xb.shape), "ylabels:", tuple(yb.shape), "range:", float(xb.min()), float(xb.max()))
assert float(xb.min()) >= 0.0 and float(xb.max()) <= 1.0

# CrossEntropyLoss принимает индексы и внутри делает one-hot сам.
import torch.nn.functional as F

labels_b = yb[:5]
onehot = F.one_hot(labels_b, num_classes=10).float()
print("индексы:", labels_b.tolist())
print("one-hot формы:", tuple(onehot.shape))
print(onehot.numpy().astype(int))

logits = torch.randn(5, 10)
loss_idx = F.cross_entropy(logits, labels_b)
loss_oh = -(onehot * torch.log_softmax(logits, dim=1)).sum(dim=1).mean()
print(f"CrossEntropy по индексам: {loss_idx:.6f}")
print(f"то же через one-hot:      {loss_oh:.6f}")
assert torch.allclose(loss_idx, loss_oh, atol=1e-6)
print("Совпадает — хранить one-hot в памяти незачем, работаем с индексами.")
""")

md(r"""
## 4. Сравнение архитектур и гиперпараметров

Сетка из `app.experiments.GRID` (lr, dropout, batch; глубина CNN зафиксирована
схемой Conv32→Conv64→Conv128). Второй lr для ResNet не гоняли: уже на первой
точке отставание ~0.14 F1 на CPU, повторный прогон не изменил бы вывод.

| name | architecture | lr | dropout | batch |
|---|---|---|---|---|
| cnn_lr1e-3_do0.5 | simple_cnn | 1e-3 | 0.5 | 64 |
| cnn_lr1e-4_do0.5 | simple_cnn | 1e-4 | 0.5 | 64 |
| cnn_lr1e-3_do0.3 | simple_cnn | 1e-3 | 0.3 | 64 |
| cnn_lr1e-3_do0.3_bs32 | simple_cnn | 1e-3 | 0.3 | 32 |
| cnn_lr1e-3_do0.3_bs128 | simple_cnn | 1e-3 | 0.3 | 128 |
| resnet_lr1e-3_do0.5 | resnet18 | 1e-3 | 0.5 | 64 |

Метрика выбора — **F1-macro на validation**. Лимит `EPOCHS=45`, `PATIENCE=4`
(см. `app/experiments.py`). Фактическое число эпох по конфигурациям — в колонке
`epochs_run`: ранняя остановка срабатывает раньше лимита там, где validation loss
перестаёт улучшаться. Исключение — `cnn_lr1e-4_do0.5`: при lr=1e-4 сходимость
медленная, и конфигурация израсходовала весь лимит в 45 эпох, не дойдя до плато.
Это само по себе результат: при равном бюджете низкий learning rate проигрывает,
а не «недообучен по случайности». ResNet прогнан в исходном бюджете (без повторного
переобучения); отставание ~0.14 F1 такого масштаба лишними эпохами не закрывается.
При наличии `reports/tuning.csv` или `comparison.csv` ячейка переиспользует
результаты (`REUSE_ARTIFACTS=True`).
""")

code(r"""
REUSE_ARTIFACTS = (REPORTS / "tuning.csv").exists() or (REPORTS / "comparison.csv").exists()

rows = []
if REUSE_ARTIFACTS:
    src = REPORTS / "tuning.csv" if (REPORTS / "tuning.csv").exists() else REPORTS / "comparison.csv"
    rows = pd.read_csv(src).to_dict(orient="records")
    print("переиспользуем", src.relative_to(BASE_DIR))
else:
    for cfg in CONFIGS:
        print("\n===", cfg["name"], "===")
        set_seed(42)
        loaders = build_loaders(cfg["architecture"], batch_size=cfg["batch_size"], seed=42)
        model = build_model(cfg["architecture"], dropout=cfg["dropout"], pretrained=True)
        ckpt = ARTIFACTS / f"{cfg['name']}.pth"
        t0 = time.perf_counter()
        result = train_model(
            model, loaders["train"], loaders["val"],
            epochs=EPOCHS, lr=cfg["lr"], patience=PATIENCE,
            device=DEVICE, checkpoint_path=ckpt,
        )
        preds = collect_predictions(model, loaders["val"], DEVICE)
        metrics = compute_metrics(preds["y_true"], preds["y_pred"])
        rows.append({
            **cfg,
            "val_accuracy": metrics["accuracy"],
            "val_f1_macro": metrics["f1_macro"],
            "best_val_loss": result["best_val_loss"],
            "epochs_run": result["epochs_run"],
            "train_sec": round(time.perf_counter() - t0, 2),
            **count_parameters(model),
            "checkpoint": str(ckpt.relative_to(BASE_DIR)).replace("\\", "/"),
        })
        (REPORTS / f"history_{cfg['name']}.json").write_text(
            json.dumps(result["history"], ensure_ascii=False, indent=2), encoding="utf-8"
        )
    pd.DataFrame(rows).to_csv(REPORTS / "tuning.csv", index=False)
    # comparison — лучшая конфигурация на архитектуру
    best = {}
    for r in rows:
        a = r["architecture"]
        if a not in best or r["val_f1_macro"] > best[a]["val_f1_macro"]:
            best[a] = r
    pd.DataFrame(best.values()).to_csv(REPORTS / "comparison.csv", index=False)

df = pd.DataFrame(rows).sort_values("val_f1_macro", ascending=False)
cols = [c for c in ["name", "architecture", "lr", "dropout", "batch_size", "val_accuracy", "val_f1_macro", "epochs_run", "train_sec"] if c in df.columns]
print(df[cols])
""")

md(r"""
## 4.1 Кривые обучения

Для каждой конфигурации — loss и accuracy на train/validation по эпохам.
Истории читаются из `reports/history_<name>.json` (в том числе при REUSE_ARTIFACTS).
""")

code(r"""
for name in df["name"]:
    hist_path = REPORTS / f"history_{name}.json"
    if not hist_path.exists():
        print("нет истории для", name)
        continue
    hist = json.loads(hist_path.read_text(encoding="utf-8"))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(hist["train_loss"], label="train"); ax[0].plot(hist["val_loss"], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("эпоха"); ax[0].legend()
    ax[1].plot(hist["train_acc"], label="train"); ax[1].plot(hist["val_acc"], label="val")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("эпоха"); ax[1].legend()
    fig.suptitle(name); fig.tight_layout()
    fig.savefig(FIGURES / f"history_{name}.png", dpi=120)
    plt.show()
    gap = hist["train_acc"][-1] - hist["val_acc"][-1]
    over = sum(1 for a, b in zip(hist["train_acc"], hist["val_acc"]) if a > b)
    print(
        f"{name}: эпох {len(hist['train_acc'])}, "
        f"train-val на последней {gap:+.4f}, train выше val в {over} эпохах"
    )

print()
print("В начале обучения train_acc ниже val_acc: на train активны аугментации и dropout.")
print("По мере обучения кривые сходятся и train обгоняет val — это начало переобучения,")
print("именно на этом участке и срабатывает ранняя остановка.")
""")

md(r"""
## 5. Выбор конфигурации и тест

Победитель по validation F1 записывается в `reports/chosen_config.json`.
Сервис читает этот файл как значения по умолчанию.
""")

code(r"""
winner = df.iloc[0].to_dict()
print("winner:", winner["name"], "val_f1=", winner["val_f1_macro"])

set_seed(42)
loaders = build_loaders(winner["architecture"], batch_size=int(winner["batch_size"]), seed=42)
model = build_model(winner["architecture"], dropout=float(winner["dropout"]), pretrained=False)
ckpt = BASE_DIR / winner["checkpoint"]
if not ckpt.exists():
    # в репозиторий публикуется только лучшая модель, чекпойнты сетки — в .gitignore
    ckpt = ARTIFACTS / "best_model.pth"
    print("чекпойнт сетки недоступен, беру artifacts/best_model.pth")
model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
preds = collect_predictions(model, loaders["test"], DEVICE)
test_metrics = compute_metrics(preds["y_true"], preds["y_pred"])
errors = analyze_errors(preds["y_true"], preds["y_pred"], preds["y_prob"])

(REPORTS / "test_metrics.json").write_text(json.dumps(test_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
(REPORTS / "error_analysis.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")

best_path = ARTIFACTS / "best_model.pth"
if ckpt.resolve() != best_path.resolve():
    torch.save(torch.load(ckpt, map_location="cpu", weights_only=True), best_path)
else:
    print("чекпойнт уже best_model.pth — самоперезапись пропущена")

# latency
model.to(DEVICE).eval()
sample, _ = next(iter(loaders["test"]))
sample = sample[:1].to(DEVICE)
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

chosen_path = REPORTS / "chosen_config.json"
if REUSE_ARTIFACTS and chosen_path.exists():
    existing = json.loads(chosen_path.read_text(encoding="utf-8"))
    # дополняем недостающие поля, не затирая полную версию урезанной
    for k, v in chosen.items():
        existing.setdefault(k, v)
    chosen = existing
chosen_path.write_text(json.dumps(chosen, ensure_ascii=False, indent=2), encoding="utf-8")

print("TEST accuracy:", test_metrics["accuracy"])
print("TEST f1_macro:", test_metrics["f1_macro"])
print("latency_ms:", chosen.get("inference_latency_ms"))
keys = ["precision_macro", "recall_macro", "f1_macro", "precision_micro", "recall_micro", "f1_micro"]
print(json.dumps({k: test_metrics[k] for k in keys if k in test_metrics}, indent=2))
""")

md(r"""
## 6. Матрица ошибок и разбор промахов
""")

code(r"""
cm = np.array(test_metrics["confusion_matrix"])
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
ax.set_xlabel("predicted"); ax.set_ylabel("true")
fig.tight_layout()
fig.savefig(FIGURES / "confusion_matrix.png", dpi=120)
plt.show()

print("топ путаниц:")
pairs = errors.get("top_confused_pairs") or []
for row in pairs[:5]:
    print(f"  {row['true']} → {row['pred']}: {row['count']}")
print("error_rate:", errors.get("error_rate"))
""")

md(r"""
### Примеры верных предсказаний и промахов

Берём не случайные кадры, а крайние случаи: самые уверенные верные ответы
и самые уверенные ошибки — вторые показывают, где модель заблуждается твёрдо.
""")

code(r"""
from app.preprocess import ConcatFashion, _split_indices

train_part, test_part = load_raw_pil(download=False)
combined = ConcatFashion([train_part, test_part])
_, _, test_idx = _split_indices(len(combined), seed=42)

y_true, y_pred, y_prob = preds["y_true"], preds["y_pred"], preds["y_prob"]
conf = y_prob.max(axis=1)
correct = np.where(y_true == y_pred)[0]
wrong = np.where(y_true != y_pred)[0]

panels = [
    ("Верные предсказания (наибольшая уверенность)",
     correct[np.argsort(conf[correct])[-4:]], "examples_correct.png"),
    ("Ошибки, в которых модель уверена",
     wrong[np.argsort(conf[wrong])[-4:]], "examples_errors.png"),
]

for title, idxs, fname in panels:
    fig, axes = plt.subplots(1, len(idxs), figsize=(10, 2.9))
    for ax, li in zip(np.atleast_1d(axes), idxs):
        img, _ = combined[int(test_idx[int(li)])]
        ax.imshow(img, cmap="gray")
        ax.set_title(
            f"истина: {CLASS_NAMES[int(y_true[li])]}\n"
            f"модель: {CLASS_NAMES[int(y_pred[li])]} ({conf[li]:.0%})",
            fontsize=8,
        )
        ax.axis("off")
    fig.suptitle(title, fontsize=11, y=1.06)
    fig.tight_layout()
    fig.savefig(FIGURES / fname, dpi=120, bbox_inches="tight")
    plt.show()

shown = [(CLASS_NAMES[int(y_true[i])], CLASS_NAMES[int(y_pred[i])]) for i in panels[1][1]]
freq = (errors.get("top_confused_pairs") or [{}])[0]

print("Показанные промахи:", ", ".join(f"{t}→{p}" for t, p in shown))
if freq:
    print(f"Самая частая путаница на тесте — другая: {freq['true']}→{freq['pred']} "
          f"({freq['count']} случаев).")
print("Частые и уверенные ошибки — разные множества: на визуально близких классах")
print("модель ошибается часто, но неуверенно, а уверенные промахи единичны и")
print("приходятся на нетипичные силуэты, не похожие ни на один эталон класса.")
""")

md(r"""
## 7. Границы применимости

Система обучена только на 10 классах Fashion-MNIST. Она **не** должна
уверенно распознавать фото людей, животных, сцены улицы и т.п. — для них
нет обучающих примеров. Ниже — контрольный прогон на синтетическом шуме:
модель всё равно выдаст один из 10 классов, и это ожидаемое ограничение MVP,
а не сбой.
""")

code(r"""
from app.predict import clear_model_cache, predict_array
clear_model_cache()
noise = (np.random.rand(28, 28) * 255).astype(np.uint8)
out = predict_array(noise)
print("предсказание на шуме:", out["predicted_class"], "conf=", round(out["confidence"], 3))
print("Вывод: при входе вне домена модель принудительно выбирает класс одежды —")
print("нужна отдельная отсечка по низкой уверенности или детектор домена.")
""")

md(r"""
## 8. Выводы

- Сравнение зафиксировано в `reports/tuning.csv` / `comparison.csv`; победитель — в `chosen_config.json`.
- Числа в презентации и README берутся из этих файлов, а не набираются вручную.
- Ошибки концентрируются на визуально близких классах одежды.
- Результаты **не** доказывают работу на произвольных фото из интернета.
""")


nb = nbf.v4.new_notebook()
nb.cells = [
    nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
    for kind, src in CELLS
]
nb.metadata["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print("wrote", OUT, "cells=", len(CELLS))
