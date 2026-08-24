"""Проверка целостности данных: хеши, манифест, лишние файлы."""

from __future__ import annotations

import csv
import hashlib
import re
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = Path(__file__).resolve().parent.parent
MANIFEST = BASE / "data" / "manifest.csv"
DATA = BASE / "data"

EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
PHONE_RE = re.compile(r"(?<!\d)(?:\+7|8)\s?\(?\d{3}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    errors = 0
    if not MANIFEST.exists():
        print("FAIL: нет data/manifest.csv — сначала scripts/train_all.py")
        return 1

    with MANIFEST.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    print(f"манифест: {len(rows)} записей")
    missing_dataset = 0
    for row in rows:
        path = DATA / row["path"]
        if not path.exists():
            # Fashion-MNIST качается при первом запуске — не считаем это поломкой клона
            if "fashion_mnist" in row["path"].replace("\\", "/") or row["path"].startswith("FashionMNIST"):
                missing_dataset += 1
                continue
            print(f"FAIL missing: {row['path']}")
            errors += 1
            continue
        digest = sha256(path)
        if digest != row["sha256"]:
            print(f"FAIL hash: {row['path']}")
            errors += 1
        size = path.stat().st_size
        if int(row["bytes"]) != size:
            print(f"FAIL size: {row['path']} ({size} != {row['bytes']})")
            errors += 1

    if missing_dataset:
        print(
            f"пропущено {missing_dataset} файлов датасета — не скачаны "
            f"(появятся после первого запуска обучения или сервиса)"
        )

    # поиск личного в текстовых артефактах
    for path in [BASE / "README.md", * (BASE / "reports").rglob("*")]:
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".md", ".txt", ".json", ".csv", ".py", ".html"}:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if EMAIL_RE.search(text) or PHONE_RE.search(text):
            print(f"WARN personal-looking pattern: {path.relative_to(BASE)}")

    if errors:
        print(f"ИТОГО ошибок: {errors}")
        return 1
    print("OK: манифест и хеши сходятся")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
