"""Сборка Colab-версии из исполненного ноутбука."""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent.parent
SOURCE = BASE_DIR / "notebooks" / "01_research.ipynb"
OUT = BASE_DIR / "notebooks" / "01_research_colab.ipynb"

REPO_URL = "https://github.com/ikoro/fashion-mnist-cv"
CLONE_DIR = "/content/fashion-mnist-cv"

# Colab уже содержит torch/torchvision — не ставим их повторно
PACKAGES = [
    "scikit-learn",
    "seaborn",
    "pandas",
    "matplotlib>=3.8",
]

INTRO = f"""
## Как запустить этот ноутбук в облаке

1. `Файл → Сохранить копию на Диске`.
2. `Среда выполнения → Сменить среду выполнения → T4 GPU` (желательно).
3. `Среда выполнения → Выполнить все`.

Ячейка ниже клонирует репозиторий и ставит недостающие пакеты.
Выводы уже сохранены — ноутбук можно читать без запуска.

Репозиторий: {REPO_URL}
"""

SETUP = f'''
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

IN_COLAB = importlib.util.find_spec("google.colab") is not None
REPO_URL = "{REPO_URL}.git"
REPO_DIR = Path("{CLONE_DIR}")

if IN_COLAB:
    if not REPO_DIR.exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)], check=True)
    os.chdir(REPO_DIR)
    packages = {PACKAGES!r}
    if packages:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *packages], check=True)
    print("репозиторий:", Path.cwd())

try:
    import torch
    device = "GPU (" + torch.cuda.get_device_name(0) + ")" if torch.cuda.is_available() else "CPU"
except Exception:
    device = "CPU"
print("считать будем на:", device)
'''


def main() -> int:
    if not SOURCE.exists():
        print(f"нет исходного ноутбука: {SOURCE}", file=sys.stderr)
        return 1
    nb = nbf.read(SOURCE, as_version=4)
    executed = sum(1 for c in nb.cells if c.cell_type == "code" and c.get("outputs"))
    if executed == 0:
        print("ВНИМАНИЕ: нет выводов — сначала scripts/run_notebook.py")
    intro = nbf.v4.new_markdown_cell(INTRO.strip("\n"))
    setup = nbf.v4.new_code_cell(SETUP.strip("\n"))
    nb.cells = [nb.cells[0], intro, setup] + list(nb.cells[1:])
    nb.metadata["accelerator"] = "GPU"
    nb.metadata["colab"] = {"provenance": [], "toc_visible": True}
    nbf.write(nb, OUT)
    print(f"собрано: {OUT} (ячеек {len(nb.cells)}, с выводами {executed})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
