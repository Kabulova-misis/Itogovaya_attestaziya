"""Исполнение исследовательского ноутбука с сохранением результатов.

Почему не просто `jupyter nbconvert --execute --inplace`. Прогон занимает
десятки минут: тяжёлый прогон исследовательской части.
При ошибке в любой ячейке nbconvert с ключом --inplace не записывает НИЧЕГО —
теряются и выводы уже отработавших разделов, и вместе с ними всё время прогона.
Разбираться потом не с чем: на диске лежит ноутбук без единого вывода.

Здесь ноутбук исполняется с allow_errors, результат сохраняется в любом случае,
а список упавших ячеек печатается отдельно. Код возврата ненулевой, если
ошибки были, — чтобы вызывающий скрипт это заметил.

Запуск:
    python scripts/run_notebook.py
    python scripts/run_notebook.py --timeout 3600
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
NOTEBOOK = BASE_DIR / "notebooks" / "01_research.ipynb"   # путь по умолчанию

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Исполнить ноутбук и сохранить выводы")
    parser.add_argument("--timeout", type=int, default=7200, help="лимит на ячейку, секунд")
    parser.add_argument("--notebook", default=str(NOTEBOOK), help="путь к ноутбуку")
    parser.add_argument("--no-backup", action="store_true", help="не делать резервную копию")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    path = Path(args.notebook)
    if not path.exists():
        print(f"Ноутбук не найден: {path}", file=sys.stderr)
        return 1

    import nbformat
    from nbclient import NotebookClient

    if not args.no_backup:
        backup = path.with_suffix(".ipynb.bak")
        shutil.copy2(path, backup)
        print(f"Резервная копия: {backup.name}")

    notebook = nbformat.read(path, as_version=4)
    n_code = sum(1 for c in notebook.cells if c.cell_type == "code")
    print(f"Ячеек: {len(notebook.cells)} (код {n_code})")
    print(f"Лимит на ячейку: {args.timeout} с")
    print("Исполняю… это может занять десятки минут.")
    print()

    client = NotebookClient(
        notebook,
        timeout=args.timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(path.parent)}},
        # Ошибка в ячейке не должна обесценивать весь прогон: исполняем
        # до конца, сохраняем что получилось, о падениях сообщаем отдельно.
        allow_errors=True,
    )

    start = time.perf_counter()
    try:
        client.execute()
    except Exception as exc:
        print(f"Исполнение прервано: {type(exc).__name__}: {exc}")
    elapsed = time.perf_counter() - start

    # Сохраняем в любом случае — ради выводов уже отработавших ячеек.
    nbformat.write(notebook, path)
    executed = sum(1 for c in notebook.cells if c.cell_type == "code" and c.get("outputs"))
    print(f"\nПрогон занял {elapsed / 60:.1f} мин")
    print(f"Ячеек с выводом: {executed} из {n_code}")
    print(f"Ноутбук сохранён: {path}")

    errors = []
    for i, cell in enumerate(notebook.cells):
        if cell.cell_type != "code":
            continue
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                errors.append((i, out.get("ename"), out.get("evalue")))

    if errors:
        print(f"\nОШИБОК В ЯЧЕЙКАХ: {len(errors)}")
        for i, ename, evalue in errors:
            print(f"  ячейка {i}: {ename}: {str(evalue)[:180]}")
        return 1

    print("\nВСЕ ЯЧЕЙКИ ИСПОЛНИЛИСЬ БЕЗ ОШИБОК")
    for name in ("chosen_config.json", "comparison.csv", "test_metrics.json", "error_analysis.json"):
        target = BASE_DIR / "reports" / name
        print(f"  {name}: {'есть' if target.exists() else 'НЕТ'}")
    figures = sorted((BASE_DIR / "figures").glob("*.png"))
    print(f"  графиков: {len(figures)} — {', '.join(f.stem for f in figures)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
