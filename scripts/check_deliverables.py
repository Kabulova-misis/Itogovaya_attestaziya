"""Проверка готовности сдачи — реальными запросами и числами из задания."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = Path(__file__).resolve().parent.parent

AUTHOR_PLACEHOLDERS = {"", "студент", "student", "автор", "фио", "pptxgenjs"}
SLIDES_MIN, SLIDES_MAX = 10, 12

_results: list[tuple[bool, str, str]] = []


def check(ok: bool, what: str, detail: str = "") -> None:
    _results.append((bool(ok), what, detail))


def _first_existing(*paths: Path) -> Path | None:
    for p in paths:
        if p.exists():
            return p
    return None


def check_data() -> None:
    man = BASE / "data" / "manifest.csv"
    if not man.exists():
        check(False, "манифест данных", "нет файла")
        return
    rows = list(csv.DictReader(man.open(encoding="utf-8")))
    check(len(rows) >= 4, "файлы датасета в манифесте", f"{len(rows)}")
    formats = {r.get("format", "") for r in rows}
    check(len(formats) >= 1, "форматы данных", ", ".join(sorted(formats)))


def check_research() -> None:
    nb = _first_existing(
        BASE / "notebooks" / "01_research.ipynb",
        BASE / "notebooks" / "01_research.ipynb",
    )
    if nb is None:
        check(False, "ноутбук", "нет 01_research.ipynb")
    else:
        data = json.loads(nb.read_text(encoding="utf-8"))
        code = [c for c in data["cells"] if c.get("cell_type") == "code"]
        with_out = [c for c in code if c.get("outputs")]
        check(
            len(with_out) == len(code) and len(code) > 0,
            "ноутбук исполнен",
            f"{len(with_out)}/{len(code)}",
        )

    reports = BASE / "reports"
    for label, names in [
        ("chosen_config.json", ("chosen_config.json", "chosen_config.json")),
        ("test_metrics.json", ("test_metrics.json", "test_metrics.json")),
        ("comparison.csv", ("comparison.csv", "comparison.csv")),
        ("error_analysis.json", ("error_analysis.json", "error_analysis.json")),
        ("tuning.csv", ("tuning.csv", "tuning.csv")),
    ]:
        ok = any((reports / n).exists() for n in names)
        check(ok, label, "")

    model = _first_existing(
        BASE / "artifacts" / "best_model.pth",
        BASE / "artifacts" / "best_model.pth",
    )
    check(model is not None, "лучшая модель .pth", "")

    figs_dir = BASE / "figures" if (BASE / "figures").exists() else BASE / "figures"
    figs = list(figs_dir.glob("*.png")) if figs_dir.exists() else []
    check(len(figs) >= 5, "графики", f"{len(figs)} png")
    for name in ("examples_correct.png", "examples_errors.png"):
        check((BASE / "figures" / name).exists(), f"примеры предсказаний: {name}", "")


def check_service() -> None:
    from fastapi.testclient import TestClient

    from app.main import app

    client = TestClient(app, raise_server_exceptions=False)
    sample = _first_existing(
        BASE / "data" / "samples" / "class_8_Bag.png",
        BASE / "data" / "samples" / "class_8_Bag.png",
    )

    resp = client.get("/")
    check(resp.status_code == 200, "GET / отвечает", f"{resp.status_code}")
    check("Распознавание" in resp.text, "главная страница рендерится", "")

    resp = client.get("/model/info")
    check(resp.status_code == 200, "GET /model/info отвечает", f"{resp.status_code}")

    if sample is not None:
        resp = client.post(
            "/predict",
            files={"file": (sample.name, sample.read_bytes(), "image/png")},
        )
        ok = resp.status_code == 200 and len(resp.json().get("probabilities", {})) == 10
        check(ok, "POST /predict возвращает 10 вероятностей", f"{resp.status_code}")

        files = [("files", (sample.name, sample.read_bytes(), "image/png"))]
        resp = client.post("/predict/batch", files=files)
        check(resp.status_code == 200, "POST /predict/batch отвечает", f"{resp.status_code}")

    resp = client.post("/predict", files={"file": ("x.txt", b"x", "text/plain")})
    check(resp.status_code == 400, "невалидный формат отклоняется", f"{resp.status_code}")

    chosen = _first_existing(
        BASE / "reports" / "chosen_config.json",
        BASE / "reports" / "chosen_config.json",
    )
    if chosen is not None:
        cfg = json.loads(chosen.read_text(encoding="utf-8"))
        from app.config import load_chosen

        live = load_chosen()
        check(
            live["architecture"] == cfg["architecture"],
            "конфиг сервиса = исследование",
            f"{live['architecture']} vs {cfg['architecture']}",
        )


def check_presentation() -> None:
    pptx = _first_existing(BASE / "presentation.pptx", BASE / "presentation.pptx")
    if pptx is None:
        check(False, "презентация", "нет presentation.pptx")
        return
    from pptx import Presentation

    prs = Presentation(str(pptx))
    n = len(prs.slides)
    check(SLIDES_MIN <= n <= SLIDES_MAX, "число слайдов", f"{n}")
    with_notes = 0
    for slide in prs.slides:
        notes = slide.notes_slide.notes_text_frame.text.strip() if slide.has_notes_slide else ""
        if notes:
            with_notes += 1
    check(with_notes == n, "заметки докладчика", f"{with_notes}/{n}")
    author = (prs.core_properties.author or "").strip()
    check(
        author.lower() not in AUTHOR_PLACEHOLDERS,
        "ФИО автора в свойствах",
        author or "пусто",
    )
    check(
        (prs.core_properties.comments or "") == "",
        "свойства без служебных пометок",
        prs.core_properties.comments or "чисто",
    )

    W, H = prs.slide_width, prs.slide_height
    overflow = [
        (i + 1, sh.name)
        for i, s in enumerate(prs.slides)
        for sh in s.shapes
        if sh.top is not None and (sh.top + sh.height > H + 2000 or sh.left + sh.width > W + 2000)
    ]
    check(
        not overflow,
        "фигуры в пределах слайда",
        "; ".join(f"с.{i} {n}" for i, n in overflow[:5]) or "ок",
    )

    w_in = prs.slide_width / 914400
    h_in = prs.slide_height / 914400
    check(
        abs(w_in - 20.0) < 0.05 and abs(h_in - 11.25) < 0.05,
        "размер холста шаблона 20×11.25",
        f"{w_in:.2f}×{h_in:.2f}",
    )


def check_presentation_layout() -> None:
    """Текст должен помещаться в рамку, картинка — не уходить под текст."""
    from pptx import Presentation
    from pptx.util import Inches

    sys.path.insert(0, str(BASE))
    from scripts.build_presentation import estimate_lines

    pptx = BASE / "presentation.pptx"
    if not pptx.exists():
        check(False, "текст помещается в рамки", "нет presentation.pptx")
        check(False, "картинки не под текстом", "нет presentation.pptx")
        check(False, "у всего текста задан кегль", "нет presentation.pptx")
        check(False, "текстовые рамки не пересекаются", "нет presentation.pptx")
        check(False, "пример JSON на слайде валиден", "нет presentation.pptx")
        check(False, "картинки колоды актуальны", "нет presentation.pptx")
        return

    prs = Presentation(str(pptx))

    overflow = []
    for i, slide in enumerate(prs.slides, 1):
        for sh in slide.shapes:
            if not sh.has_text_frame or not sh.text_frame.text.strip():
                continue
            text = sh.text_frame.text.strip()
            # Номера слайдов / шагов демо — хром шаблона; оценщик с leading 1.22
            # даёт ложные срабатывания на 14pt в рамке 0.19″.
            if text.isdigit() and len(text) <= 2:
                continue
            pts = [
                r.font.size.pt
                for p in sh.text_frame.paragraphs
                for r in p.runs
                if r.font.size
            ]
            if not pts:
                continue
            pt = max(pts)
            need = estimate_lines(sh.text_frame, pt, sh.width / 914400) * pt * 1.22 / 72
            if need > (sh.height / 914400) * 1.05:
                overflow.append(f"с.{i} {sh.name}")
    check(not overflow, "текст помещается в рамки", "; ".join(overflow) or "ок")

    covered = []
    for i, slide in enumerate(prs.slides, 1):
        shapes = list(slide.shapes)
        for pi, pic in enumerate(shapes):
            if pic.shape_type != 13 or not pic.name.startswith("Picture"):
                continue
            for ti, sh in enumerate(shapes):
                if ti <= pi or not sh.has_text_frame or not sh.text_frame.text.strip():
                    continue
                dx = min(pic.left + pic.width, sh.left + sh.width) - max(pic.left, sh.left)
                dy = min(pic.top + pic.height, sh.top + sh.height) - max(pic.top, sh.top)
                if dx > Inches(0.3) and dy > Inches(0.3):
                    covered.append(f"с.{i} {pic.name}")
    check(not covered, "картинки не под текстом", "; ".join(sorted(set(covered))) or "ок")

    # фигуры без явного кегля проверить нечем — это дыра, а не «всё хорошо»
    unsized = [
        f"с.{i} {sh.name}"
        for i, s in enumerate(prs.slides, 1)
        for sh in s.shapes
        if sh.has_text_frame
        and sh.text_frame.text.strip()
        and not [r for par in sh.text_frame.paragraphs for r in par.runs if r.font.size]
    ]
    check(not unsized, "у всего текста задан кегль", "; ".join(unsized) or "ок")

    # пересечения текстовых рамок между собой
    collisions = []
    for i, slide in enumerate(prs.slides, 1):
        texts = [sh for sh in slide.shapes if sh.has_text_frame and sh.text_frame.text.strip()]
        for a in range(len(texts)):
            for b in range(a + 1, len(texts)):
                A, B = texts[a], texts[b]
                dx = min(A.left + A.width, B.left + B.width) - max(A.left, B.left)
                dy = min(A.top + A.height, B.top + B.height) - max(A.top, B.top)
                if dx > Inches(0.3) and dy > Inches(0.3):
                    collisions.append(f"с.{i} {A.name}↔{B.name}")
    check(not collisions, "текстовые рамки не пересекаются", "; ".join(collisions) or "ок")

    ok, detail = True, "ок"
    for sh in prs.slides[7].shapes:
        if sh.has_text_frame and "predicted_class" in sh.text_frame.text:
            body = sh.text_frame.text
            body = body[body.index("{") :].replace("\v", " ")
            try:
                json.loads(body)
            except Exception as exc:
                ok, detail = False, str(exc)[:60]
            break
    else:
        ok, detail = False, "нет predicted_class на слайде 8"
    check(ok, "пример JSON на слайде валиден", detail)

    import hashlib

    on_disk = {
        hashlib.md5(f.read_bytes()).hexdigest() for f in (BASE / "figures").glob("*.png")
    }
    stale = [
        f"с.{i} {sh.name}"
        for i, s in enumerate(prs.slides, 1)
        for sh in s.shapes
        if sh.shape_type == 13
        and sh.name.startswith("Picture")
        and hashlib.md5(sh.image.blob).hexdigest() not in on_disk
    ]
    check(not stale, "картинки колоды актуальны", "; ".join(stale) or "ок")


def check_screenshots_fresh() -> None:
    model = BASE / "artifacts" / "best_model.pth"
    shots = [BASE / "figures" / n for n in ("ui_main.png", "ui_result.png", "ui_docs.png")]
    missing = [s.name for s in shots if not s.exists()]
    check(not missing, "скриншоты интерфейса", ", ".join(missing) or "все три на месте")
    if model.exists():
        stale = [
            s.name
            for s in shots
            if s.exists() and s.stat().st_mtime < model.stat().st_mtime
        ]
        check(not stale, "скриншоты новее модели", ", ".join(stale) or "ок")


def check_placeholders() -> None:
    bad = []
    for path in [
        BASE / "README.md",
        *(BASE / "notebooks").glob("*.ipynb"),
        *(BASE / "scripts").glob("*.py"),
    ]:
        if not path.exists() or path.name == "check_deliverables.py":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "USER/REPO" in text or "ВАШ_ЛОГИН" in text:
            bad.append(path.name)
    check(not bad, "нет заглушек USER/REPO", ", ".join(bad) or "чисто")


def check_readme() -> None:
    readme = BASE / "README.md"
    check(readme.exists(), "README.md", "")
    if readme.exists():
        text = readme.read_text(encoding="utf-8")
        check("uvicorn" in text.lower() or "fastapi" in text.lower(), "README: запуск", "")
        check("requirements-dev" in text or "requirements-dev.txt" in text,
              "README: requirements-dev", "упомянуть pip install -r requirements-dev.txt")


def main() -> int:
    check_data()
    check_research()
    check_service()
    check_presentation()
    check_presentation_layout()
    check_screenshots_fresh()
    check_placeholders()
    check_readme()
    failed = 0
    for ok, what, detail in _results:
        mark = "OK" if ok else "FAIL"
        print(f"[{mark}] {what}" + (f" — {detail}" if detail else ""))
        if not ok:
            failed += 1
    print(f"\nитог: {len(_results) - failed}/{len(_results)} ок")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.path.insert(0, str(BASE))
    raise SystemExit(main())
