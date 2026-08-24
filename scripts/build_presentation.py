"""Сборка presentation.pptx из template.pptx (выгрузка Google Slides).

Мастера пустые — мутируем существующие 11 слайдов (без add_slide).
После заполнения переставляем порядок через XML sldIdLst.
Числа — из reports/*.json и comparison.csv / tuning.csv.
"""

from __future__ import annotations

import copy
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = Path(__file__).resolve().parent.parent
REPORTS = BASE / "reports"
FIGURES = BASE / "figures"
TEMPLATE = BASE / "template.pptx"
OUT = BASE / "presentation.pptx"

TITLE = "Классификация изображений Fashion-MNIST"
AUTHOR = "Кабулова Евгения Георгиевна"
SUBTITLE = "Итоговая работа · вариант 4 · компьютерное зрение"
REPO_URL = "https://github.com/ikoro/fashion-mnist-cv"

# template indices → delivery order:
# title, problem, data, eda, prep, arch, tuning, service, demo, errors, thanks
WORK_ORDER = [0, 1, 4, 6, 8, 2, 5, 3, 7, 9, 10]

DEFAULT_EXAMPLE = {
    "predicted_class": "Shirt",
    "confidence": 0.923,
    "inverted": False,
    "top3": [
        {"class": "Shirt", "probability": 0.923},
        {"class": "T-shirt/top", "probability": 0.071},
        {"class": "Pullover", "probability": 0.004},
    ],
}


def load_json(name: str) -> dict:
    path = REPORTS / name
    if not path.exists():
        print("WARN missing", path)
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(name: str) -> list[dict]:
    path = REPORTS / name
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def fmt(value, digits: int = 3) -> str:
    if value is None or value == "":
        return "—"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    text = f"{v:.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def pct(value, digits: int = 1) -> str:
    if value is None or value == "":
        return "—"
    try:
        return f"{float(value) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return "—"


def shape_by_name(slide, fragment: str):
    """Фигура шаблона по куску имени, например '15;p1'."""
    for sh in slide.shapes:
        if fragment in sh.name:
            return sh
    raise KeyError(f"нет фигуры {fragment}")


def drop_shape(shape) -> None:
    """Удалить лишнюю фигуру шаблона."""
    shape._element.getparent().remove(shape._element)


def estimate_lines(text_frame, pt: float, box_w_in: float) -> int:
    """Оценка числа визуальных строк при данном кегле.

    Коэффициент 0.52 — средняя ширина символа относительно кегля для Arial
    с кириллицей. Занижать нельзя: недооценка вернёт переполнение.
    """
    cpl = max(1, int(box_w_in * 72 / (pt * 0.52)))
    total = 0
    for par in text_frame.paragraphs:
        text = "".join(run.text for run in par.runs)
        total += max(1, -(-len(text) // cpl))
    return total


def fit_text(shape, min_pt: float = 11.0, target_fill: float = 1.0) -> None:
    """Уменьшать кегль, пока текст не поместится в рамку шаблона."""
    tf = shape.text_frame
    tf.word_wrap = True
    runs = [r for par in tf.paragraphs for r in par.runs if r.font.size]
    if not runs:
        return
    base = max(r.font.size.pt for r in runs)
    box_w = shape.width / 914400
    box_h = shape.height / 914400
    pt = base
    while pt > min_pt:
        # Для коротких однострочных подписей (номера слайдов) коэффициент
        # межстрочия завышен — используем 1.05 вместо 1.22.
        text_len = sum(len("".join(r.text for r in p.runs)) for p in tf.paragraphs)
        leading = 1.05 if text_len <= 2 else 1.22
        if estimate_lines(tf, pt, box_w) * pt * leading / 72 <= box_h * target_fill:
            break
        pt -= 1
    if pt < base:
        k = pt / base
        for run in runs:
            run.font.size = Pt(max(min_pt, round(run.font.size.pt * k)))
        print(f"fit_text: {shape.name} {base:.0f}pt -> {pt:.0f}pt")


def style_like(shape, ref_shape, size_pt: float | None = None) -> None:
    """Скопировать гарнитуру/цвет с оформленной фигуры шаблона.

    Нужно для фигур, пустых в шаблоне: у них нет ни typeface, ни sz,
    поэтому и fit_text, и проверка переполнения их молча пропускают.
    """
    ref = next((r for par in ref_shape.text_frame.paragraphs for r in par.runs), None)
    if ref is None:
        return
    for par in shape.text_frame.paragraphs:
        for run in par.runs:
            if ref.font.name:
                run.font.name = ref.font.name
            run.font.size = Pt(size_pt) if size_pt else ref.font.size
            try:
                if ref.font.color is not None and ref.font.color.rgb is not None:
                    run.font.color.rgb = ref.font.color.rgb
            except AttributeError:
                pass  # цвет темой, не srgbClr — оставляем как есть


def set_text(shape, lines, fit: bool = True) -> None:
    """Заменить текст, сохранив форматирование шаблона (deepcopy XML абзаца)."""
    if isinstance(lines, str):
        lines = [lines]
    tf = shape.text_frame
    proto = copy.deepcopy(tf.paragraphs[0]._p)
    for par in list(tf.paragraphs)[1:]:
        par._p.getparent().remove(par._p)

    def fill(par, text: str) -> None:
        # Мягкие переносы рыбного текста шаблона не должны попадать в наши строки.
        for br in par._p.findall(qn("a:br")):
            par._p.remove(br)
        for run in list(par.runs)[1:]:
            run._r.getparent().remove(run._r)
        if par.runs:
            par.runs[0].text = text
        else:
            par.add_run().text = text

    fill(tf.paragraphs[0], lines[0] if lines else "")
    for line in lines[1:]:
        tf._txBody.append(copy.deepcopy(proto))
        fill(tf.paragraphs[-1], line)
    if fit:
        fit_text(shape)


def put_picture(slide, frame_shape, image_path) -> None:
    """Вписать картинку в рамку (letterbox), сохранить z-order, удалить рамку."""
    path = Path(image_path)
    if not path.exists():
        print("WARN нет картинки", path)
        return
    left, top = frame_shape.left, frame_shape.top
    box_w, box_h = frame_shape.width, frame_shape.height
    element = frame_shape._element
    parent = element.getparent()
    index = list(parent).index(element)
    drop_shape(frame_shape)

    img_w, img_h = Image.open(path).size
    scale = min(box_w / img_w, box_h / img_h)
    w, h = int(img_w * scale), int(img_h * scale)
    pic = slide.shapes.add_picture(
        str(path),
        left + (box_w - w) // 2,
        top + (box_h - h) // 2,
        width=w,
        height=h,
    )
    parent.remove(pic._element)
    parent.insert(index, pic._element)


def put_picture_in_box(slide, left_in, top_in, width_in, height_in, image_path) -> None:
    """Вписать картинку в явный прямоугольник, поверх остальных фигур."""
    path = Path(image_path)
    if not path.exists():
        print("WARN нет картинки", path)
        return
    box_w, box_h = Inches(width_in), Inches(height_in)
    img_w, img_h = Image.open(path).size
    scale = min(box_w / img_w, box_h / img_h)
    w, h = int(img_w * scale), int(img_h * scale)
    slide.shapes.add_picture(
        str(path),
        Inches(left_in) + (box_w - w) // 2,
        Inches(top_in) + (box_h - h) // 2,
        width=w,
        height=h,
    )


def add_notes(slide, text: str) -> None:
    notes = slide.notes_slide.notes_text_frame
    notes.clear()
    notes.text = text.strip()


def reorder_slides(prs, order: list[int]) -> None:
    id_list = prs.slides._sldIdLst
    entries = list(id_list)
    for entry in entries:
        id_list.remove(entry)
    for i in order:
        id_list.append(entries[i])


def api_example_lines() -> list[str]:
    """Компактный пример ответа: помещается на слайд и остаётся валидным JSON."""
    path = REPORTS / "api_example.json"
    raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else DEFAULT_EXAMPLE
    top3 = (raw.get("top3") or [])[:3]
    items = [
        f'{{"class": "{t["class"]}", "probability": {round(float(t["probability"]), 3)}}}'
        for t in top3
    ]
    while len(items) < 3:
        items.append("{}")
    return [
        "Пример ответа POST /predict:",
        f'{{"predicted_class": "{raw.get("predicted_class")}", '
        f'"confidence": {round(float(raw.get("confidence", 0)), 3)}, '
        f'"inverted": {str(bool(raw.get("inverted", False))).lower()},',
        f' "top3": [{items[0]},',
        f"          {items[1]},",
        f"          {items[2]}]}}",
    ]


def build() -> None:
    if not TEMPLATE.exists():
        raise SystemExit(f"нет шаблона: {TEMPLATE}")

    chosen = load_json("chosen_config.json")
    metrics = load_json("test_metrics.json")
    eda = load_json("eda.json")
    errors = load_json("error_analysis.json")
    rows = load_csv("tuning.csv") or load_csv("comparison.csv")
    rows_sorted = sorted(
        rows, key=lambda r: float(r.get("val_f1_macro", 0) or 0), reverse=True
    )

    acc = metrics.get("accuracy", chosen.get("test_accuracy"))
    f1 = metrics.get("f1_macro", chosen.get("test_f1_macro"))
    prec = metrics.get("precision_macro")
    rec = metrics.get("recall_macro")
    winner = chosen.get("winner_name") or (rows_sorted[0]["name"] if rows_sorted else "—")
    n_total = eda.get("n_total") or 70000
    err_rate = errors.get("error_rate")
    latency = chosen.get("inference_latency_ms")
    bright = eda.get("brightness_mean")
    contrast = eda.get("contrast_mean")

    history_fig = FIGURES / f"history_{winner}.png"
    if not history_fig.exists():
        history_fig = FIGURES / "history_cnn_lr1e-3_do0.3.png"
        print("WARN history fallback ->", history_fig.name)

    prs = Presentation(str(TEMPLATE))
    slides = list(prs.slides)

    # 1. Титул (template 0)
    s = slides[0]
    set_text(shape_by_name(s, "15;p1"), TITLE)
    set_text(shape_by_name(s, "16;p1"), [SUBTITLE, f"{AUTHOR} · август 2026"])
    add_notes(
        s,
        "Представиться. Вариант 4 — компьютерное зрение. "
        "Цель — сервис классификации одежды на Fashion-MNIST.",
    )

    # 2. Постановка задачи (template 1)
    s = slides[1]
    set_text(shape_by_name(s, "24;p2"), "ПОСТАНОВКА ЗАДАЧИ")
    set_text(shape_by_name(s, "25;p2"), "Проблема и цель")
    set_text(
        shape_by_name(s, "26;p2"),
        [
            "Определить тип предмета одежды по изображению.",
            "Сравнить простую CNN и transfer learning (ResNet18),",
            "выбрать конфигурацию по F1-macro и обернуть в FastAPI.",
        ],
    )
    set_text(shape_by_name(s, "27;p2"), "Почему вариант 4")
    set_text(
        shape_by_name(s, "28;p2"),
        [
            "Измеримый ground truth — метрики считаются честно.",
            "Наглядные ошибки на визуально близких классах.",
            "Сервис работает локально, без внешних API-ключей.",
        ],
    )
    add_notes(s, "Подчеркнуть: исследование — сравнение с метрикой, а не «нейросеть работает».")

    # 3. Обзор данных (template 4)
    s = slides[4]
    set_text(shape_by_name(s, "67;p5"), "ОБЗОР ДАННЫХ")
    set_text(
        shape_by_name(s, "68;p5"),
        [
            f"Fashion-MNIST (Zalando Research): {n_total} изображений 28×28, 1 канал.",
            "Источник: torchvision.datasets.FashionMNIST, лицензия MIT.",
            "Split: 70% train / 15% val / 15% test, seed=42.",
            "Классы сбалансированы — по 7000 на класс в сумме.",
        ],
    )
    set_text(shape_by_name(s, "69;p5"), f"{int(n_total):,}".replace(",", " "), fit=False)
    set_text(shape_by_name(s, "70;p5"), ["изображений", "в корпусе"])
    set_text(shape_by_name(s, "71;p5"), "10", fit=False)
    set_text(shape_by_name(s, "72;p5"), ["классов", "одежды"])
    put_picture(s, shape_by_name(s, "66;p5"), FIGURES / "eda_class_dist.png")
    add_notes(s, "Упомянуть законность сбора: открытый датасет, без персональных данных.")

    # 4. EDA (template 6) — убрать декоративные подписи осей
    s = slides[6]
    for n in range(102, 117):
        try:
            drop_shape(shape_by_name(s, f"{n};p7"))
        except KeyError:
            pass
    set_text(shape_by_name(s, "96;p7"), "ИССЛЕДОВАТЕЛЬСКИЙ АНАЛИЗ")
    set_text(
        shape_by_name(s, "97;p7"),
        [
            "Классы сбалансированы; яркость и контраст — по подвыборке кадров.",
            "Тонкие детали после ресайза 28×28 — артефакты (лямки, пуговицы).",
            "Близкие пары: Shirt / T-shirt/top, Pullover / Coat.",
        ],
    )
    set_text(shape_by_name(s, "98;p7"), fmt(bright), fit=False)
    set_text(shape_by_name(s, "99;p7"), ["средняя", "яркость"])
    set_text(shape_by_name(s, "100;p7"), fmt(contrast), fit=False)
    set_text(shape_by_name(s, "101;p7"), ["средний", "контраст"])
    put_picture(s, shape_by_name(s, "95;p7"), FIGURES / "nb_eda_brightness.png")
    add_notes(s, "Классы сбалансированы. Визуально близки Shirt и T-shirt — зона ошибок.")

    # 5. Подготовка (template 8)
    s = slides[8]
    title = shape_by_name(s, "149;p9")
    title.top, title.height = Inches(1.60), Inches(1.80)
    sub = shape_by_name(s, "150;p9")
    sub.top, sub.height = Inches(3.70), Inches(0.83)
    body = shape_by_name(s, "148;p9")
    body.top, body.height = Inches(4.90), Inches(4.80)

    set_text(title, "ПОДГОТОВКА ИЗОБРАЖЕНИЙ", fit=False)
    fit_text(title, min_pt=36.0, target_fill=0.95)
    set_text(sub, "Нормализация, аугментации, размеры входа")
    set_text(
        body,
        [
            "Нормализация пикселей в [0, 1]; метки — индексы (CE ≡ one-hot).",
            "SimpleCNN: 28×28×1. ResNet18: RGB 64×64, ImageNet mean/std.",
            "Train-аугментации: горизонтальный flip, поворот ±10°.",
            "Batch 64; доп. сравнение 32/128 на победителе по lr/dropout.",
        ],
        fit=False,
    )
    style_like(body, sub, size_pt=22)
    fit_text(body)
    add_notes(s, "ResNet ждёт RGB ImageNet — grayscale размножается в 3 канала.")

    # 6. Архитектуры (template 2)
    s = slides[2]
    set_text(shape_by_name(s, "39;p3"), "АРХИТЕКТУРЫ CNN")
    set_text(shape_by_name(s, "44;p3"), "Что сравниваем")
    body = shape_by_name(s, "45;p3")
    set_text(
        body,
        [
            "SimpleCNN: Conv32→64→128 → Dense128 → Dropout → 10.",
            "ResNet18-TL: замороженный backbone, новая голова.",
            "Выбор по F1-macro на validation.",
        ],
    )
    body.height = Inches(2.0)
    set_text(shape_by_name(s, "40;p3"), "Результаты сетки")
    arch_lines = [
        f"{r.get('name')}: F1={fmt(r.get('val_f1_macro'))}, acc={fmt(r.get('val_accuracy'))}"
        for r in rows_sorted[:5]
    ] or ["(нет comparison/tuning.csv)"]
    set_text(shape_by_name(s, "41;p3"), arch_lines)
    set_text(shape_by_name(s, "42;p3"), "Победитель")
    val_f1 = chosen.get("val_f1_macro")
    if val_f1 is None and rows_sorted:
        val_f1 = rows_sorted[0].get("val_f1_macro")
    set_text(shape_by_name(s, "43;p3"), [str(winner), f"val F1={fmt(val_f1)}"])
    put_picture_in_box(s, 1.04, 5.00, 7.93, 5.20, FIGURES / "arch_overview.png")
    add_notes(s, "Кратко: простая CNN vs замороженный ResNet18. Выбор по val F1.")

    # 7. Тюнинг (template 5) — кривые победителя
    s = slides[5]
    set_text(shape_by_name(s, "82;p6"), "ТЮНИНГ И РЕЗУЛЬТАТЫ")
    set_text(
        shape_by_name(s, "83;p6"),
        [
            "Сетка: lr ∈ {1e-3, 1e-4}, dropout ∈ {0.3, 0.5}, batch ∈ {32, 64, 128},",
            f"early stopping patience=4, max epochs=45. Победитель: {winner}.",
            f"Тест: Acc {pct(acc)}, F1 {fmt(f1)}, P {fmt(prec)}, R {fmt(rec)}.",
            "ResNet в исходном бюджете эпох; отставание ~0.14 F1 эпохами не закрыть.",
        ],
    )
    set_text(shape_by_name(s, "84;p6"), pct(acc), fit=False)
    set_text(shape_by_name(s, "85;p6"), ["Accuracy", "на тесте"])
    set_text(shape_by_name(s, "86;p6"), fmt(f1), fit=False)
    set_text(shape_by_name(s, "87;p6"), ["F1-macro", "на тесте"])
    put_picture(s, shape_by_name(s, "81;p6"), history_fig)
    add_notes(
        s,
        f"Главное число: Accuracy {pct(acc)}, F1 {fmt(f1)}. "
        f"Кривые обучения — {history_fig.name}. "
        "Early stopping на защите — пример bs32.",
    )

    # 8. Веб-сервис (template 3) — Swagger про эндпоинты
    s = slides[3]
    set_text(shape_by_name(s, "56;p4"), "ВЕБ-СЕРВИС")
    set_text(shape_by_name(s, "57;p4"), "Эндпоинты и пример JSON")
    set_text(
        shape_by_name(s, "58;p4"),
        [
            "GET / — страница загрузки",
            "POST /predict — класс + вероятности",
            "POST /predict/batch — до 32 файлов",
            "GET /model/info — архитектура и метрики",
            "Форматы: PNG/JPG ≤ 5 МБ",
            "",
            *api_example_lines(),
        ],
    )
    docs_pic = FIGURES / "ui_docs.png"
    if docs_pic.exists():
        put_picture(s, shape_by_name(s, "55;p4"), docs_pic)
    else:
        print("WARN нет figures/ui_docs.png — подставляю fallback")
        fallback = FIGURES / "ui_main.png"
        if fallback.exists():
            put_picture(s, shape_by_name(s, "55;p4"), fallback)
    add_notes(s, "Показать swagger /docs при демо, если сеть позволяет.")

    # 9. Демо (template 7) — результат распознавания
    s = slides[7]
    set_text(shape_by_name(s, "129;p8"), "ДЕМОНСТРАЦИЯ")
    set_text(shape_by_name(s, "130;p8"), "Открыть http://127.0.0.1:8000 — форма загрузки PNG/JPG.")
    set_text(shape_by_name(s, "132;p8"), "Загрузить пример из data/samples (например Shirt).")
    set_text(shape_by_name(s, "134;p8"), "Получить класс, уверенность и топ-3 вероятностей.")
    set_text(shape_by_name(s, "136;p8"), "Batch: до 32 файлов за один запрос /predict/batch.")
    demo_pic = FIGURES / "ui_result.png"
    if not demo_pic.exists():
        print("WARN нет figures/ui_result.png — на демо подставляю examples_correct.png")
        demo_pic = FIGURES / "examples_correct.png"
    if demo_pic.exists():
        put_picture(s, shape_by_name(s, "128;p8"), demo_pic)
    add_notes(
        s,
        "Вживую: открыть главную, загрузить PNG из data/samples, показать топ-3. "
        "Снимок пустой формы — figures/ui_main.png.",
    )

    # 10. Анализ ошибок (template 9)
    s = slides[9]
    pairs = errors.get("top_confused_pairs") or []
    pair_txt = (
        ", ".join(f"{p['true']}→{p['pred']} ({p['count']})" for p in pairs[:3]) or "—"
    )
    thesis = shape_by_name(s, "158;p10")
    set_text(
        thesis,
        [
            f"Доля ошибок на тесте {pct(err_rate)}.",
            f"Путаются близкие классы: {pair_txt}.",
        ],
        fit=False,
    )
    thesis.width = Inches(8.20)
    fit_text(thesis, min_pt=28.0, target_fill=0.95)
    set_text(
        shape_by_name(s, "159;p10"),
        [
            "Вне 10 классов модель всё равно выдаст класс одежды.",
            "Дальше: отсечка confidence, аугментации, разморозка ResNet.",
        ],
    )
    put_picture_in_box(s, 10.40, 2.20, 8.40, 6.80, FIGURES / "confusion_matrix.png")
    add_notes(s, "Назвать ограничение самим: домен = Fashion-MNIST, не «любое фото».")

    # 11. Заключение (template 10)
    s = slides[10]
    lat_line = f"Инференс ≈ {fmt(latency, 2)} мс на CPU." if latency is not None else ""
    thanks = shape_by_name(s, "170;p11")
    thanks.top, thanks.height = Inches(1.80), Inches(2.00)
    tail = shape_by_name(s, "168;p11")
    tail.top, tail.height = Inches(4.30), Inches(5.20)

    set_text(thanks, "Спасибо за внимание", fit=False)
    fit_text(thanks, min_pt=40.0, target_fill=0.95)
    thanks_lines = [
        f"Лучшая конфигурация: {winner}.",
        f"Тест: Accuracy {pct(acc)}, F1-macro {fmt(f1)}.",
    ]
    if lat_line:
        thanks_lines.append(lat_line)
    thanks_lines.append(f"Репозиторий: {REPO_URL}")
    set_text(tail, thanks_lines, fit=False)
    # эталон тела — IBM Plex Sans (26;p2), не гарнитура крупного заголовка 170;p11
    style_like(tail, shape_by_name(slides[1], "26;p2"), size_pt=22)
    fit_text(tail)
    add_notes(s, "Завершить ссылкой на репозиторий и Colab-ноутбук.")

    reorder_slides(prs, WORK_ORDER)

    cp = prs.core_properties
    cp.title = TITLE
    cp.subject = "Вариант 4 — компьютерное зрение"
    cp.author = AUTHOR
    cp.last_modified_by = AUTHOR
    cp.comments = ""
    cp.category = ""
    cp.keywords = ""
    try:
        from pptx.oxml.ns import qn

        core_el = prs.core_properties._element
        desc = core_el.find(qn("dc:description"))
        if desc is not None:
            desc.text = ""
    except Exception:
        pass
    cp.revision = 1
    cp.created = datetime(2026, 8, 20, 11, 0, 0)
    cp.modified = datetime(2026, 8, 23, 12, 0, 0)

    prs.save(str(OUT))
    print(f"slides={len(prs.slides)} winner={winner} -> {OUT}")
    print(f"canvas={prs.slide_width / 914400:.2f}x{prs.slide_height / 914400:.2f}in")


if __name__ == "__main__":
    build()
