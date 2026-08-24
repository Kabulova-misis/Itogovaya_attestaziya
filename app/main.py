"""FastAPI-сервис распознавания изображений Fashion-MNIST."""

from __future__ import annotations

from typing import List

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

from app.config import BASE_DIR
from app.predict import clear_model_cache, model_info, predict_bytes

ALLOWED_EXT = {".png", ".jpg", ".jpeg"}
MAX_BYTES = 5 * 1024 * 1024  # 5 МБ

app = FastAPI(title="Fashion-MNIST Classifier", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


def _check_upload(file: UploadFile, data: bytes) -> None:
    name = (file.filename or "").lower()
    suffix = "." + name.rsplit(".", 1)[-1] if "." in name else ""
    if suffix not in ALLOWED_EXT:
        raise HTTPException(
            status_code=400,
            detail=f"Недопустимый формат '{suffix}'. Разрешены: PNG, JPG, JPEG.",
        )
    if len(data) == 0:
        raise HTTPException(status_code=400, detail="Пустой файл.")
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=400, detail="Файл больше 5 МБ.")
    # Базовая проверка сигнатуры
    if suffix == ".png" and not data.startswith(b"\x89PNG"):
        raise HTTPException(status_code=400, detail="Файл не похож на PNG.")
    if suffix in {".jpg", ".jpeg"} and data[:2] != b"\xff\xd8":
        raise HTTPException(status_code=400, detail="Файл не похож на JPEG.")


async def _read_limited(file: UploadFile, limit: int = MAX_BYTES) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(64 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise HTTPException(status_code=413, detail="Файл больше 5 МБ.")
        chunks.append(chunk)
    return b"".join(chunks)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    info = {}
    try:
        info = model_info()
    except Exception:
        info = {"model_exists": False}
    return templates.TemplateResponse(request, "index.html", {"info": info})


@app.post("/predict")
async def predict(file: UploadFile = File(...), invert: str | None = Form(None)):
    data = await _read_limited(file)
    _check_upload(file, data)
    invert_flag: bool | None
    raw = (invert or "auto").strip().lower()
    if raw == "auto":
        invert_flag = None
    elif raw in {"1", "true", "yes", "on"}:
        invert_flag = True
    elif raw in {"0", "false", "no", "off"}:
        invert_flag = False
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Недопустимое значение invert: '{invert}'.",
        )
    try:
        result = predict_bytes(data, invert=invert_flag)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ошибка распознавания: {exc}") from exc
    return result


@app.post("/predict/batch")
async def predict_batch(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="Не передано ни одного файла.")
    if len(files) > 32:
        raise HTTPException(status_code=400, detail="Не больше 32 файлов за раз.")
    results = []
    for file in files:
        try:
            data = await _read_limited(file)
            _check_upload(file, data)
            pred = predict_bytes(data)
            results.append({"filename": file.filename, "ok": True, "result": pred})
        except HTTPException as exc:
            results.append({"filename": file.filename, "ok": False, "error": exc.detail})
        except Exception as exc:
            results.append({"filename": file.filename, "ok": False, "error": str(exc)})
    return {"count": len(results), "items": results}


@app.get("/model/info")
async def get_model_info():
    try:
        return model_info()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/admin/reload-model")
async def reload_model():
    clear_model_cache()
    return {"reloaded": True, "info": model_info()}
