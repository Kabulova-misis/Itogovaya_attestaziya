"""Снять figures/ui_*.png и обновить reports/api_example.json с живого сервиса."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import httpx
from playwright.sync_api import sync_playwright

BASE = Path(__file__).resolve().parent.parent
FIGURES = BASE / "figures"
REPORTS = BASE / "reports"
SAMPLE = BASE / "data" / "samples" / "class_6_Shirt.png"
URL = "http://127.0.0.1:8000"


def wait_ready(timeout: float = 60.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(f"{URL}/model/info", timeout=2.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise SystemExit(f"сервис не отвечает на {URL}")


def main() -> None:
    wait_ready()
    FIGURES.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)

    with SAMPLE.open("rb") as fh:
        resp = httpx.post(f"{URL}/predict", files={"file": ("shirt.png", fh, "image/png")}, timeout=30.0)
    resp.raise_for_status()
    payload = resp.json()
    # компактный пример для слайда (без полного probabilities)
    example = {
        "predicted_class": payload["predicted_class"],
        "confidence": round(float(payload["confidence"]), 3),
        "inverted": bool(payload.get("inverted", False)),
        "top3": [
            {"class": t["class"], "probability": round(float(t["probability"]), 3)}
            for t in payload.get("top3", [])[:3]
        ],
    }
    (REPORTS / "api_example.json").write_text(
        json.dumps(example, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("api_example.json", example["predicted_class"], example["confidence"])

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1100, "height": 900})
        page.goto(URL, wait_until="networkidle")
        page.wait_for_selector("h1")
        page.screenshot(path=str(FIGURES / "ui_main.png"), full_page=True)
        print("ui_main.png")

        page.set_input_files("#file", str(SAMPLE))
        page.click("#run")
        page.wait_for_selector("#result:not([hidden])")
        page.wait_for_timeout(800)
        page.screenshot(path=str(FIGURES / "ui_result.png"), full_page=True)
        print("ui_result.png")

        page.goto(f"{URL}/docs", wait_until="networkidle")
        page.wait_for_timeout(1000)
        # раскрыть POST /predict если есть
        try:
            op = page.locator("text=POST").filter(has_text="/predict").first
            if op.count():
                op.click()
                page.wait_for_timeout(500)
        except Exception:
            pass
        page.screenshot(path=str(FIGURES / "ui_docs.png"), full_page=True)
        print("ui_docs.png")
        browser.close()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
