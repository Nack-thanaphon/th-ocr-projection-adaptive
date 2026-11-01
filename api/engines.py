"""OCR engines with wall-clock latency (ms).

tesseract : local pytesseract (tbr.ocr)
typhoon   : cloud VLM. Typhoon models are NOT listed on OpenRouter (checked 2026-11-01, 452 models),
            so resolution order is:
              1. TYPHOON_API_KEY set  -> https://api.opentyphoon.ai/v1, model TYPHOON_MODEL (default "typhoon-ocr")
              2. else OPENROUTER_API_KEY -> https://openrouter.ai/api/v1, model OPENROUTER_OCR_MODEL
                 (default "qwen/qwen2.5-vl-72b-instruct" — Typhoon-OCR is a Qwen2.5-VL fine-tune; closest available)
Keys are read from .env and never logged or returned.
"""
import base64
import os
import time
from pathlib import Path

import cv2
import requests
from dotenv import load_dotenv

from tbr.ocr import ocr as tess_ocr

load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)

PROMPT = ("Read the text in this image exactly as written (Thai and/or English). "
          "Output only the text on one line, no explanation, no quotes, no markdown.")


def cloud_cfg():
    if os.getenv("TYPHOON_API_KEY"):
        return dict(provider="opentyphoon", url="https://api.opentyphoon.ai/v1/chat/completions",
                    key=os.getenv("TYPHOON_API_KEY"), model=os.getenv("TYPHOON_MODEL", "typhoon-ocr"))
    if os.getenv("OPENROUTER_API_KEY"):
        return dict(provider="openrouter", url="https://openrouter.ai/api/v1/chat/completions",
                    key=os.getenv("OPENROUTER_API_KEY"),
                    model=os.getenv("OPENROUTER_OCR_MODEL", "qwen/qwen2.5-vl-72b-instruct"))
    return None


def engine_info():
    c = cloud_cfg()
    return {"tesseract": {"label": "Tesseract (local)", "model": "tesseract"},
            "typhoon": {"label": f"VLM ({c['provider']})" if c else "VLM (no key)",
                        "model": c["model"] if c else None, "provider": c["provider"] if c else None}}


def run_engine(engine: str, img):
    t = time.perf_counter()
    if engine == "tesseract":
        text = tess_ocr(img)
        return dict(engine=engine, model="tesseract", hyp=text, ms=round((time.perf_counter() - t) * 1000, 1))
    c = cloud_cfg()
    if not c:
        return dict(engine=engine, model=None, hyp="", ms=0, error="no API key in .env")
    pad = cv2.copyMakeBorder(img, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
    url = "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", pad)[1]).decode()
    body = {"model": c["model"], "temperature": 0, "max_tokens": 512, "messages": [{"role": "user", "content": [
        {"type": "text", "text": PROMPT}, {"type": "image_url", "image_url": {"url": url}}]}]}
    try:
        r = requests.post(c["url"], json=body, timeout=60, headers={"Authorization": f"Bearer {c['key']}"})
        ms = round((time.perf_counter() - t) * 1000, 1)
        if r.status_code != 200:
            return dict(engine=engine, model=c["model"], hyp="", ms=ms, error=f"HTTP {r.status_code}: {r.text[:200]}")
        text = (r.json()["choices"][0]["message"]["content"] or "").strip().strip("`").strip()
        return dict(engine=engine, model=c["model"], hyp=" ".join(text.split()), ms=ms)
    except Exception as e:  # noqa: BLE001
        return dict(engine=engine, model=c["model"], hyp="", ms=round((time.perf_counter() - t) * 1000, 1),
                    error=type(e).__name__)
