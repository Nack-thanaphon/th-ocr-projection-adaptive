"""OCR engines with wall-clock latency (ms).

tesseract : local pytesseract (tbr.ocr)
"""
import time

from tbr.ocr import ocr as tess_ocr


def engine_info():
    return {"tesseract": {"label": "Tesseract (local)", "model": "tesseract"}}


def run_engine(engine: str, img):
    t = time.perf_counter()
    text = tess_ocr(img)
    return dict(engine=engine, model="tesseract", hyp=text, ms=round((time.perf_counter() - t) * 1000, 1))
