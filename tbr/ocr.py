"""Fixed Tesseract wrapper (lang/psm/oem from config)."""
import numpy as np
import pytesseract

from .config import CFG

pytesseract.pytesseract.tesseract_cmd = CFG.tesseract_cmd


def ocr(img: np.ndarray) -> str:
    return pytesseract.image_to_string(
        img, lang=CFG.lang, config=f"--psm {CFG.psm} --oem {CFG.oem}").strip()
