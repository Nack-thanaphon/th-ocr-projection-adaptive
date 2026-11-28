"""Fixed Tesseract wrapper (lang/psm/oem from config)."""
from typing import Literal

import numpy as np
import pytesseract

from .config import CFG

pytesseract.pytesseract.tesseract_cmd = CFG.tesseract_cmd


OcrLanguage = Literal["tha", "tha+eng"]


def ocr(img: np.ndarray, lang: OcrLanguage | None = None) -> str:
    return pytesseract.image_to_string(
        img, lang=lang or CFG.lang, config=f"--psm {CFG.psm} --oem {CFG.oem}").strip()
