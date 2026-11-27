"""Single source of experiment parameters."""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
Box = tuple[int, int, int, int]  # x, y, w, h


@dataclass(frozen=True)
class Config:
    tesseract_cmd: str = os.getenv("TESSERACT_CMD", "/opt/homebrew/bin/tesseract")
    lang: str = "tha"
    psm: int = 7              # single text line (frozen)
    oem: int = 1              # LSTM
    crop_border: int = 10     # white margin added before OCR
    pad_ratios: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20)
    alphas: tuple[float, ...] = (0.10, 0.20, 0.30)
    body_row_frac: float = 0.35  # tight-box: rows with ink >= frac*max row count form the body band
    datasets: dict[str, Path] = field(default_factory=lambda: {
        "thai-ocr-evaluation": ROOT / "data/thai-ocr-evaluation/boxes.json",
    })
    out_dir: Path = ROOT / "out"


CFG = Config()
