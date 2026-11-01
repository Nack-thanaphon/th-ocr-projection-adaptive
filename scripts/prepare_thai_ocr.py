"""Download openthaigpt/thai-ocr-evaluation (HF) and build boxes.json from ink extent.
Usage: python scripts/prepare_thai_ocr.py [--categories document document_enth real_document]"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tbr.config import CFG  # noqa: E402
from tbr.dataio.boxes import ink_boxes, save_items  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--categories", nargs="*",
                default=["document", "document_enth", "real_document"])
args = ap.parse_args()

root = CFG.datasets["thai-ocr-evaluation"].parent
snapshot_download("openthaigpt/thai-ocr-evaluation", repo_type="dataset", local_dir=root)
items, skipped = [], 0
with open(root / "test/metadata.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if args.categories and row["category"] not in args.categories:
            continue
        rel = Path("test") / row["file_name"]
        boxes = ink_boxes(cv2.imread(str(root / rel), cv2.IMREAD_GRAYSCALE))
        if boxes is None:
            skipped += 1; continue
        items.append({"id": Path(row["file_name"]).stem, "image": str(rel), "text": row["text"],
                      "category": row["category"], "tight_box": list(boxes[0]),
                      "full_box": list(boxes[1])})
save_items(CFG.datasets["thai-ocr-evaluation"], items)
print(f"wrote {len(items)} items (skipped {skipped}) -> {CFG.datasets['thai-ocr-evaluation']}")
