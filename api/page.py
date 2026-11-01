"""Full-page mode: upload page (image/PDF p1) -> CRAFT boxes -> Extract (OCR per box) -> match vs Expected.
No auto OCR: each step is an explicit POST from a button."""
import base64, hashlib, json, time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from tbr.config import CFG
from tbr.eval.cer import cer
from api.engines import run_engine

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data/samples/dksh"
router = APIRouter(prefix="/api/page")
PAGES: dict[str, np.ndarray] = {}  # page_id -> BGR image (in-memory)


@lru_cache
def detector():
    import easyocr
    return easyocr.Reader(["th", "en"], gpu=False, recognizer=False, verbose=False)


def flatten(obj, path=""):
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items(): out += flatten(v, f"{path}.{k}" if path else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj): out += flatten(v, f"{path}[{i}]")
    elif obj is not None and str(obj).strip() not in ("", "None"):
        out.append({"key": path, "value": str(obj).strip()})
    return out


def parse_expected(text: str):
    """JSON -> flattened leaf values; else one expected value per non-empty line."""
    text = (text or "").strip()
    if not text: return []
    try:
        return flatten(json.loads(text))
    except Exception:
        return [{"key": f"line{i+1}", "value": l.strip()} for i, l in enumerate(text.splitlines()) if l.strip()]


def b64(img) -> str:
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", img)[1]).decode()


def load_upload(data: bytes, name: str):
    if name.lower().endswith(".pdf") or data[:4] == b"%PDF":
        import fitz
        doc = fitz.open(stream=data, filetype="pdf")
        pix = doc[0].get_pixmap(dpi=200)
        data = pix.tobytes("png")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None: raise HTTPException(400, "cannot decode image/PDF")
    return img


def register(img):
    pid = hashlib.sha1(img.tobytes()).hexdigest()[:12]
    PAGES[pid] = img
    return pid


@router.get("/sample")
def sample():
    img = cv2.imread(str(SAMPLE / "page1.png"))
    pid = register(img)
    exp = (SAMPLE / "expected.json").read_text()
    return {"page_id": pid, "image": b64(img), "w": img.shape[1], "h": img.shape[0], "expected": exp,
            "name": "DKSH ใบขน p.1"}


@router.post("/upload")
async def upload(file: UploadFile = File(...)):
    img = load_upload(await file.read(), file.filename or "")
    pid = register(img)
    return {"page_id": pid, "image": b64(img), "w": img.shape[1], "h": img.shape[0], "name": file.filename}


@router.post("/detect")
def detect(page_id: str = Form(...), text_threshold: float = Form(0.7), low_text: float = Form(0.4),
           link_threshold: float = Form(0.4)):
    img = PAGES.get(page_id)
    if img is None: raise HTTPException(404, "page expired — upload again")
    H, W = img.shape[:2]
    t = time.perf_counter()
    hl, fl = detector().detect(img, text_threshold=text_threshold, low_text=low_text,
                               link_threshold=link_threshold, width_ths=0.5)
    ms = round((time.perf_counter() - t) * 1000, 1)
    boxes = []
    for b in hl[0]:
        x0, x1, y0, y1 = max(0, int(b[0])), min(W, int(b[1])), max(0, int(b[2])), min(H, int(b[3]))
        if x1 - x0 > 2 and y1 - y0 > 2: boxes.append([x0, y0, x1 - x0, y1 - y0])
    for poly in fl[0]:
        xs, ys = [p[0] for p in poly], [p[1] for p in poly]
        x0, y0 = max(0, int(min(xs))), max(0, int(min(ys)))
        boxes.append([x0, y0, min(W, int(max(xs))) - x0, min(H, int(max(ys))) - y0])
    boxes.sort(key=lambda b: (round((b[1] + b[3] / 2) / 15), b[0]))  # reading order
    return {"boxes": boxes, "ms": ms, "detector": "CRAFT (easyocr craft_mlt_25k)"}


def tess(img):
    t = time.perf_counter()
    txt = pytesseract.image_to_string(img, lang="tha+eng", config=f"--psm 7 --oem {CFG.oem}").strip()
    return dict(engine="tesseract", model="tesseract tha+eng", hyp=" ".join(txt.split()),
                ms=round((time.perf_counter() - t) * 1000, 1))


class ExtractReq(BaseModel):
    page_id: str
    boxes: list[list[int]]
    engine: str = "tesseract"  # tesseract | typhoon | both
    expected: str = ""


def match(results, expected):
    """Each box text -> best expected value (lowest CER). Field recall: each expected value -> best box."""
    exp = parse_expected(expected)
    for r in results:
        for e in r["engines"].values():
            e.pop("best", None)
            if not exp or not e.get("hyp"): continue
            c, f = min(((cer(e["hyp"], x["value"]), x) for x in exp), key=lambda z: z[0])
            e["best"] = {"key": f["key"], "value": f["value"], "cer": round(c, 4),
                         "similarity": round(max(0.0, 1 - c) * 100, 1)}
    summary = {}
    engines = sorted({k for r in results for k in r["engines"]})
    for en in engines:
        es = [r["engines"][en] for r in results if en in r["engines"]]
        sims = [e["best"]["similarity"] for e in es if e.get("best")]
        ms = [e.get("ms", 0) for e in es]
        fields = []
        for x in exp:
            cands = [(cer(e["hyp"], x["value"]), i) for i, e in enumerate(es) if e.get("hyp")]
            c, i = min(cands) if cands else (1.0, None)
            fields.append({"key": x["key"], "value": x["value"], "box": i, "hyp": es[i]["hyp"] if i is not None else "",
                           "cer": round(c, 4), "similarity": round(max(0.0, 1 - c) * 100, 1)})
        fs = [f["similarity"] for f in fields]
        summary[en] = {
            "boxes": len(es), "total_ms": round(sum(ms), 1), "mean_ms": round(sum(ms) / max(1, len(ms)), 1),
            "box_mean_similarity": round(sum(sims) / len(sims), 1) if sims else None,
            "boxes_matched_80": sum(s >= 80 for s in sims),
            "field_mean_similarity": round(sum(fs) / len(fs), 1) if fs else None,
            "field_mean_cer": round(sum(f["cer"] for f in fields) / len(fields), 4) if fields else None,
            "fields_found_80": sum(s >= 80 for s in fs), "fields_total": len(fields), "fields": fields}
    return summary


@router.post("/extract")
def extract(req: ExtractReq):
    img = PAGES.get(req.page_id)
    if img is None: raise HTTPException(404, "page expired — upload again")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    engines = ["tesseract", "typhoon"] if req.engine == "both" else [req.engine]
    crops = []
    for x, y, w, h in req.boxes:
        p = max(2, int(h * 0.15))
        crops.append(gray[max(0, y - p):y + h + p, max(0, x - p):x + w + p])
    results = [{"i": i, "box": b, "engines": {}} for i, b in enumerate(req.boxes)]
    t = time.perf_counter()
    with ThreadPoolExecutor(6) as ex:
        for en in engines:
            fn = tess if en == "tesseract" else (lambda c: run_engine("typhoon", c))
            for r, out in zip(results, ex.map(fn, crops)):
                r["engines"][en] = out
    wall = round((time.perf_counter() - t) * 1000, 1)
    return {"results": results, "summary": match(results, req.expected), "wall_ms": wall,
            "expected_fields": len(parse_expected(req.expected))}


class MatchReq(BaseModel):
    results: list[dict]
    expected: str = ""


@router.post("/match")
def rematch(req: MatchReq):
    return {"results": req.results, "summary": match(req.results, req.expected)}
