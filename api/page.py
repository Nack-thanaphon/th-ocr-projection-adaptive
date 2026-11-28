"""Full-page mode: upload page (image/PDF p1) -> CRAFT boxes -> Extract (OCR per box) -> match vs Expected.
No auto OCR: each step is an explicit POST from a button."""
import base64, hashlib, json, os, time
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
from tbr.methods import METHODS
from tbr.methods.adaptive import binarize_ink

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data/samples/dksh"
DOCUMENT_DATASET = Path(os.getenv("DOCUMENT_DATASET_DIR", ROOT / "data/document-dataset"))
router = APIRouter(prefix="/api/page")
PAGES: dict[str, np.ndarray] = {}  # page_id -> BGR image (in-memory)


@lru_cache
def detector():
    import easyocr
    model_dir = os.getenv("EASYOCR_MODEL_DIR")
    options = {"model_storage_directory": model_dir} if model_dir else {}
    return easyocr.Reader(["th", "en"], gpu=False, recognizer=False, verbose=False, **options)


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


def load_upload(data: bytes, name: str, page_index: int = 0):
    if name.lower().endswith(".pdf") or data[:4] == b"%PDF":
        import pymupdf
        doc = pymupdf.open(stream=data, filetype="pdf")
        if not 0 <= page_index < len(doc):
            raise HTTPException(400, f"PDF มี {len(doc)} หน้า เลือกหน้าไม่ถูกต้อง")
        pix = doc[page_index].get_pixmap(dpi=200)
        data = pix.tobytes("png")
    elif page_index != 0:
        raise HTTPException(400, "ไฟล์รูปภาพมีเพียงหน้าเดียว")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None: raise HTTPException(400, "cannot decode image/PDF")
    return img


def register(img):
    pid = hashlib.sha1(img.tobytes()).hexdigest()[:12]
    PAGES[pid] = img
    return pid


@lru_cache
def document_dataset():
    entries = {}
    for split, folder in (("test", "testing_data"), ("train", "training_data")):
        image_dir = DOCUMENT_DATASET / folder / "images"
        annotation_dir = DOCUMENT_DATASET / folder / "annotations"
        if not image_dir.is_dir():
            continue
        for image_path in sorted(image_dir.glob("*.png")):
            annotation_path = annotation_dir / f"{image_path.stem}.json"
            entries[(split, image_path.stem)] = (image_path, annotation_path)
    return entries


def dataset_entry(split: str, document_id: str):
    entry = document_dataset().get((split, document_id))
    if entry is None:
        raise HTTPException(404, "ไม่พบเอกสารใน Dataset")
    return entry


def load_dataset_image(split: str, document_id: str):
    image_path, _ = dataset_entry(split, document_id)
    image = cv2.imread(str(image_path))
    if image is None:
        raise HTTPException(500, "อ่านรูปจาก Dataset ไม่สำเร็จ")
    return image


def dataset_items(split: str, document_id: str):
    """Annotation entries as {box:[x,y,w,h], text:str, label:str} in reading order."""
    _, annotation_path = dataset_entry(split, document_id)
    if not annotation_path.is_file():
        return []
    try:
        form = json.loads(annotation_path.read_text())["form"]
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return []
    items = []
    for item in form:
        try:
            x0, y0, x1, y1 = item["box"]
        except (KeyError, TypeError, ValueError):
            continue
        if x1 <= x0 or y1 <= y0:
            continue
        items.append({
            "box": [int(x0), int(y0), int(x1 - x0), int(y1 - y0)],
            "text": str(item.get("text", "")),
            "label": str(item.get("label", "")),
        })
    return items


def dataset_boxes(split: str, document_id: str):
    return [item["box"] for item in dataset_items(split, document_id)]


@router.get("/dataset")
def list_dataset():
    result = []
    for (split, document_id), (_, annotation_path) in document_dataset().items():
        annotation_count = 0
        if annotation_path.is_file():
            try:
                annotation_count = len(json.loads(annotation_path.read_text()).get("form", []))
            except (TypeError, ValueError, json.JSONDecodeError):
                pass
        result.append({"id": document_id, "split": split, "annotation_count": annotation_count})
    return result


class AnnotateBox(BaseModel):
    box: list[int]
    text: str = ""
    label: str = "question"


class AnnotateReq(BaseModel):
    split: str
    id: str
    boxes: list[AnnotateBox]


@router.post("/dataset/annotate")
def annotate_dataset(req: AnnotateReq):
    """Persist edited ground-truth boxes into the dataset annotation JSON."""
    if req.split not in ("train", "test"):
        raise HTTPException(400, "split ต้องเป็น train หรือ test")
    _, annotation_path = dataset_entry(req.split, req.id)
    try:
        payload = json.loads(annotation_path.read_text()) if annotation_path.is_file() else {}
    except (ValueError, json.JSONDecodeError):
        payload = {}
    form = []
    for item in req.boxes:
        x, y, width, height = item.box
        if width <= 0 or height <= 0:
            continue
        form.append({
            "box": [int(x), int(y), int(x + width), int(y + height)],
            "text": item.text,
            "label": item.label or "question",
        })
    payload["form"] = form
    annotation_path.parent.mkdir(parents=True, exist_ok=True)
    annotation_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    dataset_items.cache_clear() if hasattr(dataset_items, "cache_clear") else None
    document_dataset.cache_clear()
    return {"ok": True, "count": len(form)}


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


@router.post("/pdf-info")
async def pdf_info(file: UploadFile = File(...)):
    import pymupdf
    data = await file.read()
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
        return {"page_count": len(doc)}
    except Exception:
        raise HTTPException(400, "เปิดไฟล์ PDF ไม่สำเร็จ")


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


@router.post("/compare")
async def compare(page_id: str | None = Form(None), page_index: int = Form(0), alpha: float = Form(0.3),
                 dataset_split: str | None = Form(None), dataset_id: str | None = Form(None),
                 file: UploadFile | None = File(None)):
    """Compare full-page CRAFT boxes with projection boxes refined by adaptive padding."""
    if file is not None:
        img = load_upload(await file.read(), file.filename or "", page_index)
        name = file.filename or "เอกสารที่อัปโหลด"
        ground_truth_items = []
    elif dataset_split and dataset_id:
        img = load_dataset_image(dataset_split, dataset_id)
        name = f"Dataset · {dataset_split} · {dataset_id}"
        ground_truth_items = dataset_items(dataset_split, dataset_id)
    else:
        img = PAGES.get(page_id or "")
        name = "เอกสารที่อัปโหลด"
        ground_truth_items = []
    ground_truth_boxes = [item["box"] for item in ground_truth_items]
    if img is None:
        raise HTTPException(404, "page expired — upload again")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape

    craft_boxes = []
    craft_error = None
    started = time.perf_counter()
    try:
        scale = min(1.0, 1280 / max(height, width))
        detection_image = img if scale == 1.0 else cv2.resize(
            img, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA
        )
        horizontal, free = detector().detect(detection_image, text_threshold=0.7, low_text=0.4,
                                             link_threshold=0.4, width_ths=0.5, canvas_size=1280)
        for x0, x1, y0, y1 in horizontal[0]:
            x0, x1 = max(0, round(x0 / scale)), min(width, round(x1 / scale))
            y0, y1 = max(0, round(y0 / scale)), min(height, round(y1 / scale))
            if x1 - x0 > 2 and y1 - y0 > 2:
                craft_boxes.append([x0, y0, x1 - x0, y1 - y0])
        for polygon in free[0]:
            points = np.asarray(polygon)
            x0, y0 = np.maximum(np.rint(points.min(axis=0) / scale).astype(int), [0, 0])
            x1, y1 = np.minimum(np.rint(points.max(axis=0) / scale).astype(int), [width, height])
            if x1 - x0 > 2 and y1 - y0 > 2:
                craft_boxes.append([int(x0), int(y0), int(x1 - x0), int(y1 - y0)])
        craft_boxes.sort(key=lambda box: (round((box[1] + box[3] / 2) / 15), box[0]))
    except Exception as exc:
        craft_error = f"CRAFT ใช้งานไม่ได้: {type(exc).__name__}"
    craft_ms = round((time.perf_counter() - started) * 1000, 1)

    started = time.perf_counter()
    ink = binarize_ink(gray) > 0
    row_ink = ink.sum(axis=1)
    active = row_ink > 0.05 * max(1, int(row_ink.max()))
    runs = []
    run_start = None
    for y, is_active in enumerate([*active, False]):
        if is_active and run_start is None:
            run_start = y
        elif not is_active and run_start is not None:
            runs.append((run_start, y))
            run_start = None
    median_height = float(np.median([bottom - top for top, bottom in runs])) if runs else 0
    projection_boxes = []
    for top, bottom in runs:
        if bottom - top < 0.3 * median_height:
            continue
        columns = np.flatnonzero(ink[top:bottom].any(axis=0))
        if columns.size:
            projection_boxes.append([int(columns[0]), top, int(columns[-1] - columns[0] + 1), bottom - top])
    neighbors = [tuple(box) for box in projection_boxes]
    refined = [list(map(int, METHODS["adaptive"](tuple(box), height, gray=gray,
                                                  neighbors=neighbors, alpha=alpha)))
               for box in projection_boxes]
    projection_ms = round((time.perf_counter() - started) * 1000, 1)

    return {
        "image": b64(img), "width": width, "height": height,
        "name": name,
        "ground_truth": {"label": "กรอบเฉลยจาก Dataset", "boxes": ground_truth_boxes,
                         "texts": [item["text"] for item in ground_truth_items],
                         "labels": [item["label"] for item in ground_truth_items]},
        "source": {"kind": "dataset" if (dataset_split and dataset_id) else "manual",
                   "split": dataset_split, "id": dataset_id},
        "craft": {"label": "CRAFT", "boxes": craft_boxes, "ms": craft_ms,
                  "error": craft_error},
        "projection_adaptive": {"label": f"Projection + Adaptive (α={alpha:.2f})",
                                "boxes": refined, "projection_boxes": projection_boxes,
                                "ms": projection_ms, "error": None},
    }


@router.post("/ocr")
async def recognize_boxes(boxes: str = Form(...), language: str = Form(...), page_index: int = Form(0),
                          dataset_split: str | None = Form(None), dataset_id: str | None = Form(None),
                          file: UploadFile | None = File(None)):
    """OCR a detector's boxes in one language; keep each web request below proxy time limits."""
    if language not in ("tha", "tha+eng"):
        raise HTTPException(400, "language must be tha or tha+eng")
    try:
        selected_boxes = json.loads(boxes)
        if (not isinstance(selected_boxes, list) or len(selected_boxes) > 2000 or
                any(not isinstance(box, list) or len(box) != 4 or
                    any(not isinstance(value, int) for value in box) for box in selected_boxes)):
            raise ValueError("invalid boxes")
    except (ValueError, TypeError, json.JSONDecodeError):
        raise HTTPException(400, "invalid box coordinates")

    if file is not None:
        img = load_upload(await file.read(), file.filename or "", page_index)
    elif dataset_split and dataset_id:
        img = load_dataset_image(dataset_split, dataset_id)
    else:
        raise HTTPException(400, "ต้องเลือกเอกสารจาก Dataset หรืออัปโหลดไฟล์")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape

    def recognize(box):
        x, y, box_width, box_height = box
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(width, x + box_width), min(height, y + box_height)
        if x1 <= x0 or y1 <= y0:
            return {"text": "", "ms": 0, "error": "invalid_box"}
        pad = max(2, round(box_height * 0.15))
        crop = gray[max(0, y0 - pad):min(height, y1 + pad),
                    max(0, x0 - pad):min(width, x1 + pad)]
        started_at = time.perf_counter()
        try:
            text = pytesseract.image_to_string(
                crop, lang=language, config=f"--psm 7 --oem {CFG.oem}"
            ).strip()
            return {"text": " ".join(text.split()),
                    "ms": round((time.perf_counter() - started_at) * 1000, 1)}
        except Exception as exc:
            return {"text": "", "ms": round((time.perf_counter() - started_at) * 1000, 1),
                    "error": type(exc).__name__}

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as executor:
        rows = list(executor.map(recognize, selected_boxes))
    return {"rows": rows, "total_ms": round((time.perf_counter() - started) * 1000, 1),
            "mean_ms": round(sum(row["ms"] for row in rows) / max(1, len(rows)), 1),
            "error": next((row["error"] for row in rows if row.get("error")), None)}


def tess(img):
    t = time.perf_counter()
    txt = pytesseract.image_to_string(img, lang="tha+eng", config=f"--psm 7 --oem {CFG.oem}").strip()
    return dict(engine="tesseract", model="tesseract tha+eng", hyp=" ".join(txt.split()),
                ms=round((time.perf_counter() - t) * 1000, 1))


class ExtractReq(BaseModel):
    page_id: str
    boxes: list[list[int]]
    engine: str = "tesseract"  # tesseract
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
    engines = ["tesseract"]
    crops = []
    for x, y, w, h in req.boxes:
        p = max(2, int(h * 0.15))
        crops.append(gray[max(0, y - p):y + h + p, max(0, x - p):x + w + p])
    results = [{"i": i, "box": b, "engines": {}} for i, b in enumerate(req.boxes)]
    t = time.perf_counter()
    with ThreadPoolExecutor(6) as ex:
        for en in engines:
            for r, out in zip(results, ex.map(tess, crops)):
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
