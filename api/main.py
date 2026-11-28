"""TBR Playground API. Run: .venv/bin/uvicorn api.main:app --port 8000"""
import base64
import hashlib
import hmac
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_experiment import crop  # noqa: E402
from tbr.config import CFG  # noqa: E402
from tbr.dataio.boxes import ink_boxes, load_items  # noqa: E402
from tbr.eval.cer import cer, wer  # noqa: E402
from tbr.methods import METHODS  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)

from api.engines import engine_info, run_engine  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

app = FastAPI(title="TBR Playground API")
from api.page import router as page_router  # noqa: E402
app.include_router(page_router)
API_KEY = os.getenv("API_KEY", "")


@app.middleware("http")
async def require_api_key(request, call_next):
    """If API_KEY is set, every /api/* request except health and CORS preflight needs header X-API-Key."""
    if (API_KEY and request.url.path.startswith("/api/") and request.url.path != "/api/health"
            and request.method != "OPTIONS"):
        got = request.headers.get("x-api-key", "")
        if not hmac.compare_digest(got.encode(), API_KEY.encode()):
            return JSONResponse({"detail": "invalid or missing API key"}, status_code=401)
    return await call_next(request)


app.add_middleware(CORSMiddleware, allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(","),
                   allow_methods=["*"], allow_headers=["*"])


@lru_cache
def items():
    p = CFG.datasets["thai-ocr-evaluation"]
    return load_items(p) if p.exists() else []


@lru_cache
def craft_boxes():
    f = CFG.datasets["thai-ocr-evaluation"].parent / "boxes_craft.json"
    return json.loads(f.read_text())["items"] if f.exists() else {}


def base_box(it, src="tight"):
    if src == "craft":
        b = craft_boxes().get(it.id)
        if not b:
            raise HTTPException(400, "no CRAFT box — run scripts/craft_boxes.py")
        return tuple(b)
    return tuple(it.tight_box)


def nbs(it, src="tight"):
    return [base_box(o, src) for o in items() if o.image == it.image and o is not it]


SPLIT_SEED, TUNE_FRAC = 42, 0.5


def split_of(line_id: str) -> str:
    """Fixed-seed deterministic split by line_id (stable across runs)."""
    h = int(hashlib.sha256(f"{SPLIT_SEED}:{line_id}".encode()).hexdigest(), 16) % 10000
    return "tune" if h < TUNE_FRAC * 10000 else "test"


_BASE: dict = {}


def baseline_cer(src: str) -> dict:
    """original box + Tesseract CER per line (cached on disk) -> used for errors_only filter."""
    if src in _BASE:
        return _BASE[src]
    f = CFG.out_dir / "thai-ocr-evaluation" / f"baseline_original_{src}.json"
    if f.exists():
        _BASE[src] = json.loads(f.read_text()); return _BASE[src]
    d = {}
    for it in items():
        if it.text and it.text.strip():
            g = gray_of(str(it.image))
            d[it.id] = _run(g, list(base_box(it, src)), nbs(it, src), it.text, 0, 0, 0, 0, ["original"], ["tesseract"])[0]["cer"]
    f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(d, indent=1))
    _BASE[src] = d
    return d


def b64png(img) -> str:
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", img)[1]).decode()


def get_item(i: int):
    it = items()
    if not 0 <= i < len(it):
        raise HTTPException(404, "no such sample")
    return it[i]


@lru_cache(maxsize=64)
def gray_of(path: str):
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)


@app.get("/api/health")
def health():
    return {"ok": True, "methods": list(METHODS), "engines": engine_info(), "default_alpha": float(CFG.alphas[2])}


@app.get("/api/samples")
def samples():
    return [dict(index=i, id=it.id, category=it.category, text=it.text) for i, it in enumerate(items())]


@app.get("/api/samples/{i}")
def sample(i: int):
    it = get_item(i)
    g = gray_of(str(it.image))
    return dict(index=i, id=it.id, category=it.category, gt=it.text, tight_box=list(it.tight_box),
                craft_box=craft_boxes().get(it.id), split=split_of(it.id),
                width=g.shape[1], height=g.shape[0], image=b64png(g),
                neighbors=[list(o.tight_box) for o in items() if o.image == it.image and o is not it])


def _run(gray, box0, neighbors, gt, r, rt, rb, alpha, methods, engines=("tesseract",), lang=None):
    params = {"original": {}, "symmetric": {"r": r}, "asymmetric": {"rt": rt, "rb": rb},
              "adaptive": {"alpha": alpha}}
    out = []
    for m in methods:
        if m not in METHODS:
            raise HTTPException(400, f"unknown method {m}")
        box = tuple(int(v) for v in METHODS[m](tuple(box0), gray.shape[0], gray=gray,
                                                 neighbors=[tuple(n) for n in neighbors], **params[m]))
        img = crop(gray, box)
        with ThreadPoolExecutor(len(engines)) as ex:
            ers = list(ex.map(lambda e: run_engine(e, img, lang=lang), engines))
        for e in ers:
            e["cer"] = round(cer(e["hyp"], gt), 4) if gt and gt.strip() and not e.get("error") else None
            e["wer"] = round(wer(e["hyp"], gt), 4) if gt and gt.strip() and not e.get("error") else None
        p = ers[0]
        out.append(dict(method=m, params=params[m], box=list(box), crop=b64png(img), hyp=p["hyp"], cer=p["cer"], wer=p["wer"],
                        ms=p["ms"], engine=p["engine"], engines=ers))
    return out


def _input(sample_index, file_bytes, box, src="tight"):
    if file_bytes is not None:
        gray = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise HTTPException(400, "bad image")
        if not box:
            auto = ink_boxes(gray)
            H, W = gray.shape
            box = list(auto[0]) if auto else [0, H // 3, W, H // 3]
        return gray, box, [], ""
    it = get_item(sample_index)
    g = gray_of(str(it.image))
    return g, list(box or base_box(it, src)), nbs(it, src), it.text


def _boxes_only(gray, box0, neighbors, r, rt, rb, alpha, methods):
    """Refine boxes + crops without OCR (for realtime overlay)."""
    params = {"original": {}, "symmetric": {"r": r}, "asymmetric": {"rt": rt, "rb": rb},
              "adaptive": {"alpha": alpha}}
    out = []
    for m in methods:
        if m not in METHODS:
            raise HTTPException(400, f"unknown method {m}")
        box = tuple(int(v) for v in METHODS[m](tuple(box0), gray.shape[0], gray=gray,
                                                 neighbors=[tuple(n) for n in neighbors], **params[m]))
        out.append(dict(method=m, params=params[m], box=list(box), crop=b64png(crop(gray, box))))
    return out


@app.post("/api/preview")
async def preview(sample_index: int = Form(0), method: str = Form("adaptive"), compare: bool = Form(False),
                  r: float = Form(0.10), rt: float = Form(0.20), rb: float = Form(0.10),
                  alpha: float = Form(0.3), box_source: str = Form("tight"),
                  lang: Literal["tha", "tha+eng"] = Form("tha+eng"),
                  box: str | None = Form(None), file: UploadFile | None = File(None)):
    """Realtime box geometry only — no OCR."""
    fb = await file.read() if file else None
    bx = [int(float(v)) for v in box.split(",")] if box else None
    gray, box0, nb, _ = _input(sample_index, fb, bx, box_source)
    res = _boxes_only(gray, box0, nb, r, rt, rb, alpha, list(METHODS) if compare else [method])
    return dict(base_box=list(box0), width=gray.shape[1], height=gray.shape[0],
                image=b64png(gray) if fb else None, results=res)


@app.post("/api/run")
async def run(sample_index: int = Form(0), method: str = Form("adaptive"), compare: bool = Form(False),
              r: float = Form(0.10), rt: float = Form(0.20), rb: float = Form(0.10),
              alpha: float = Form(0.3), engine: str = Form("tesseract"), box_source: str = Form("tight"), gt: str | None = Form(None), box: str | None = Form(None),
              lang: Literal["tha", "tha+eng"] = Form("tha+eng"),
              file: UploadFile | None = File(None)):
    """Single (method) or compare all 4. Dataset via sample_index, or upload `file`.
    box = 'x,y,w,h' optional override. gt overrides dataset GT if given."""
    fb = await file.read() if file else None
    bx = [int(float(v)) for v in box.split(",")] if box else None
    gray, box0, nb, gt0 = _input(sample_index, fb, bx, box_source)
    gt = gt if gt is not None else gt0
    engs = {"tesseract": ["tesseract"], "both": ["tesseract"]}.get(engine)
    if not engs:
        raise HTTPException(400, f"unknown engine {engine}")
    res = _run(gray, box0, nb, gt, r, rt, rb, alpha, list(METHODS) if compare else [method], engs, lang=lang)
    return dict(base_box=list(box0), width=gray.shape[1], height=gray.shape[0],
                image=b64png(gray) if fb else None, results=res)


from pydantic import BaseModel  # noqa: E402


class BatchReq(BaseModel):
    method: str = "adaptive"
    r: float = 0.10
    rt: float = 0.20
    rb: float = 0.10
    alpha: float = 0.5
    engine: str = "tesseract"  # one engine per batch (cost control)
    category: str | None = None  # None/"all" => every line
    box_source: str = "tight"  # tight (simulated) | craft (real CRAFT)
    filter: str = "all"  # all | errors_only (original+Tesseract CER > threshold)
    threshold: float = 0.0
    split: str = "all"  # all | tune | test


def select(req) -> list:
    its = items()
    sel = [it for it in its if it.text and it.text.strip()
           and (not req.category or req.category == "all" or it.category == req.category)
           and (req.split == "all" or split_of(it.id) == req.split)]
    if req.filter == "errors_only":
        b = baseline_cer(req.box_source)
        sel = [it for it in sel if (b.get(it.id) or 0) > req.threshold]
    return sel


def eval_lines(sel, method, params, engine, src):
    rows = []
    for it in sel:
        g = gray_of(str(it.image))
        x = _run(g, list(base_box(it, src)), nbs(it, src), it.text, params.get("r", 0), params.get("rt", 0),
                 params.get("rb", 0), params.get("alpha", 0), [method], [engine])[0]
        rows.append(dict(line_id=it.id, category=it.category, split=split_of(it.id), cer=x["cer"] if x["cer"] is not None else 1.0,
                         ms=x["ms"], hyp=x["hyp"], ref=it.text))
    return rows


def mean(v):
    return round(sum(v) / len(v), 4) if v else None


@app.post("/api/batch")
def batch(req: BatchReq):
    """Run one method over selected lines; return mean CER + per-line rows."""
    if req.method not in METHODS:
        raise HTTPException(400, f"unknown method {req.method}")
    params = {"original": {}, "symmetric": {"r": req.r}, "asymmetric": {"rt": req.rt, "rb": req.rb}, "adaptive": {"alpha": req.alpha}}[req.method]
    rows = eval_lines(select(req), req.method, params, req.engine, req.box_source)
    by = {}
    for row in rows:
        by.setdefault(row["category"], []).append(row["cer"])
    return dict(method=req.method, engine=req.engine, mean_ms=round(sum(r["ms"] for r in rows) / len(rows), 1) if rows else None,
                params=params, category=req.category or "all", box_source=req.box_source, filter=req.filter, split=req.split,
                n=len(rows), mean_cer=mean([r["cer"] for r in rows]),
                by_category={k: dict(n=len(v), mean_cer=mean(v)) for k, v in sorted(by.items())}, rows=rows)


class HeldoutReq(BaseModel):
    engine: str = "tesseract"
    box_source: str = "tight"
    filter: str = "all"
    threshold: float = 0.0
    category: str | None = None


@app.post("/api/heldout")
def heldout(req: HeldoutReq):
    """For each method: grid-search params on TUNE split only, then report CER on held-out TEST split."""
    from tbr.methods import param_grid
    base = dict(category=req.category, box_source=req.box_source, filter=req.filter, threshold=req.threshold)
    tune = select(BatchReq(split="tune", **base)); test = select(BatchReq(split="test", **base))
    out = []
    for m in METHODS:
        grid = []
        for p in param_grid(m):
            grid.append((mean([r["cer"] for r in eval_lines(tune, m, p, req.engine, req.box_source)]) or 0, p))
        tc, bp = min(grid, key=lambda t: t[0])
        out.append(dict(method=m, best_params=bp, tune_cer=tc, test_cer=mean([r["cer"] for r in eval_lines(test, m, bp, req.engine, req.box_source)]),
                        grid=[dict(params=p, tune_cer=c) for c, p in grid]))
    res = dict(seed=SPLIT_SEED, tune_frac=TUNE_FRAC, n_tune=len(tune), n_test=len(test), **base, engine=req.engine, results=out)
    f = CFG.out_dir / "thai-ocr-evaluation" / f"heldout_{req.box_source}_{req.filter}_{req.engine}.json"
    f.write_text(json.dumps(res, ensure_ascii=False, indent=1)); res["saved"] = str(f.relative_to(CFG.out_dir.parent))
    return res
