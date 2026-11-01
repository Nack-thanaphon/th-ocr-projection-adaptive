"""Box-refinement playground. Run: .venv/bin/streamlit run playground/app.py"""
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_experiment import crop  # noqa: E402
from tbr.config import CFG  # noqa: E402
from tbr.dataio.boxes import ink_boxes, load_items  # noqa: E402
from tbr.eval.cer import cer  # noqa: E402
from tbr.methods import METHODS  # noqa: E402
from tbr.ocr import ocr  # noqa: E402

COLORS = {"original": (0, 90, 255), "symmetric": (0, 160, 255),
          "asymmetric": (200, 0, 200), "adaptive": (0, 170, 0)}  # RGB

st.set_page_config(page_title="TBR Playground", layout="wide")
st.title("🔤 Thai Box-Refinement Playground")


@st.cache_data
def dataset_items():
    p = CFG.datasets["thai-ocr-evaluation"]
    return load_items(p) if p.exists() else []


@st.cache_data(show_spinner=False)
def run_ocr(img_bytes: bytes, shape: tuple) -> str:
    return ocr(np.frombuffer(img_bytes, np.uint8).reshape(shape))


# ---------- input ----------
sb = st.sidebar
mode = sb.radio("โหมด / Mode", ["Single", "Compare"], horizontal=True)
items = dataset_items()
src = sb.radio("แหล่งภาพ / Source", ["Dataset sample", "Upload"] if items else ["Upload"])
neighbors, gt_default = [], ""
if src == "Dataset sample":
    labels = [f"{it.id} · {it.category} · {it.text[:30]}" for it in items]
    it = items[sb.selectbox("Line", range(len(items)), format_func=lambda i: labels[i])]
    gray = cv2.imread(str(it.image), cv2.IMREAD_GRAYSCALE)
    box0 = it.tight_box
    neighbors = [o.tight_box for o in items if o.image == it.image and o is not it]
    gt_default = it.text
else:
    up = sb.file_uploader("อัปโหลดรูป / Upload image", type=["png", "jpg", "jpeg", "bmp", "tif"])
    if not up:
        st.info("อัปโหลดรูป หรือเลือก Dataset sample ทางซ้าย")
        st.stop()
    gray = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
    H, W = gray.shape
    auto = ink_boxes(gray)
    default = auto[0] if auto else (0, H // 3, W, H // 3)
    sb.caption("กรอบเริ่มต้น (x1,y1,x2,y2) — ค่า default จากหมึก body band")
    c1, c2 = sb.columns(2)
    x1 = c1.number_input("x1", 0, W - 1, int(default[0]))
    y1 = c2.number_input("y1", 0, H - 1, int(default[1]))
    x2 = c1.number_input("x2", 1, W, int(default[0] + default[2]))
    y2 = c2.number_input("y2", 1, H, int(default[1] + default[3]))
    box0 = (int(x1), int(y1), max(1, int(x2 - x1)), max(1, int(y2 - y1)))

H = gray.shape[0]
sb.markdown("### พารามิเตอร์ / Params")
r = sb.slider("symmetric r", 0.0, 0.6, 0.10, 0.01)
rt = sb.slider("asymmetric rt (top)", 0.0, 0.8, 0.20, 0.01)
rb = sb.slider("asymmetric rb (bottom)", 0.0, 0.8, 0.10, 0.01)
alpha = sb.slider("adaptive α", 0.0, 1.0, float(CFG.alphas[1]), 0.01)
gt = sb.text_area("GT text (optional → CER)", gt_default)
params = {"original": {}, "symmetric": {"r": r}, "asymmetric": {"rt": rt, "rb": rb},
          "adaptive": {"alpha": alpha}}


def refine(m):
    return METHODS[m](box0, H, gray=gray, neighbors=neighbors, **params[m])


def overlay(boxes: dict):
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    for m, (x, y, w, h) in boxes.items():
        cv2.rectangle(rgb, (x, y), (x + w - 1, y + h - 1), COLORS.get(m, (255, 0, 0)), 2 if m != "original" else 1)
    return rgb


def result(m, box):
    img = crop(gray, box)
    txt = run_ocr(img.tobytes(), img.shape)
    return img, txt, (cer(txt, gt) if gt.strip() else None)


def show(m, box, col):
    img, txt, c = result(m, box)
    col.image(img, caption=f"crop {box}", width='stretch')
    col.code(txt or "(empty)", language=None)
    if c is not None:
        col.metric("CER", f"{c:.3f}")


if mode == "Single":
    m = sb.selectbox("Method", list(METHODS), index=3)
    box = refine(m)
    st.image(overlay({"original": box0, m: box}), width='stretch',
             caption="น้ำเงิน = original box · สี = refined")
    st.subheader(f"{m}  {params[m]}")
    show(m, box, st)
else:
    boxes = {m: refine(m) for m in METHODS}
    st.image(overlay(boxes), width='stretch',
             caption=" · ".join(f"{m}={c}" for m, c in COLORS.items()))
    cols = st.columns(4)
    for col, m in zip(cols, METHODS):
        col.markdown(f"**{m}** `{params[m] or '-'}`")
        show(m, boxes[m], col)
