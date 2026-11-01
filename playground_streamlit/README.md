# Playground
Interactive box-refinement + Tesseract `tha` OCR.

```
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run playground/app.py --server.port 8501
```
Open http://localhost:8501
- **Single**: pick a dataset line (or upload + enter x1,y1,x2,y2), choose method, tune sliders → crop, OCR, CER.
- **Compare**: all 4 methods side by side with the same params.
