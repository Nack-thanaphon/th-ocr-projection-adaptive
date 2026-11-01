# TBR Playground (Next.js + Python)

- `api/main.py` — FastAPI on :8000, reuses `tbr/` methods, OCR, CER, `run_experiment.crop`
  - `GET /api/health`, `GET /api/samples`, `GET /api/samples/{i}`
  - `POST /api/run` (form): `sample_index | file`, `method`, `compare`, `r rt rb alpha`, `gt`, `box=x,y,w,h`
- `web/` — Next.js App Router (TS) on :3000; `/api/*` proxied to API (`API_URL`), or set `NEXT_PUBLIC_API_URL`
- Old Streamlit app: `playground_streamlit/`

## Run
```bash
cd ~/Desktop/projects/tesseract-lab
.venv/bin/pip install fastapi "uvicorn[standard]" python-multipart pillow
.venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
# other terminal
cd web && npm install && npm run dev
```
Open http://localhost:3000
