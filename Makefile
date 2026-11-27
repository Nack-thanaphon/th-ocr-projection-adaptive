# tesseract-lab — TBR Playground
PYTHON  ?= .venv/bin/python
PIP     ?= .venv/bin/pip
UVICORN ?= .venv/bin/uvicorn
API_HOST ?= 127.0.0.1
API_PORT ?= 8000
WEB_DIR  ?= web

.PHONY: help install app api web stop

help:
	@echo "make install  — create .venv + pip + npm install"
	@echo "make app      — run API :$(API_PORT) + Next.js :3000"
	@echo "make api      — FastAPI only (reload)"
	@echo "make web      — Next.js only"
	@echo "make stop     — kill processes on :$(API_PORT) and :3000"

install:
	python3 -m venv .venv
	$(PIP) install -r requirements.txt
	$(PIP) install fastapi "uvicorn[standard]" python-multipart pillow
	cd $(WEB_DIR) && npm install

api:
	$(UVICORN) api.main:app --host $(API_HOST) --port $(API_PORT) --reload

web:
	cd $(WEB_DIR) && npm run dev

# Start API in background, then Next.js in foreground.
# Ctrl+C stops the web; API is cleaned up via trap.
app:
	@test -x $(UVICORN) || (echo "missing $(UVICORN) — run: make install"; exit 1)
	@test -d $(WEB_DIR)/node_modules || (echo "missing web/node_modules — run: make install"; exit 1)
	@echo "API  → http://$(API_HOST):$(API_PORT)"
	@echo "Web  → http://localhost:3000"
	@trap 'kill 0' EXIT INT TERM; \
	$(UVICORN) api.main:app --host $(API_HOST) --port $(API_PORT) --reload & \
	cd $(WEB_DIR) && npm run dev

stop:
	-@lsof -ti:$(API_PORT) | xargs kill -9 2>/dev/null || true
	-@lsof -ti:3000 | xargs kill -9 2>/dev/null || true
	@echo "stopped :$(API_PORT) and :3000"
