# TBR Playground API (FastAPI + Tesseract tha/eng). CPU only; CRAFT (easyocr/torch) is not installed.
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-tha tesseract-ocr-eng libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY tbr ./tbr
COPY api ./api
COPY run_experiment.py ./
COPY data ./data

ENV TESSERACT_CMD=/usr/bin/tesseract \
    CORS_ORIGINS=http://localhost:3000 \
    PORT=8000
RUN useradd -m app && mkdir -p /app/out && chown -R app /app/out
USER app
EXPOSE 8000
# Secrets must be injected at runtime, never baked into the image.
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
