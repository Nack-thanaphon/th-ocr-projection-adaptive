# TBR Playground API (FastAPI + Tesseract tha/eng + CPU CRAFT detector).
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-tha tesseract-ocr-eng libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements-api.txt

COPY tbr ./tbr
COPY api ./api
COPY run_experiment.py ./
COPY data ./data

ENV TESSERACT_CMD=/usr/bin/tesseract \
    EASYOCR_MODEL_DIR=/app/easyocr-model \
    CORS_ORIGINS=http://localhost:3000 \
    PORT=8000
RUN mkdir -p /app/easyocr-model \
 && python -c 'import easyocr; easyocr.Reader(["th", "en"], gpu=False, recognizer=False, verbose=False, model_storage_directory="/app/easyocr-model")' \
 && useradd -m app && mkdir -p /app/out && chown -R app /app/out /app/easyocr-model
USER app
EXPOSE 8000
# Secrets must be injected at runtime, never baked into the image.
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
