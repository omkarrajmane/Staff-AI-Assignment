# VoltEdge Warranty & Claims Agent — single-image build (P0 prototype).
# Chroma runs in-process, so there is no separate vector-DB container.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    ANONYMIZED_TELEMETRY=False

WORKDIR /app

# Install deps first for layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App code + policy corpus.
COPY app/ ./app/
COPY sample-policy.md ./sample-policy.md

EXPOSE 8000

# Single worker process on purpose: the async adjudication worker is in-process,
# so dedup/durability hold only within ONE process. Multi-worker is the production
# broker swap (ARCHITECTURE.md §11.10), not a flag to flip here.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
