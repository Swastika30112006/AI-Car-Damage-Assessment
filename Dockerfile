FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    PORT=7860

# System libraries required by OpenCV / PyTorch on headless Linux
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as UID 1000
RUN useradd -m -u 1000 user

WORKDIR /app

# Install Python backend requirements (lightweight ONNXRuntime + OpenCV-headless, no 1.5GB PyTorch bloat)
COPY --chown=user:user backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt \
    && pip install --no-cache-dir opencv-python-headless

# Copy runtime backend code, model weights, artifacts, and lightweight blockchain service
COPY --chown=user:user backend /app/backend
COPY --chown=user:user blockchain/python /app/blockchain/python
COPY --chown=user:user blockchain/config /app/blockchain/config

# Ensure runtime writable directories (SQLite DB and Ultralytics config) belong to user
RUN mkdir -p /app/backend/Ultralytics && chown -R user:user /app/backend /app/blockchain

USER user

EXPOSE 7860

CMD ["sh", "-c", "uvicorn backend.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
