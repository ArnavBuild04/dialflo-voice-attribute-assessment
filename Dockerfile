FROM python:3.12-slim

# ffmpeg decodes browser/compressed audio strictly in memory via stdin/stdout pipes.
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch wheels to avoid pulling multi-GB CUDA dependencies.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchaudio

COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY . .

ENV MODEL_CACHE_DIR=/app/.cache/models
ENV HF_HOME=/app/.cache/models/hf
ENV PYTHONUNBUFFERED=1

# Pre-cache public weights at build time so startup & first request stay fast.
RUN python -c "from app.inference import Predictor; Predictor()"

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
