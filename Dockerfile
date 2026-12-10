FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/hf_cache \
    PATHOXAG_BUNDLE=/app/models/pathoxag-v1 \
    PATHOXAG_OUT_DIR=/app/outputs/api

WORKDIR /app

# Install app & ML dependencies (CPU torch by default; override TORCH_INDEX_URL for CUDA builds)
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
COPY requirements/ requirements/
RUN python -m pip install --upgrade pip && \
    python -m pip install --extra-index-url ${TORCH_INDEX_URL} -r requirements/app.txt

COPY pyproject.toml README.md ./
COPY src/ src/
RUN python -m pip install --no-deps .

EXPOSE 8000 7860
CMD ["uvicorn", "pathoxag.api:app", "--host", "0.0.0.0", "--port", "8000"]
