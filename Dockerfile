# Search service, CPU only. It contains code and packages, but no documents, index or models:
# build those with scripts/build_service_data.py and mount the folder at /data.
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH=/app/src \
    FINRANK_DATA=/data \
    HF_HUB_OFFLINE=1

# Packages first, so that a code change does not install them again.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --only-group service --no-install-project --no-cache

COPY src ./src

RUN useradd --no-create-home service
USER service
# In Docker on an Apple M2, 2 threads answer a DenseOn search fastest: the default, one per CPU, also
# uses the slow cores. The reranker is faster with 4. Change it with: docker run -e OMP_NUM_THREADS=4
ENV OMP_NUM_THREADS=2
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=60s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]
CMD ["uvicorn", "finrank.api:app", "--host", "0.0.0.0", "--port", "8000"]
