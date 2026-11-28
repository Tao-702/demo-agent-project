FROM ghcr.io/astral-sh/uv:0.13.10@sha256:a3ea1357342c1a4bf9a0c53a3deb1b55379aefa037338d8113d5771efa01774f AS uv
FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_COMPILE_BYTECODE=1
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-install-project

FROM builder AS package
COPY src ./src
COPY README.md ./
RUN --mount=type=cache,target=/root/.cache/uv uv lock --check && uv build --wheel --out-dir /wheels

FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c AS runtime
RUN groupadd --gid 1000 agent && useradd --uid 1000 --gid agent --create-home agent
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    DATA_DIRECTORY=/app/data HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    HF_HOME=/tmp/huggingface XDG_CACHE_HOME=/tmp/cache CUDA_CACHE_PATH=/tmp/cuda
COPY --from=builder /app/.venv /app/.venv
RUN --mount=type=bind,from=uv,source=/uv,target=/uv \
    --mount=type=bind,from=package,source=/wheels,target=/wheels \
    /uv pip install --no-cache --no-deps --python /app/.venv/bin/python /wheels/*.whl
COPY alembic.ini ./
COPY migrations ./migrations
RUN mkdir -p /app/data/documents /app/data/models && chown -R agent:agent /app/data
USER 1000:1000
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=90s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]
CMD ["python", "-m", "agent_project.bootstrap"]
