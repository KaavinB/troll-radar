# syntax=docker/dockerfile:1.7
# One image for the ingestor, scorer, checker and web app. Builds for linux/arm64 and
# linux/amd64. The model (data/model.json) is mounted at run time, not baked in.

FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.0 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

# xgboost pulls in NVIDIA's multi-GPU library (about 200 MB) on Linux. Scoring runs on the
# CPU and never loads it, so it is left out.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --no-install-package nvidia-nccl-cu13

COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-package nvidia-nccl-cu13


FROM python:3.12-slim

# xgboost needs the OpenMP runtime, which slim images leave out.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --system --gid 10001 trollradar \
    && useradd --system --uid 10001 --gid trollradar --home-dir /app --no-create-home \
       --shell /usr/sbin/nologin trollradar

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src /app/src
COPY sql ./sql
COPY facts ./facts

# A named volume mounted on /data/tape copies this owner on first use, so the
# non-root user can write the tape.
RUN mkdir -p /app/data /data/tape && chown trollradar:trollradar /data/tape

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

USER trollradar

EXPOSE 8000
CMD ["python", "-m", "trollradar.web.app", "--host", "0.0.0.0", "--port", "8000"]
