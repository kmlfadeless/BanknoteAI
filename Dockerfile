# BanknoteAI. Locally: docker compose (Makefile). Production: built by GitHub Actions, pushed to GHCR and run by the
# infrastructure repository's `banknote_app` role (read-only root file system, uid 10001, behind nginx).
#
#   base        Python; its version is only here and in pyproject.toml (requires-python)
#   uv          Python and uv, no packages (`make lock`)
#   deps        the locked production packages in /opt/venv
#   deps-dev    the same plus the development packages (pytest)
#   app         the app: no uv, no development packages
#   test        `app` plus the development packages, the tests and the scripts (`make test-image`, CI)
#   production  the default target: exactly `app`
#
# The virtual environment is /opt/venv, outside /app: docker compose and the test scripts mount the repository over
# /app, which would hide an environment in /app/.venv (or replace it by the developer's own, made for another system).
FROM ghcr.io/astral-sh/uv:0.13.16 AS uv-binary

FROM python:3.13-slim AS base

FROM base AS uv
COPY --from=uv-binary /uv /usr/local/bin/uv
# The image's own Python, never a downloaded one; bytecode is compiled now, because the container is read-only later.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON=/usr/local/bin/python3 \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1
WORKDIR /app

FROM uv AS deps
COPY pyproject.toml uv.lock ./
# --locked: the build fails when uv.lock does not match pyproject.toml.
RUN uv sync --locked --no-dev --no-cache

# Optional e5 embeddings for the knowledge retriever (off by default; see docs/tools.md "Retrieval"). The model is
# downloaded at build time into the image, because the container runs with a read-only root file system.
ARG WITH_E5=0
ENV HF_HOME=/opt/hf
RUN mkdir -p /opt/hf && if [ "$WITH_E5" = "1" ]; then \
      uv sync --locked --no-dev --extra e5 --no-cache && \
      /opt/venv/bin/python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-small')"; \
    fi

FROM deps AS deps-dev
# --inexact: keep the e5 packages when they were installed.
RUN uv sync --locked --inexact --no-cache

FROM base AS app

# MALLOC_*: the C library gives the memory of large photos back at once. By default every thread keeps some of it, and
# after a few rounds of simultaneous uploads the app passed its 512 MB (docs/operations.md, "Memory").
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2 \
    MALLOC_MMAP_THRESHOLD_=131072 \
    MALLOC_TRIM_THRESHOLD_=131072 \
    HOME=/tmp \
    HF_HOME=/opt/hf \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

WORKDIR /app

COPY --from=deps /opt/hf /opt/hf
COPY --from=deps /opt/venv /opt/venv
# Only what the app needs at run time. Tests, scripts and build files are in the `test` stage only.
COPY config.py config.yaml wsgi.py ./
COPY app ./app

RUN useradd --uid 10001 --user-group --no-create-home --shell /usr/sbin/nologin app
USER 10001:10001

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=4)"]

# One worker with threads: the short-term memory (Numista data, by its terms never in the database), the Android
# app's one-time sign-in codes and nonces, and the progress of running turns live in process memory, so every
# request must reach the same process.
# No access log: nginx already logs every request (without query strings or referrers, rotated, 8 days at most), so
# a second copy with IP addresses and chat paths is not kept here. Errors still go to the (redacted) error log.
# See docs/nginx-logging.md.
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "8", "--timeout", "120", "wsgi:app"]

# The offline tests run without any network access (scripts/test-offline.sh). Root, because the test scripts write
# reports and counters to the mounted repository.
FROM app AS test
COPY --from=deps-dev /opt/venv /opt/venv
USER root
COPY . .
HEALTHCHECK NONE

# Last, so a plain `docker build .` and docker compose build it.
FROM app AS production
