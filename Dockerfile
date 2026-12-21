# BanknoteAI. Locally: docker compose (Makefile). Production: built by GitHub Actions, pushed to GHCR and run by the
# infrastructure repository's `banknote_app` role (read-only root file system, uid 10001, behind nginx).
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp

WORKDIR /app

COPY requirements.txt requirements-e5.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Optional e5 embeddings for the knowledge retriever (off by default; see docs/tools.md "Retrieval"). The model is
# downloaded at build time into the image, because the container runs with a read-only root file system.
ARG WITH_E5=0
ENV HF_HOME=/opt/hf
RUN if [ "$WITH_E5" = "1" ]; then \
      pip install --no-cache-dir -r requirements-e5.txt && \
      python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-small')"; \
    fi

COPY . .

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
