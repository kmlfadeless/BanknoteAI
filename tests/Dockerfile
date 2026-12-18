# Test image: the app's packages plus the test tools, installed once (`make test-image`). The tests then run
# without any network access (scripts/test-offline.sh): no .env, no internet, a throwaway database.
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp
WORKDIR /app
COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt
