#!/bin/sh
# Runs the test suite fully offline:
#  - no .env: the repository's .env is hidden behind an empty file and BANKNOTEAI_NO_DOTENV=1, the keys are empty;
#  - no internet: the test container is only on an internal Docker network (no route out);
#  - a throwaway PostgreSQL (in memory) on that network, removed afterwards; never the compose database.
# Build the image once with `make test-image` (that step needs the network for pip; the tests never do).
# Usage: sh scripts/test-offline.sh [pytest arguments]
set -eu
export MSYS_NO_PATHCONV=1  # Git Bash on Windows: keep container paths as they are
IMAGE=banknoteai-test
NET=banknoteai-test-net
DB=banknoteai-test-db
ROOT=$(cd "$(dirname "$0")/.." && (pwd -W 2>/dev/null || pwd))  # pwd -W: a Windows path under Git Bash
EMPTY="$ROOT/tests/empty.env"

cleanup() { docker rm -f "$DB" >/dev/null 2>&1 || true; docker network rm "$NET" >/dev/null 2>&1 || true; }
trap cleanup EXIT INT TERM
cleanup
docker network create --internal "$NET" >/dev/null
docker run -d --rm --name "$DB" --network "$NET" --tmpfs /var/lib/postgresql/data \
  -e POSTGRES_DB=test -e POSTGRES_USER=test -e POSTGRES_PASSWORD=test postgres:17.12-alpine >/dev/null
i=0
until docker exec "$DB" pg_isready -U test -d test >/dev/null 2>&1; do
  i=$((i + 1)); [ "$i" -gt 60 ] && { echo "test database did not start"; exit 1; }; sleep 1
done
sleep 1
docker run --rm --network "$NET" \
  -v "$ROOT:/app" -v "$EMPTY:/app/.env:ro" -w /app \
  -e BANKNOTEAI_NO_DOTENV=1 -e BANKNOTEAI_OFFLINE_TESTS=1 \
  -e DATABASE_URL="postgresql://test:test@$DB:5432/test" \
  -e NUMISTA_API_KEY= -e OPENROUTER_API_KEY= -e GOOGLE_CLIENT_ID= -e GOOGLE_CLIENT_SECRET= \
  -e LANGSMITH_TRACING=false -e LANGSMITH_API_KEY= -e LANGCHAIN_TRACING_V2=false -e COMMONS_USER_AGENT= \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  "$IMAGE" python -m pytest -q -p no:cacheprovider "$@"
