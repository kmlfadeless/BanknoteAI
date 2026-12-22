#!/bin/sh
# Live model tests (tests/live) through OpenRouter: explicitly invoked only (`make test-llm`), never in CI.
#  - only the OpenRouter key is passed, read from .env without printing it; every other key stays empty, the .env
#    itself is hidden from the container, so no Numista, Commons, Google or LangSmith credentials exist in there;
#  - the tests themselves block every host except OpenRouter (tests/conftest.py) and use a synthetic catalog;
#  - request limits per day (LIVE_LLM_DAILY_LIMIT, renewed at midnight Europe/Berlin) and per run
#    (LIVE_LLM_RUN_LIMIT), read from .env (tests/live/budget.py, .live-llm-budget.json); no automatic retries.
#    Exit code 10: the budget stopped the run and nothing failed functionally.
# Usage: sh scripts/test-live.sh [pytest arguments]
set -eu
export MSYS_NO_PATHCONV=1
IMAGE=banknoteai-test
ROOT=$(cd "$(dirname "$0")/.." && (pwd -W 2>/dev/null || pwd))
cd "$(dirname "$0")/.."
OPENROUTER_API_KEY=${OPENROUTER_API_KEY:-$(sed -n 's/^OPENROUTER_API_KEY=//p' .env 2>/dev/null | tail -n 1 | tr -d '"\r')}
LLM_MODEL=${LLM_MODEL:-$(sed -n 's/^LLM_MODEL=//p' .env 2>/dev/null | tail -n 1 | tr -d '"\r')}
LIVE_LLM_DAILY_LIMIT=${LIVE_LLM_DAILY_LIMIT:-$(sed -n 's/^LIVE_LLM_DAILY_LIMIT=//p' .env 2>/dev/null | tail -n 1 | tr -d '"\r ')}
LIVE_LLM_RUN_LIMIT=${LIVE_LLM_RUN_LIMIT:-$(sed -n 's/^LIVE_LLM_RUN_LIMIT=//p' .env 2>/dev/null | tail -n 1 | tr -d '"\r ')}
PROMPT_VERSION=${PROMPT_VERSION:-$(sed -n 's/^PROMPT_VERSION=//p' .env 2>/dev/null | tail -n 1 | tr -d '"\r ')}
if [ -z "$OPENROUTER_API_KEY" ]; then echo "no OpenRouter key: live tests skipped"; exit 0; fi
export OPENROUTER_API_KEY LLM_MODEL PROMPT_VERSION LIVE_LLM_DAILY_LIMIT LIVE_LLM_RUN_LIMIT
docker run --rm \
  -v "$ROOT:/app" -v "$ROOT/tests/empty.env:/app/.env:ro" -w /app \
  -e BANKNOTEAI_NO_DOTENV=1 -e BANKNOTEAI_LIVE_LLM=1 -e OPENROUTER_API_KEY -e LLM_MODEL -e PROMPT_VERSION \
  -e LIVE_LLM_DAILY_LIMIT -e LIVE_LLM_RUN_LIMIT \
  -e NUMISTA_API_KEY= -e GOOGLE_CLIENT_ID= -e GOOGLE_CLIENT_SECRET= -e DATABASE_URL= \
  -e LANGSMITH_TRACING=false -e LANGSMITH_API_KEY= -e LANGCHAIN_TRACING_V2=false -e COMMONS_USER_AGENT= \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  "$IMAGE" python -m pytest -q -p no:cacheprovider -m llm tests/live "$@"
