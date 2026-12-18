# Operations: limits, quota, costs

## Numista requests

Every request goes through `MeteredTransport` (`app/integrations/numista_transport.py`).

**Per-turn budget** (`app/services/budget.py`, a `TurnBudget` in a ContextVar that LangGraph nodes see):

| Action | Default |
|---|---|
| automatic catalog search | **1** per customer turn, shared by every tool, plan and fallback |
| cold metadata lists (issuers, object types) | 2, each cached for the process |
| card details, printing figures | only through their own button, one request each, then reused |
| model calls | 8 |
| tool calls | 12 |
| Commons queries | 3 |
| image downloads | 16 |
| time | 90 s |

**Quota** (`app/services/quota.py`, PostgreSQL tables `api_quota*`):
- `NUMISTA_MONTHLY_LIMIT` (2000), minus `NUMISTA_SAFETY_RESERVE` (100);
- `NUMISTA_USER_DAILY_LIMIT` (40);
- usage per request family.

A request is reserved **before** it is sent. When the quota cannot be checked, nothing is sent (fail closed).

**Failures:**
- 429 or 5xx pauses the catalog for the process (`rate_limited`) and the reply says so.
- A timeout is reported as `timeout`.
- The chat stays usable: local tools, questions and notes still work.

**Local-only mode:** a switch on the settings page. No catalog request is made.

**More searches:** one search per turn; **One more search** is the customer's explicit choice for the next one.

## Numista data (terms)

Catalog records are kept only in short-term memory (`app/agent/memory.py`):
- not in the database, logs, LangSmith traces, the checkpoint or any model input;
- shown with "Source: Numista · N#".

Memory is bounded: 500 chats, 300 items per chat. Records expire on schedule, and a janitor thread purges them.
`tests/test_acceptance.py` checks this with a sentinel string across models, stores, logs, checkpoint and
developer log.

## Models and costs

- `LLM_MODEL_CHOICES`: the allowlist shown to customers, in the form `id|label|capabilities` separated by commas.
- `LLM_MODEL_ANALYSIS`, `LLM_MODEL_SEARCH`, `LLM_MODEL_QA`: role defaults. If the customer's model lacks a role's
  capability (tools, structured output), that role keeps its default.
- Cost per model call is taken from OpenRouter's usage accounting (`extra_body.usage.include`). If that is
  missing, the price table `LLM_PRICES` (`model=in/out per million`, versioned by `LLM_PRICE_TABLE_VERSION`) is
  used. If neither is available, the cost is "unknown" and the totals are marked incomplete.
- Under each reply: model calls, tokens and cost. `/api/chat/<id>/usage` gives the chat's totals. These are
  stored without content (`chat_usage`) and removed with the chat.

Check the model ids in `.env.example` against the provider before production.

## Observability

Runs are traced in LangSmith when `LANGSMITH_TRACING` is on: one thread per chat, our data only. Developers
(`DEVELOPER_EMAILS`) can download a chat's log (**Load logs**).

## Tests

- `sh scripts/test-offline.sh`:
  - Docker internal network, an empty `.env`, `BANKNOTEAI_NO_DOTENV=1`;
  - throwaway PostgreSQL;
  - fake HTTP sessions and scripted models.
- `tests/test_acceptance.py` covers the brief's acceptance list.
