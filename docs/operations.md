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

**Per-customer daily counters** (catalog lookups, AI model calls; table `api_quota_user`) are stored under a keyed
pseudonym of the account (`quota.counter_key`: HMAC-SHA256 with `FLASK_SECRET_KEY`, prefix `p:`), never the Google
account id, and for the current UTC day only: the janitor deletes earlier days. Removing an account does not delete
them, so a new sign-in with the same Google account gets today's counts back; they are gone after the UTC day. A new
`FLASK_SECRET_KEY` starts today's counts again (it also signs everyone out). Counters written by older versions under
the raw account id are moved to the pseudonym at start (added up).

**Running answers:** at most two actions (`service.MAX_RUNNING_PER_USER`) per customer at a time, over all chats and
devices; a third is refused with a message. The daily AI allowance is checked before an action and counted after it,
so this cap bounds what parallel requests can exceed it by (two turns' budgets).

**Janitor** (`ShortTermMemory.start_janitor`, every 5 minutes, also once at start): expired Numista data and the
photos kept for the picture check (one hour), expired app sign-ins (`app_tokens`, with their name and email),
earlier days' daily counters.

**nginx** (infrastructure repository): a general request limit per IP, and 10 POSTs a minute per IP on the Android
sign-in calls.

A request is reserved **before** it is sent. When the quota cannot be checked, nothing is sent (fail closed).

**Failures:**
- 429 or 5xx pauses the catalog for the process (`rate_limited`) and the reply says so.
- A timeout is reported as `timeout`.
- The chat stays usable: local tools, questions and notes still work.

**Without a catalog** (a deployment where the catalog tools are not available): no catalog request is made;
country, period and our reference notes still answer.

**More searches:** one automatic search per turn (plus at most two cached metadata lists and the details of one
confidently matched item); **One more search** is the customer's explicit choice for the next one. **More details**
and **Show printing figures** are one request each, on their own buttons.

## Numista data (terms)

Catalog records are kept only in short-term memory (`app/agent/memory.py`):
- not in the database, logs, LangSmith traces, the checkpoint or any model input;
- shown with "Source: Numista · N#".

Memory is bounded: 500 chats, 300 items per chat. Records expire on schedule, and a janitor thread purges them.
`tests/test_acceptance.py` checks this with a sentinel string across models, stores, logs, checkpoint and
developer log.

## Models and costs

- `LLM_MODEL_CHOICES`: the allowlist shown to customers, in the form `id|label|capabilities` separated by commas.
- Every role uses `LLM_MODEL` unless the customer chose another allowed model; a role the chosen model cannot do
  (tools, structured output, vision) keeps `LLM_MODEL`. Hidden reasoning is "low" for every call.
- `LLM_USER_DAILY_LIMIT` (default 150): AI model calls one customer may cause per UTC day; the next action is
  refused with a message. Also set a spending limit on the OpenRouter key itself.
- Cost per model call is taken from OpenRouter's usage accounting (`extra_body.usage.include`). If it is missing,
  the cost is "unknown" and the totals are marked incomplete.
- Under each reply: model calls, tokens and cost. `/api/chat/<id>/usage` gives the chat's totals. These are
  stored without content (`chat_usage`) and removed with the chat.

Check the model ids in `.env.example` against the provider before production.

## Observability

Runs are traced in LangSmith when `LANGSMITH_TRACING` is on: one thread per chat, our data only. Developers
(`DEVELOPER_EMAILS`) can download a chat's log (**Load logs**).

Where traces go: an agent environment of the EU workspace (agent addressing), set by `LANGSMITH_ENDPOINT`
(`https://eu.api.smith.langchain.com`), `LANGSMITH_AGENT_ID` and `LANGSMITH_AGENT_ENVIRONMENT`, with the secret
`LANGSMITH_API_KEY`. Both agent settings are needed and `LANGSMITH_PROJECT` must not be set beside them: with half an
address, or an address and a project, the SDK traces nothing (only a warning at start-up). In production these come
from the GitHub environment `production` (variables, `LANGSMITH_API_KEY` a secret) through the deploy workflow.

What appears per message: the `banknote_chat` trace with every graph node, the model calls (OpenRouter, with token
counts), the search agent's and the QA agent's tool calls, and the graph's own tools. The ranking step and the vision
calls run with tracing off (catalog names, photos) and appear only as metadata-only runs (`ranking_agent`,
`vision_read_photo`, `vision_same_note`, tag `metadata_only`): counts, tool names, list numbers, outcomes and time.

### Redaction and privacy of diagnostics (`app/services/redaction.py`)

- **Removed everywhere** (application logs, exception tracebacks, gunicorn logs, developer exports, LangSmith
  traces, the tool calls recorded for diagnostics):
  - API keys, OAuth tokens, codes and state;
  - Authorization headers and cookies, session ids;
  - database URLs and passwords, the values of secret environment variables;
  - e-mail addresses.
  A credential a customer pastes into the chat is redacted there too.
- **Kept**: token counts, model names, costs, durations and request counts. They are diagnostics, not credentials.
- **Developer export** (`app/agent/devlog.py`, format 2): explicit allowlists only (`STATE_FIELDS`, `REF_FIELDS`,
  `RESULT_FIELDS`), never the whole graph state. There is no account id, e-mail or profile: the customer is
  "customer". The export also has the chat's usage totals and sanitized failure records (route and exception type
  only; `app/services/failures.py`, in memory). Transient catalog-derived values (`score`, `side_mismatch`) are left
  out, because a stored 0.0 was misleading.
- **gunicorn**: no access log (nginx logs every request, without query strings or referrers, 8 days at most; a
  second copy with IP addresses and chat paths is not needed). Every handler of the root, gunicorn and Flask loggers
  formats through `RedactingFormatter`. A failed chat request is logged with its route pattern
  (`/api/chat/<chat_id>/messages`), not its path. Validation errors (pydantic) lose the rejected input
  (`input_value=[REDACTED]`): it can be the customer's words or a model's reply.
- **Cross-site requests**: state-changing requests signed in by the session cookie must come from the site's own
  pages (`auth._same_origin`: `Origin`, `Sec-Fetch-Site`); `SameSite=Lax` alone lets other `*.lozhkin.dev` sites
  through. The Android app (Bearer token) is not affected.
- **LangSmith**: the shared client is created at app start with redacting `hide_inputs`, `hide_outputs` and
  `hide_metadata` hooks.
- **nginx**: configured in the infrastructure repository, see [nginx-logging.md](nginx-logging.md).
- **LangSmith retention**: traces are not deleted with a chat or an account (no per-trace deletion here). Keep the
  tracing destination on LangSmith's base (shortest) retention and add no feedback or annotations to customer traces
  (those move a trace to extended retention). The thread id is the chat's random id; nothing in a trace names the
  account.
- **Tests**: `tests/test_redaction.py` checks all of this with synthetic sentinel secrets (never real credentials).

## Tests

- `sh scripts/test-offline.sh`:
  - Docker internal network, an empty `.env`, `BANKNOTEAI_NO_DOTENV=1`;
  - throwaway PostgreSQL;
  - fake HTTP sessions and scripted models.
- `tests/test_acceptance.py` covers the brief's acceptance list.
- `make test`: isolated offline unit tests (`-m "not integration and not llm"`).
- `make test-integration`: the offline end-to-end tests (graph, chat service, web app, database). `tests/conftest.py`
  marks a test `integration` when it uses the `chat`, `fx`, `client`, `pool` or `app` fixture.
- `make test-llm` (`scripts/test-live.sh`): live model tests in `tests/live`, only when invoked, never in CI (they
  skip themselves without `BANKNOTEAI_LIVE_LLM=1`).
  - Only `OPENROUTER_API_KEY` is passed, read from `.env` without printing it; the `.env` itself is hidden.
  - The socket guard still blocks every host except OpenRouter. The catalog is synthetic (no Numista adapter at
    all), the pictures and the QA agent are fakes, and tracing is off.
  - `tests/live/budget.py` limits real requests per day (`LIVE_LLM_DAILY_LIMIT`, default 100; the day is the
    Europe/Berlin calendar day and renews at midnight there) and per run (`LIVE_LLM_RUN_LIMIT`, default 50), both
    from `.env`. A request is counted before it is sent and refused at either limit; the counts, tokens per stage
    and the reported cost are kept in `.live-llm-budget.json` (git-ignored: our numbers only). A spent budget stops
    the run cleanly: tests interrupted by it are reported as stopped by the budget, not as failures, and the run
    exits with code 10 when nothing failed functionally. `make llm-budget` shows the usage; `make
    llm-budget-reset CONFIRM=yes` renews today's allowance (recorded; lifetime statistics kept). Nothing resets a
    budget automatically to get past exhaustion.
    Automatic retries are off (`max_retries=0`). Every update holds a lock file (exclusive creation, so
    concurrent runs wait) and replaces the file atomically. An unreadable or invalid counter, or a lock held too
    long, stops every request (fail closed); only a missing file starts at zero. `tests/test_live_budget.py`
    checks this offline on a temporary file.
  - The tests assert structured results (criteria, objective, hypotheses, request counts), not wording.
