# Operations: limits, quotas, costs, data flow

**Contents:** [Limits at a glance](#limits-at-a-glance) · [Per-action budget](#per-action-budget) ·
[Numista quota](#numista-quota) · [Per-customer daily limits](#per-customer-daily-limits) ·
[Provider quotas](#external-provider-quotas) · [Numista terms](#numista-data-terms) ·
[Models and costs](#models-and-costs) · [Data flow and privacy](#data-flow-and-privacy) ·
[Observability](#observability) · [Tests](#tests)

## Limits at a glance

Six different kinds of limit; they are independent of each other.

| Kind | Where it is set | Value |
|---|---|---|
| Per-action budget (one message or button) | code, `app/services/budget.py` | see [below](#per-action-budget) |
| AI model calls per customer and UTC day | `limits.model_calls.customer_daily` | 150 |
| Shop provider requests per goals run, and per customer and UTC day | code (`goal_agent.MAX_SHOP_REQUESTS`); `limits.shop_searches.customer_daily` | 3 per run; 100 per day |
| Numista requests: monthly allowance of the app, per customer per day | `limits.numista`: `monthly` − `safety_reserve`; `customer_daily` | 2000 − 100; 300 |
| External provider quotas (Numista plan, Tavily credits, OpenRouter credit, key spending limit) | at the provider | provider's terms |
| Live automated tests (developer only) | `limits.live_tests`: `daily`, `per_run` | 100 per Berlin day, 50 per run |

`limits.*` are in `config.yaml` in the repository root, which is part of the image: production runs with exactly these
values, and a change is a commit and a deployment. A developer's `config.local.yaml` may set other values; it is
git-ignored and excluded from images, so it cannot affect production. The app refuses to start with an invalid file.

Environment variables of earlier versions for these limits (`RETIRED_VARIABLES` in `config.py`) have no effect; the app
logs a warning when one is still set.

## Per-action budget

Every graph run and every card action opens a `TurnBudget` (`app/services/budget.py`, a ContextVar every layer
charges). Outside an open budget, real Numista traffic is refused (`NoActiveBudget`).

| Resource | Default per customer action |
|---|---|
| automatic catalogue search | **1**, shared by every tool, plan and fallback; the review step may grant **one** more after an unclear result (`search_flow.follow_up_search`) |
| cold metadata lists (issuers, object types) | 2; each list is then cached in memory for an hour |
| catalogue details | 1 (the preload of one confidently matched item); otherwise only on **More details** |
| printing figures | 0; only on **Show printing figures** (one request) |
| model calls | 8 (the goals agent gets its own share once per message: `MAX_ROUNDS` + `MAX_SHOP_REQUESTS`) |
| tool calls | 12 (goals agent: plus `MAX_ROUNDS` × 2) |
| Wikimedia Commons queries | 6 |
| picture downloads (Commons and catalogue image hosts, for the picture check) | 16 |
| museum source searches (Smithsonian) | 2 |
| photo readings (vision calls) | 2 |
| time | 90 s |

**More details** and **Show printing figures** run with their own budget of one request each (30 s). The lazy
picture enrichment after a list is shown runs with no catalogue requests at all. Paging the chat list, Found or My
photos never calls Numista, OpenRouter, Tavily or Commons: it reads the database only.

**Running answers:** at most two actions (`service.MAX_RUNNING_PER_USER`) per customer at a time, over all chats and
devices; a third is refused with a message.

## Numista quota

`app/services/quota.py`, PostgreSQL tables `api_quota`, `api_quota_family`, `api_quota_user`.

- Every HTTP attempt goes through `MeteredTransport` (`app/integrations/numista_transport.py`) and is reserved
  **before** it is sent, whatever its outcome (success, 404, error, timeout, 429). No retries, no redirects.
- The app stops at `limits.numista.monthly` (2000) minus `safety_reserve` (100) per calendar month in UTC (an
  assumption: the provider's reset rule should be checked). `NUMISTA_USAGE_OFFSET` (`YYYY-MM:N`) adds requests
  made that month outside the counter.
- `limits.numista.customer_daily` (300): requests one customer may cause per UTC day.
- Usage is also counted per request family (search, metadata, details, figures).
- When the counter's store cannot be reached, nothing is sent (fail closed).

**One API key, several counters.** The provider counts per key; the app counts per database. A deployment, a local run
with its own database and a script without `DATABASE_URL` (counted in memory and forgotten at its end, as in a live
evaluation) do not see each other's requests, so together they could pass the monthly allowance while each stays below
its own limit. The `safety_reserve` covers small amounts only. Until the counters are shared:

1. **Requests already made elsewhere:** set `NUMISTA_USAGE_OFFSET=YYYY-MM:N` in the deployment and restart it. N is the
   provider's dashboard total for the month minus this deployment's own count
   (`SELECT used FROM api_quota WHERE provider = 'numista' AND period = 'YYYY-MM'`). It replaces an earlier N of the
   same month: add to it after another evaluation, or compute it again.
2. **Proposed for regular use: split the allowance.** Give every place that uses the key its own `limits.numista.monthly`
   (for example 1800 in production, 200 in the local `config.local.yaml`), so that the sum never passes the plan's
   allowance whatever the counters know, and run evaluations with a persistent local database, never the in-memory
   counter. This needs settings only.
3. **Later, if the split is too coarse:** a command that adds externally made requests to `api_quota` (additive, no
   restart), or a separate key for development if the provider's terms allow a second one with its own allowance (not
   checked). Pointing a development run at the production database only to share its counter is not advised.

**Failures:** 429 or 5xx pauses the catalogue for the process (`rate_limited`) and the reply says so; a timeout is
reported as `timeout`; the chat stays usable (local tools, questions and notes still work).

## Per-customer daily limits

All daily counters live in `api_quota_user` under a keyed pseudonym of the account (`quota.counter_key`:
HMAC-SHA256 with `FLASK_SECRET_KEY`, prefix `p:`), never the Google account id, and only for the current UTC day:
the janitor deletes earlier days. They are not deleted with the account, so removing it and signing in again does not
reset today's limits. A new `FLASK_SECRET_KEY` starts today's counts again (and signs everyone out).

- **AI model calls** (`limits.model_calls.customer_daily`, 150; provider `openrouter`): checked before an action and
  counted after it with the calls it made, so an action may go a few calls over; with at most two running actions
  the overshoot is bounded by two actions' budgets. Then: "You have reached today's limit of AI answers."
- **Shop searches** (`limits.shop_searches.customer_daily`, 100; provider `shop_search`): Tavily
  and OpenRouter web search requests together, reserved atomically before each request. When used up, the customer
  is told to try again tomorrow (midnight UTC) and no other provider is tried in that run. Independently, one goals
  run makes at most 3 provider requests (`goal_agent.MAX_SHOP_REQUESTS`) and 2 history-writer calls
  (`MAX_HISTORY_CALLS`), and a search already made in the chat (same provider, query and country) is not repeated.
- **Numista requests**: `limits.numista.customer_daily`, above.

## External provider quotas

These are set and enforced by the providers, not by the app; the app only reacts to them.

- **Numista:** the plan's monthly allowance (the app's own counter stops earlier, above).
- **OpenRouter:** account credit and a **spending limit on the API key** set in OpenRouter's dashboard. Set one in
  production: it is the only hard cap on model and web search spending. An exhausted key answers 402; for the web
  search this is reported as `provider_quota_exhausted`.
- **Tavily:** credits of the plan (basic depth: 1 credit per search). HTTP 432/433 → `provider_quota_exhausted`;
  401 → `provider_unavailable`; 429, 5xx or a timeout → `temporary_failure`.
- **Wikimedia Commons:** no key; requests carry a User-Agent with the app's name and contact
  (`COMMONS_USER_AGENT`), as its API etiquette asks.
- **Smithsonian Open Access:** an api.data.gov key (`SMITHSONIAN_API_KEY`); any error gives no finds, never a failed
  search.

There is no automatic fallback between the shop providers: the goals agent reads the outcome and decides.

## Memory

Production runs one worker with 8 threads in 512 MB. The largest single use is decoding a picture, so:

- every photo and downloaded picture is decoded in one thread, one at a time (`app/domain/images.py` `decode`), and a
  JPEG at the smallest scale that is large enough (`shrink`);
- a photo has at most 24 megapixels, WebP and CMYK 12 (their decoders hold several copies); a downloaded picture at most
  12 megapixels and 4 MB, counted while it arrives (`app/agent/picture_check.py`);
- photos are decoded only for an action that may run: the limit of parallel actions, the step and the daily allowance
  come first.
- an upload is held in memory once, never in `/tmp` (`UploadRequest` in `app/__init__.py`): that is memory too, and only
  64 MB. A request has at most two photos of 8 MB;
- the reduced photos kept for the comparison take at most 40 MB together (`vision.RecentPhotos`);
- the image sets glibc's `MALLOC_*` variables, so that freed memory goes back at once instead of staying with each thread.

Measured on the real server (gunicorn, production's limits: 512 MB, one CPU, `/tmp` of 64 MB; only the model was a fake)
with three rounds of eight simultaneous uploads of two 24-megapixel photos each: at most 470 MB in use, and about 200 MB
afterwards. Without the settings above the server was killed in the first or the third round.

## Numista data (terms)

Catalogue records are kept only in short-term memory (`app/agent/memory.py`): one hour without activity in the chat,
at most 500 chats and 300 items per chat, purged by a janitor thread every 5 minutes. Not in the database, logs,
LangSmith traces, the checkpoint or any model input, except the name, years and Pick/KM number allowed by D27
([decisions.md](decisions.md)). What is persisted is the N# with its link (`search_results.numista_id`, `url`), shown
as "Source: Numista · N#". Numista's issuer and object type lists are cached in memory for an hour.
`tests/test_acceptance.py` checks this with a sentinel string across models, stores, logs, checkpoint and developer
log.

## Models and costs

- `LLM_MODEL_CHOICES`: the allowlist shown to customers, `id|label|capabilities` entries separated by `;`
  (capabilities `tools`, `structured`, `vision`). The default model (`LLM_MODEL`) is always allowed.
- Every role uses `LLM_MODEL` unless the customer chose another allowed model; a role the chosen model cannot do
  (tools, structured output, vision) keeps `LLM_MODEL`. Hidden reasoning is "low" for every call.
- Cost per model call is taken from OpenRouter's usage accounting (`usage.include`). If it is missing, the cost is
  "unknown" and the totals are marked incomplete. Provider web searches are counted separately (`web_searches`:
  the OpenRouter web plugin with its cost, Tavily in credits).
- The developer log shows per role which provider served the calls, and the cached and reasoning tokens where they are
  reported ([agents.md](agents.md#usage-tokens-and-costs)). A call billed for far less input than usual, by another
  provider, is a sign that this provider ignored the schema (D45).
- Under each reply: model calls, tokens and cost. `GET /api/chat/<id>/usage` gives the chat's totals. These are
  stored without content (`chat_usage`) and removed with the chat.

`prompts.version` in `config.yaml` selects the prompts ([prompts.md](prompts.md)). An unknown version or a broken file stops the start.

Check the model ids in `.env.example` against the provider before production.

## Data flow and privacy

What leaves the server, what comes back, what is kept and for how long. The customer-facing text is the Privacy
Policy (`app/templates/privacy.html`, `/privacy`).

### Sent to external services

| Recipient | What is sent | Never sent |
|---|---|---|
| **OpenRouter** (and the model provider it routes to) | the customer's recent messages (earlier ones shortened), our criteria, hypotheses, scores and list numbers; photos of a search by photo (at most two, ≤1280 px JPEG, EXIF removed); for the picture check the photos and up to 6 Commons pictures (640 px); for ranking the name, years and Pick/KM number of catalogue results; for history texts our own identification; for the offer check the titles and snippets of the pages found, with our identification | account id, name, e-mail; the Numista N#, record links, catalogue descriptions or pictures |
| **OpenRouter web search (Exa engine)** | shop search words (below) | as above |
| **Tavily** (if configured) | shop search words and the profile country | as above |
| **Numista** | search parameters: issuer code, years, face value and currency words, catalogue number, a few title words from our evidence or the place the customer named; the API key | account data, messages, photos |
| **Wikimedia Commons** | short search phrases from our identification, and the ranking model's searches (name, years, Pick/KM) | account data, messages, photos, N# |
| **Smithsonian Open Access** (if configured) | the same short phrases as for Commons, from our own data | as above |
| **LangSmith** (if tracing is on) | see [Observability](#observability) | photos, keys, e-mails |

**OpenRouter routing and retention.** The application's requests set no provider routing or data-retention options
(`app/agent/llm.py`): OpenRouter chooses the model provider. Restrictions such as a data policy, a provider allowlist
or zero data retention can also be set outside the code, in the OpenRouter account, workspace or API key settings.
Those settings are not visible from this repository and have to be checked in the OpenRouter account.

**Shop search words** are built by the server from permitted fields only (`offers.ShopFacts.query`): issuer, face
value, a currency spelling, the year (or none), the Pick/KM number when the catalogue record confirms it,
"banknote"/"coin" and the purchase words of the profile country. The model chooses among strategy options, never the
words. Pages that come back are untrusted: they are checked by rules and one model call before anything is shown,
and the agents get only fields we computed (sites, matched facts, reason codes), never page text.

**Retrieved from open sources:** Wikimedia Commons pictures (link, author, licence) and, with a key, Smithsonian
Open Access CC0 pictures and museum facts (cached in memory for a day). Both may be saved with a result. Pictures are
loaded by the customer's browser or app directly from their hosts. *Historical:* Europeana was a second source until
20 Dec 2026; results saved from it still show their pictures and credit (`app/agent/schemas.py`), but it is no
longer searched.

### Kept only in memory (this process)

| Data | Lifetime |
|---|---|
| Numista records and lists | one hour without activity (records per chat; lists per process) |
| reduced photos for the picture check (`vision.RecentPhotos`) | at most one hour, 4 per chat, 200 chats; forgotten with the chat |
| shop search candidates (`ShortTermMemory.keep`) | as the chat's catalogue data |
| Android sign-in codes, one-tap nonces | 2 and 10 minutes |
| sanitized failure records (route, exception type) | until restart; 20 per chat, 500 chats |
| open-source answers | one day |

A restart forgets all of it.

### Stored in PostgreSQL (`app/db.py`)

| Table | Content |
|---|---|
| `users` | Google account id, name, e-mail, created and last seen |
| `chats`, `messages` | the chat, its title (the first description, shortened), criteria, our messages and the customer's |
| LangGraph checkpoint tables | the chat's graph state (messages, what was read from photos, history texts, shown shop offers) |
| `search_results` | every result shown: N#, link, our scores, our model's title and texts, Commons/museum pictures; `visible` = Found |
| `user_preferences` | model, Save my photos, timezone, profile country |
| `chat_usage` | per message, also a failed one: counts, tokens, durations, model and provider names, costs, prompt version; no content |
| `chat_photos` | only with **Save my photos** (off by default): the reduced JPEG (≤1280 px, no EXIF) |
| `app_tokens` | SHA-256 of each Android token, with name and e-mail; 90 days after the last use |
| `api_quota*` | aggregate Numista counters; pseudonymous per-customer daily counters |
| `user_tool_settings` | legacy switches, no longer applied; deleted with the account |

Saved photos are served only to their owner (`GET /api/chat/<id>/photos/<photo_id>`, `?size=thumb` for a ≤320 px
version made on request and never stored).

### Deletion

- **Delete a chat:** messages, checkpoint, results, usage records, saved photos and its short-term memory. With
  "keep in Found" only its Found items and a stub with the title stay, until they are removed in Found.
- **Clear all data in the account:** every chat (also stubs), Found, saved photos, usage records and settings. The
  account and Android sign-ins stay.
- **Remove my account:** every Android token and one-time sign-in code first, then all of the above and the `users` row. A website session is a
  signed cookie, so each request checks that its account still exists (`app/auth.py`): the other browsers are signed out,
  also when the customer has signed in again since. A session without the account's date (`since`, from a version before
  this check) is signed out too: that customer signs in once more. Only a sign-in makes a `users` row, and no chat is opened and
  nobody signs in while an account is being removed.
- **Not deleted** with a chat or the account: today's pseudonymous daily counters (gone after the UTC day),
  LangSmith traces (the plan's retention), nginx logs (see [nginx-logging.md](nginx-logging.md)).

## Observability

Runs are traced in LangSmith when `LANGSMITH_TRACING` is on: one `banknote_chat` trace per message, one thread per
chat (the chat's random id; nothing in a trace names the account). Developers (`DEVELOPER_EMAILS`) can download a
chat's developer log (**Load logs**). Both name the prompt version (`prompt_version`): the metadata of each trace and
of the metadata-only vision runs, and each turn of the log ([prompts.md](prompts.md)).

Where traces go: an agent environment of the EU workspace, set by `LANGSMITH_ENDPOINT`
(`https://eu.api.smith.langchain.com`), `LANGSMITH_AGENT_ID` and `LANGSMITH_AGENT_ENVIRONMENT`, with the secret
`LANGSMITH_API_KEY`. Both agent settings are needed and `LANGSMITH_PROJECT` must not be set beside them: with half an
address, or an address and a project, the SDK traces nothing (only a warning at start-up). In production these come
from the GitHub environment `production` through the deploy workflow.

What appears per message: every graph node, the model calls (with token counts) and the tool calls of the search,
review, goals and QA agents, so also the customer's words, history texts and the page titles the offer check reads.
The ranking step and the vision calls run with tracing off (catalogue names, photos) and appear only as
metadata-only runs (`ranking_agent`, `vision_read_photo`, `vision_same_note`, tag `metadata_only`): counts, tool
names, list numbers, outcomes and time.

### Redaction and privacy of diagnostics (`app/services/redaction.py`)

- **Removed everywhere** (application logs, exception tracebacks, gunicorn logs, developer exports, LangSmith
  traces, the tool calls recorded for diagnostics): API keys, OAuth tokens, codes and state; Authorization headers
  and cookies, session ids; database URLs and passwords, the values of secret environment variables; e-mail
  addresses. A credential a customer pastes into the chat is redacted too. Other personal details a customer types
  are not.
- **Kept**: token counts, model names, costs, durations and request counts.
- **Developer export** (`app/agent/devlog.py`, format 2): explicit allowlists only (`STATE_FIELDS`, `REF_FIELDS`,
  `RESULT_FIELDS`), never the whole graph state; no account id, e-mail or profile (the customer is "customer"); the
  chat's usage totals and sanitized failure records (`app/services/failures.py`). Also from the command line:
  `python -m app.agent.devlog <chat id>` in the app container.
- **gunicorn**: no access log (nginx logs every request, without query strings or referrers). Every handler formats
  through `RedactingFormatter`; a failed chat request is logged with its route pattern, not its path; validation
  errors lose the rejected input.
- **Cross-site requests**: state-changing requests signed in by the session cookie must come from the site's own
  pages (`auth._same_origin`: `Origin`, `Sec-Fetch-Site`). The Android app (Bearer token) is not affected.
- **LangSmith**: the shared client is created at app start with redacting `hide_inputs`, `hide_outputs`,
  `hide_metadata` and `anonymizer` hooks (the last also covers an error's message and traceback). A metadata-only run
  records only the type of its error (`redaction.metadata_run`). Traces are not deleted with a chat or an account; keep the destination on the base
  (shortest) retention and add no feedback or annotations to customer traces (those extend retention).
- **nginx**: configured in the infrastructure repository, see [nginx-logging.md](nginx-logging.md).
- **Tests**: `tests/test_redaction.py` checks this with synthetic sentinel secrets.

## Tests

- `make test` (everything), `make test-unit` and `make test-integration` run `scripts/test-offline.sh`: an internal Docker network without a route
  out, an empty `.env` and `BANKNOTEAI_NO_DOTENV=1`, no `config.local.yaml` (`BANKNOTEAI_NO_LOCAL_CONFIG=1`), a throwaway PostgreSQL in memory, fake HTTP sessions and
  scripted models. `make test-unit` is `-m "not integration and not llm"`; `make test-integration` is `-m integration`
  (`tests/conftest.py` marks a test `integration` when it uses the `chat`, `fx`, `client`, `pool` or `app` fixture).
- `tests/test_acceptance.py` covers the brief's acceptance list.
- `make test-llm` (`scripts/test-live.sh`): live model tests in `tests/live`, only when invoked, never in CI (they
  skip themselves without `BANKNOTEAI_LIVE_LLM=1`). **They cost money.**
  - Only `OPENROUTER_API_KEY` (and `LLM_MODEL`) are passed, read from `.env` without printing them; the `.env` itself
    is hidden. The socket guard blocks every host except OpenRouter. The catalogue is synthetic, the pictures and the
    QA agent are fakes, and tracing is off.
  - `tests/live/budget.py`: requests per day (`limits.live_tests.daily`, 100; the Europe/Berlin calendar day)
    and per run (`limits.live_tests.per_run`, 50). A request is counted before it is sent and refused at either
    limit; counts, tokens per stage and the reported cost are kept in `.live-llm-budget.json` (git-ignored). A spent
    budget stops the run cleanly (exit code 10 when nothing failed functionally). `make llm-budget` shows the usage;
    `make llm-budget-reset CONFIRM=yes` renews today's allowance (recorded). Retries are off (`max_retries=0`);
    an unreadable counter or a lock held too long stops every request (fail closed). `tests/test_live_budget.py`
    checks this offline.
  - `make test-llm-extended GROUP=<visual|historical|territories|ambiguous|denominations|discovery|dialogue>`: the
    extended scenarios (`tests/live/extended/README.md`), within the same budget.
  - The tests assert structured results (criteria, objective, hypotheses, request counts), not wording.
