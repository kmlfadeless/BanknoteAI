# BanknoteAI

A chat assistant that helps people identify a **banknote or coin** from what they remember or can read on it
(country, value, currency, years, inscriptions, a catalogue number) or from one or two photos. It shows matching
catalogue entries with pictures and sources, says how sure each match is, and on request tells the item's history
and looks for shop offers. English only.

**Contents:** [Purpose](#purpose-and-users) · [Capabilities](#main-capabilities) ·
[Website and Android app](#website-and-android-app) · [Tech stack](#tech-stack) · [Architecture](#architecture) ·
[AI agents and tools](#ai-agents-and-tools) · [Getting started](#getting-started-locally) ·
[External services](#external-services) · [Configuration](#configuration) · [Tests](#tests) ·
[Privacy](#privacy-and-data-handling) · [Limitations](#known-limitations) · [More documentation](#more-documentation) ·
[License](#license)

## Purpose and users

- **Problem:** catalogues such as Numista are searched with exact fields and numbers, which a person holding an
  unknown note usually does not have. "A German note from 1923" or "it says Banco Nacional" is not a catalogue query.
- **Who it is for:** people who inherited or found notes and coins, beginner collectors, and anyone who wants to
  know what an item is before looking at marketplaces.
- **What the agent does:** it works out the issuer, period and currency, asks one question when the answer would
  change the search, chooses how to search the catalogue, ranks the results by evidence and explains them. It does
  not just run a keyword search.

## Main capabilities

1. Sign in with Google, then **New chat** → **Banknote** or **Coin** (optionally tick **Tell me about its history**
   and/or **I want to buy one**) → **Modern**, **Historical** or **Unknown**.
2. Send one or two photos (front and back: choose them, drag and drop, or paste an image), describe the item in your
   own words or by its catalogue number (P-222, KM# 123, N# 201951), or do both in one message.
3. The result list shows each match with pictures and how sure the agent is (strong, tentative, ambiguous, weak).
   **Confirm match** keeps it in **Found**; **Not this one** says it is not yours; **More details** shows the
   catalogue's description; **History** and **Where to buy** ask the assistant for the item's story and checked shop
   offers; an AI suggestion without a catalogue record has **Check in catalog**.
4. Ask about the results ("which one is older?"), add details, or say "none of these". **One more search** offers
   another way to search.
5. **Found** and **My photos** (only with **Save my photos** on, off by default) are paged, 20 per page; the chat
   list loads 10 chats at a time.
6. **Settings:** the AI model (two allowed models), **Save my photos**, the timezone, and your country (where shop
   offers are searched; Germany by default); **Clear all data in the account** and **Remove my account**. Under
   each reply: model calls, tokens and cost.

Worked examples: [docs/examples.md](docs/examples.md).

## Website and Android app

- **Website:** https://banknote.lozhkin.dev is deployed from the `main` branch: GitHub Actions
  (`.github/workflows/deploy.yml`) builds, tests and deploys every push to `main`. Only the
  publishing job may write packages: it pushes the tested image and runs none of the repository's code. Publishing and
  deploying run only in this repository (`kmlfadeless/BanknoteAI`); a copy elsewhere, such as a fork, builds, tests
  and checks the start-up only. Work on another branch reaches the site only once it is merged into `main` and that
  deployment has succeeded.
- **Android app:** a separate Kivy repository (`BanknoteAI-mobile`). It has no logic of its own: it calls this
  backend's `/api/` routes with a Bearer token, so search, limits and data rules stay on the server. The APK is
  offered on `/mobile-app`. API contract and sign-in: [docs/mobile-app.md](docs/mobile-app.md).

## Tech stack

| Layer | Used |
|---|---|
| Web | Flask, Jinja templates and plain JavaScript (`app/templates/`, `app/static/`), gunicorn |
| Agents | LangGraph (dialogue graph, PostgreSQL checkpointer), LangChain (`@tool`, `bind_tools`, `create_agent`, middleware) |
| Models | OpenRouter (OpenAI-compatible API): a default model plus an allowlist the customer chooses from |
| Data | PostgreSQL 17 (psycopg 3); without `DATABASE_URL` everything is kept in memory |
| Images | Pillow, OpenCV (local photo comparison) |
| External data | Numista API, Wikimedia Commons, optionally Smithsonian Open Access, Tavily and OpenRouter web search |
| Observability | LangSmith (optional), redacted logs, a developer log per chat |
| Delivery | Docker, Docker Compose locally, GitHub Actions → GHCR → VPS behind nginx (read-only container, uid 10001) |

## Architecture

```mermaid
flowchart LR
    U["Browser or Android app"] -->|"HTTPS, /api/"| F["Flask app (gunicorn, Docker)"]
    F --> G["LangGraph dialogue graph"]
    G --> L["Program logic: countries, periods, evidence ranking, quotas, budgets"]
    G --> A["Tool-calling agents: search, ranking, review, goals, QA"]
    A --> R["Tool registry: permissions, turn budget"]
    R --> N["Numista API"]
    R --> C["Wikimedia Commons"]
    R --> W["Tavily or OpenRouter web search"]
    G --> O["OpenRouter models"]
    G --> M["Short-term memory: catalogue records, one hour"]
    F --> P[("PostgreSQL: chats, Found, checkpoints, counters")]
    G -.-> S["LangSmith traces (optional)"]
```

One graph run is one customer action (a button or a message). Buttons go to program-logic nodes without any model
call; text goes to one structured model call that reads the intent and the details. Later routers decide by phase,
intent, the dialogue policy (ask one question, search, give an overview, or explain why there is not enough) and the
search outcome. The full graph: [docs/agent-graph.md](docs/agent-graph.md).

**Memory.** Short-term: catalogue (Numista) records live only in process memory per chat and expire after an hour
without activity (`app/agent/memory.py`), as Numista's terms require. Long-term: PostgreSQL keeps each chat's graph
state (thread id = chat id), messages, results shown (Found = the visible ones), saved photos (only with **Save my
photos**), usage records and preferences; of a catalogue record only its N# and link (`app/db.py`).

**Knowledge base (agentic RAG).** `app/knowledge/data/` holds our own sourced notes (countries and historical
issuers with names in many scripts, issuer and currency notes, themes, motif notes). The search agent decides when to
consult them; a hybrid retriever (aliases, fuzzy match, BM25, character n-grams, rank fusion) answers. Small by
design: the absence of a note is never evidence. Details: [docs/tools.md](docs/tools.md#retrieval).

**Error handling.** Numista 429/5xx and timeouts pause the catalogue and the reply says so; the request counter
refuses traffic when its store is unavailable (fail closed); a tool error or refusal goes back to the model as an
observation; a failed ranking keeps the local order; a failed photo reading is an unread photo, not a failed chat;
actions on an older list are refused; every request gets an answer the page can show.

## AI agents and tools

Most of the work is fixed program logic. At five points the graph hands a decision to a **tool-calling agent**, each
with a fixed tool group that the server checks on every call:

| Agent | Decides |
|---|---|
| Search | consult reference notes, which catalogue search to run, ask the customer, or stop |
| Ranking | compare with the photo, look for free pictures, the final order with reasons |
| Review | after an unclear search: one more search, one question, or show the results |
| Goals | history texts and shop searches (provider, strategy), when to stop |
| QA | answers questions about the listed results, with the same history and shop tools |

**One function call, end to end** (`app/tools/builtin.py`): the model sees the docstring and argument schema of
`search_catalog(option)`, answers `{"name": "search_catalog", "args": {"option": 1}}`; `registry.call` checks the
permission, charges the turn's budget, validates the arguments and runs the tool with the run's context in
LangChain's `config` (which the model can neither see nor set); the result goes back as a `ToolMessage`.

- Agents, their decisions and what Python enforces: [docs/agents.md](docs/agents.md)
- The graph, routing, state and database: [docs/agent-graph.md](docs/agent-graph.md)
- Tools, registry, plugins, retrieval: [docs/tools.md](docs/tools.md)

**What models see.** Our own data: the customer's words, our hypotheses, scores and list numbers. From a catalogue
record only the item's name, years and Pick or KM number, and only where needed (decision D27 in
[docs/decisions.md](docs/decisions.md)); never the Numista N#, a record link or any other field.

## Getting started locally

Requirements: Docker, GNU Make (Git Bash on Windows), an OpenRouter key and a Google OAuth client.

```sh
cp .env.example .env      # fill in the keys (never commit .env)
# optional: your own limits in config.local.yaml, see Configuration
make start                # web + PostgreSQL in Docker, http://localhost:5000
make help                 # every command
```

Without `OPENROUTER_API_KEY` the chat pages say the assistant
is not configured. `FLASK_SECRET_KEY` must be at least 32 random characters: with none, a short one or the placeholder of `.env.example`
the app starts only with `FLASK_DEBUG=1` (or in tests). The local app answers on this computer only (`127.0.0.1`).

### Commands

| Command | What it does |
|---|---|
| `make start` | builds and starts the app with PostgreSQL |
| `make stop` | stops both; the database volume stays |
| `make restart` | stops, then starts them: a changed `.env`, `config.local.yaml` or Compose file applies |
| `make logs`, `make build` | follow the app's logs; build the images without starting |
| `make test-image` | builds the test image. **Every command below needs it**, except where noted; build it again after a dependency change |
| `make test` | the complete offline test suite |
| `make test-unit`, `make test-integration` | one half of it |
| `make review` | every quality and security check, without the tests; changes no file |
| `make lint`, `make typecheck`, `make secrets`, `make quality-report`, `make audit` | the checks of `make review` one by one (`typecheck` is a part of `lint`; `secrets` needs only Gitleaks or Docker) |
| `make lint-fix` | lets Ruff change what it can fix safely |
| `make hooks`, `make hooks-run` | install the pre-commit hooks once per clone; run them on all files (need uv, not the test image) |
| `make api-fixtures` | writes made-up responses of the JSON API to `tests/fixtures/api`, for the Android app's tests |
| `make knowledge` | validates the reference data and builds the retrieval index, offline |
| `make lock` | updates `uv.lock` after a change in `pyproject.toml` (uv runs in Docker, not in the test image) |
| `make renovate-check` | validates `.github/renovate.json5` with Renovate's own image (needs the network, not the test image) |
| `make test-llm`, `make test-llm-extended`, `make llm-budget`, `make llm-budget-reset`, `make compare-prompts` | live model tests, see [Tests](#tests). **The first two cost money** |

### Dependencies

Python packages are declared in `pyproject.toml` and locked with hashes in `uv.lock` ([uv](https://docs.astral.sh/uv/)):
production (`dependencies`), development (the `dev` group: pytest and the analysis tools) and optional embeddings (the `e5` extra). Docker
installs them, so uv is not needed on your computer:

```sh
make lock                                    # after editing pyproject.toml; keeps the other versions
make lock ARGS="--upgrade-package certifi"   # upgrade one indirect package
make build test-image                        # rebuild the images with the new lock
```

Direct dependencies are pinned with `==`: change the version in `pyproject.toml`. A build fails when `uv.lock` does not
match it. In the images the packages are in `/opt/venv`, outside `/app`, because Docker Compose mounts the repository
over `/app`. With uv installed, `uv sync` creates a local `.venv` for an editor; Docker never uses it.
The git hooks have their own `.venv-hooks`.

Renovate proposes updates of the packages, images and actions as pull requests; nothing is merged automatically. How it
works and the GitHub settings it needs: [docs/dependencies.md](docs/dependencies.md).

## External services

| Service | Needed for | Required? |
|---|---|---|
| Google OAuth | sign-in (website and Android app) | yes |
| OpenRouter | every model call; also its web search for shop offers | yes (without it the chat is off) |
| Numista API | the catalogue | no: without a key, made-up "Demo Republic" items are used |
| Wikimedia Commons | free pictures of the results (no key) | used automatically |
| Smithsonian Open Access | museum pictures and records | no: only with `SMITHSONIAN_API_KEY` |
| Tavily | one of the two shop search providers | no: without it the agent has OpenRouter's web search only |
| LangSmith | tracing | no |
| PostgreSQL | persistence | locally via Docker Compose; without `DATABASE_URL`, memory only |

## Configuration

Two places, both read and checked by `config.py` when the app starts:

- **`config.yaml`**: the limits and the prompt version, the same values production runs with. It is part of the image,
  so a change is a commit and a deployment. For your own values create `config.local.yaml` (git-ignored, never in an
  image) with only the settings to change. A missing, unknown or invalid setting stops the app.
- **Environment variables**: keys, addresses and switches (`.env.example`, table below). In production they come from
  GitHub secrets and variables through the deploy workflow; empty ones are not written, so the defaults apply.

| `config.yaml` | Value | Meaning |
|---|---|---|
| `prompts.version` | 1.0.0 | version of the model prompts ([docs/prompts.md](docs/prompts.md)) |
| `limits.numista.monthly`, `.safety_reserve` | 2000, 100 | the app stops Numista requests at monthly − reserve per calendar month (UTC) |
| `limits.numista.customer_daily` | 300 | Numista requests one customer may cause per UTC day |
| `limits.model_calls.customer_daily` | 150 | AI model calls one customer may cause per UTC day |
| `limits.shop_searches.customer_daily` | 100 | shop provider requests (Tavily and OpenRouter web search together) per customer and UTC day |
| `limits.live_tests.daily`, `.per_run` | 100, 50 | developers' live model tests: requests per Europe/Berlin day and per run |

| Variable | Default | Meaning |
|---|---|---|
| `LLM_MODEL`, `LLM_MODEL_CHOICES` | `google/gemini-3.8-flash`; one Claude Haiku entry | default model; models a customer may choose (`id\|Label\|capabilities`, `;`-separated) |
| `NUMISTA_USAGE_OFFSET` | empty | `YYYY-MM:N`: requests made that month outside the app's counter |
| `DATABASE_URL` | empty (memory) | PostgreSQL connection |
| `DEVELOPER_EMAILS` | empty | accounts that may download a chat's developer log |
| `LANGSMITH_*` | tracing off | see [docs/operations.md](docs/operations.md#observability) |

Limits, quotas and costs in detail: [docs/operations.md](docs/operations.md).

## Tests

Offline (no keys, no network, no cost). Build the test image once:

```sh
make test-image           # builds banknoteai-test (needs the network for the packages)
make test                 # everything: unit and integration tests
make test-unit            # only the unit tests: no graph run, service, web app or database
make test-integration     # only graph, chat service, web app and a throwaway PostgreSQL
```

All run `scripts/test-offline.sh`: the container is on an internal Docker network without a route out, the `.env`
is hidden behind an empty file, a throwaway PostgreSQL runs in memory, models are scripted and HTTP sessions are
fakes; `tests/conftest.py` also blocks every outbound socket. CI (`deploy.yml`) runs the same
script as `make test`, on the production image plus the development packages, tests and scripts (the Dockerfile's
`test` stage). The production image has the app only.

**Code quality.** `make review` runs all checks. Blocking, here and in CI: `make lint` (Ruff, duplicated code, types,
configuration and prompt files) and `make secrets` (Gitleaks). Only reported: `make quality-report` (complexity, module
size, possibly unused code) and `make audit` (known vulnerabilities). `make hooks` installs pre-commit hooks with the
fast ones. Checks, rules and the CI jobs: [docs/code-quality.md](docs/code-quality.md).

**Live model tests (optional, they cost money).** `make test-llm` (`scripts/test-live.sh`) sends real requests to
OpenRouter with the key from `.env`; nothing else is reachable (synthetic catalogue, no Numista, Commons, Google or
LangSmith). They run only when invoked, never in CI, within their own budget: `limits.live_tests` in
`config.yaml` (100 requests per Europe/Berlin day, 50 per run), counted in the git-ignored
`.live-llm-budget.json`. `make llm-budget` shows usage, tokens and the reported cost; `make llm-budget-reset
CONFIRM=yes` renews today's allowance by hand. `make test-llm-extended GROUP=<group>` runs the extended scenario
groups (`tests/live/extended/README.md`); `make compare-prompts` compares prompt versions from its reports, offline
([docs/prompts.md](docs/prompts.md)). This budget is separate from the application's per-customer limits.

## Privacy and data handling

- **Sent to OpenRouter** (and the model provider it routes to): the customer's recent messages, our hypotheses and
  list numbers, photos for a search by photo (reduced to at most 1280 px, re-encoded as JPEG without EXIF), and for
  ranking the name, years and Pick/KM number of catalogue results. Never the account, name or e-mail.
- **Sent to Numista:** search parameters only (issuer, years, face value, catalogue number, a few search words).
- **Sent to shop search providers** (only when buying is a goal or asked for): search words built by the server from
  our identification; page titles and snippets they return are checked by one model call.
- **Kept only in memory:** catalogue records (one hour of inactivity), reduced photos for the picture check (one
  hour), shop search candidates; never in the database, logs or model input beyond D27.
- **Stored:** account (Google id, name, e-mail), chats, results and Found, settings, usage records without content,
  photos only with **Save my photos** (off by default). Deleting a chat, **Clear all data in the account** and
  **Remove my account** delete them; LangSmith traces and today's pseudonymous counters are not deleted with the
  account.
- **Logs and traces** are redacted (keys, tokens, e-mails); the ranking and photo steps are traced as metadata only.

Full data flow, retention and deletion: [docs/operations.md](docs/operations.md#data-flow-and-privacy). The
customer-facing text is the website's Privacy Policy (`/privacy`).

## Known limitations

- **Catalogue coverage:** one automatic Numista search per message (at most one more after an unclear result) on the
  free plan's monthly allowance; one page of results may not cover everything, and the reply says so. Without a
  Numista key only demo items exist.
- **Visual comparison:** the local photo comparison (OpenCV) and the model's picture check help order results, but
  matching pictures do not prove the year or the variant; blurred or partial photos read poorly.
- **LLM errors:** our identification and AI suggestions are hypotheses and can be wrong; only a catalogue record
  confirms an item. The server validates model output, but wording and judgement can still be off.
- **Web search quality:** shop offers depend on what Tavily or Exa return; pages are checked by rules and one model
  call, so a relevant offer may be missed and prices are shown only as the page states them.
- **No evaluation report** (Ragas or DeepEval) measures answer quality yet; no answer ratings or learning from
  feedback.
- **Single process:** one gunicorn worker (short-term memory and sign-in codes live in that process).
- English only.

**Possible improvements:** an evaluation set with a Ragas or DeepEval report; answer ratings used to tune prompts; a
larger knowledge base with embeddings (e5, prepared as the `e5` extra in `pyproject.toml`, not measured).

## More documentation

| Document | Content |
|---|---|
| [docs/agents.md](docs/agents.md) | the five agents, what they decide, what Python enforces |
| [docs/agent-graph.md](docs/agent-graph.md) | LangGraph graph, routing, state, database, developer log |
| [docs/tools.md](docs/tools.md) | tools, registry, plugins, retrieval |
| [docs/prompts.md](docs/prompts.md) | prompt versions: select, add, compare |
| [docs/images.md](docs/images.md) | search by photo |
| [docs/operations.md](docs/operations.md) | limits, quotas, costs, data flow and privacy, observability, tests |
| [docs/mobile-app.md](docs/mobile-app.md) | the Android app's API contract and sign-in |
| [docs/nginx-logging.md](docs/nginx-logging.md) | reverse proxy logging |
| [docs/examples.md](docs/examples.md) | common use cases |
| [docs/code-quality.md](docs/code-quality.md) | static analysis: checks, hooks, rules, choice of tools |
| [docs/dependencies.md](docs/dependencies.md) | Renovate: update rules, approvals, GitHub setup |
| [docs/decisions.md](docs/decisions.md) | decision records |
| [docs/features-and-limitations.md](docs/features-and-limitations.md) | what the app does, and what it does not do |

## License

Copyright (c) 2026 Kostiantyn Lozhkin. All rights reserved. The repository is public, but this is proprietary,
source-available code, **not open source**: see [`LICENSE`](LICENSE). The source code is available for portfolio review
and professional evaluation only; any reuse, modification, redistribution, deployment, or commercial or non-commercial
use requires prior written permission (contact: kostiantyn@lozhkin.dev). Statutory exceptions and the rights the GitHub
Terms of Service give GitHub users are not affected.

Third-party material keeps its own terms: Google's Material Icons in `app/templates/_icons.html` are under the
[Apache License 2.0](app/templates/LICENSE-MaterialIcons.txt), and the Python dependencies in `uv.lock` under their own
licenses.
