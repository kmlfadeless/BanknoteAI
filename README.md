# BanknoteAI

A chat assistant that helps people identify a **banknote or coin** from what they remember or can read on it
(country, value, currency, years, inscriptions, a catalog number) or from one or two photos. It shows matching
catalog entries with pictures, museum records and sources, and says how confident each match is.
Live at https://banknote.lozhkin.dev (web) and as an Android app ([docs/mobile-app.md](docs/mobile-app.md)).

- **Problem:** catalogs such as Numista are searched with exact fields and numbers, which a person holding an
  unknown note usually does not have. "A German note from 1923" or "it says Banco Nacional" is not a catalog query.
- **Who it is for:** people who inherited or found notes and coins, beginner collectors, and anyone who wants to
  know what an item is before searching marketplaces. English only.
- **What the agent does:** it works out the issuer, period and currency, asks one question when the answer would
  change the search, chooses how to search the catalog (one automatic catalog search per message), ranks the
  results by evidence and explains it. It does not just run a keyword search.

## Using it

1. Sign in with Google, then **New chat** → **Banknote** or **Coin** → **Modern**, **Historical** or **Unknown**.
2. Describe the item in your own words or type its catalog number (P-222, KM# 123, N# 201951), or click
   **By photo** and send one or two photos (the front and the back).
3. The list shows each result with its pictures and how sure the agent is (strong, tentative, ambiguous, weak).
   **Confirm match** keeps it in **Found** (one result: **Not this one** says it is not yours); **More details** shows
   the catalog's description; **History** and **Where to buy** ask the assistant for the item's story and shop
   offers; an AI suggestion without a catalog record has **Check in catalog**. Tick **Tell me about its history**
   or **I want to buy one** at the start of a chat, and the assistant does this by itself.
   How the agents decide: [docs/agents.md](docs/agents.md).
4. Ask about the results ("which one is older?"), add details, or say "none of these". **One more search**
   offers another way to search.
5. **Settings:** the AI model (two to choose from), **Save my photos** (off by default) and your country (where
   shop offers are searched; Germany by default). The **Help** page has
   examples; under each reply: the model calls, tokens and cost.

### A short demonstration

| Step | You | What happens |
|---|---|---|
| 1 | New chat → Banknote → Modern, then "Ukrainian 100 hryvnias 2014" | One LLM call reads the message; local code resolves Ukraine and the year; the model proposes hypotheses; the search agent chooses one catalog request; the results are ranked by evidence, and the 100 hryvnia note of the right years comes first, with Wikimedia Commons pictures. |
| 2 | "which one is older?" | The QA agent answers with its tools (`get_identification`, `compare_identifications`), from our own identification of the listed items, never from catalog text. |
| 3 | New chat → Banknote → Unknown → **By photo**, then the front and the back | One vision call per photo reads country, value, years and inscriptions; the readings become the description; the search runs as above, and the ranking agent compares the photo with the catalog pictures locally (OpenCV). |

More cases: [docs/examples.md](docs/examples.md).

## Running it

Requirements: Docker, GNU Make (Git Bash on Windows), an OpenRouter key and a Google OAuth client. A Numista key
is optional (without it the app shows made-up "Demo Republic" items); LangSmith tracing is optional.

```sh
cp .env.example .env      # fill in keys (never commit .env)
make start                # web + PostgreSQL in Docker, http://localhost:5000
make test-image           # build the test image once
make test                 # unit tests, offline
make test-integration     # graph, service, web app and a throwaway PostgreSQL, offline
make knowledge            # rebuild and validate the reference data
```

The tests never read `.env`, block outbound network, use scripted models and fake HTTP sessions, and need no keys.

## How it works

| Part | Where | Docs |
|---|---|---|
| Dialogue graph (LangGraph, PostgreSQL checkpointer) | `app/agent/graph.py` | [agent-graph.md](docs/agent-graph.md) |
| Agents: search, ranking, QA | `app/agent/search_agent.py`, `ranking_agent.py`, `qa_agent.py` | [tools.md](docs/tools.md) |
| Model-callable tools (`@tool`), registry, plugins | `app/tools/`, `app/plugins/` | [tools.md](docs/tools.md) |
| Prompts / customer texts | `app/agent/prompts.py` / `app/agent/replies.py` | [tools.md](docs/tools.md) |
| Agentic RAG over our own reference notes | `app/knowledge/` | [tools.md](docs/tools.md#retrieval) |
| Numista requests: metered, budgeted, quota, fail closed | `app/integrations/`, `app/services/` | [operations.md](docs/operations.md) |
| Evidence ranking and confidence | `app/domain/ranking.py` | [agent-graph.md](docs/agent-graph.md) |
| Search by photo | `app/agent/vision.py`, `app/services/photos.py` | [images.md](docs/images.md) |
| Usage, cost, model choice, daily limits, LangSmith | `app/services/usage.py`, `models.py`, `quota.py` | [operations.md](docs/operations.md) |
| Decisions and their reasons | | [decisions.md](docs/decisions.md) |
| Course requirements: done and not done | | [requirements-status.md](docs/requirements-status.md) |

**The graph and conditional routing.** One graph run is one customer action (a button or a message). The first
router (`route_start`) decides by the state and the input alone: buttons go to program-logic nodes without any LLM;
text goes to `analyze_input`, one structured LLM call that reads the intent and the details. Later routers decide
by phase and intent (`route_after_analysis`), by the dialogue policy (`route_on_decision`: ask one question, search,
give an overview, or explain why there is not enough) and by the search outcome. The diagram with every node is in
[docs/agent-graph.md](docs/agent-graph.md).

**Deterministic steps vs model-selected tools.** Most of the work is fixed program logic: the graph's routing, the
country and period readers, quotas and budgets, ranking by evidence, the presentation. A model chooses its own tools
in three places only, each with a fixed tool group: the search agent (`SEARCH_AGENT_TOOLS`: reference notes, the
catalog searches, ask the customer, finish), the ranking agent (`RANKING_AGENT_TOOLS`: photo similarity, fit, free
pictures, the final order) and the QA agent (`QA_TOOLS`). The server decides which tools an agent may use and checks
every call; the model only chooses among them.

**One function call, end to end** (`app/tools/builtin.py`):

```python
@tool(args_schema=CatalogPlanArgs)
def search_catalog(option: int = 0, *, config: RunnableConfig) -> dict:
    """Run ONE of the offered catalog search options (costs one catalog request; only one per message). Returns \
how many items were found and which of our hypotheses they fit."""
    return _search(config).run_option(option)
```

The docstring and `CatalogPlanArgs` are what the model sees. `register_builtin` registers it with its cost and
availability; `search_agent.run` offers the search group with `model.bind_tools(...)`; the model answers
`{"name": "search_catalog", "args": {"option": 1}}`; `registry.call` checks the permission again, charges the turn's
tool budget once, validates the arguments and runs `search_catalog.invoke(args, config=...)`. The run's context
(chat, the search in progress) travels in LangChain's `config`, so the model can neither see nor set it. The result
(how many items, which hypotheses they confirm) goes back as a `ToolMessage`. Details: [docs/tools.md](docs/tools.md).

**Memory.** Short-term: catalog (Numista) records live only in process memory per chat and expire after an hour
without activity (`app/agent/memory.py`), as the Numista terms require. Long-term: PostgreSQL keeps each chat's graph
state (LangGraph checkpointer, thread id = chat id), the chats, Found, saved photos (only when the customer allows)
and preferences; never catalog text.

**Catalog data and models.** Models get our own data: the customer's words, our hypotheses, scores and list
numbers. From a catalog record, only the ranking model gets the item's name, years and Pick or KM number; no model
gets the Numista N#, a record link or any other field (decision D27). The conversation reaches the models through
`render.for_model`, which keeps the list numbers and our own names and drops the N# and links that the customer sees.

**Agentic retrieval and the knowledge base.** `app/knowledge/data/` holds our own sourced notes: 284 countries and
historical issuers in 21 regions (names in many languages and scripts), 16 issuer and currency notes, 28 themes and
9 motif notes, each with sources. The search agent decides when to call `search_issuer_knowledge`,
`resolve_currency` or `search_theme_knowledge`; a hybrid retriever (aliases, fuzzy match, BM25, character n-grams,
rank fusion) answers. The knowledge is small by design: absence of a note is never evidence.

**Observability.** LangSmith traces each message as a `banknote_chat` run with its graph nodes, model calls and
tool calls, one thread per chat, sent to an agent environment (`LANGSMITH_AGENT_ID`, `LANGSMITH_AGENT_ENVIRONMENT`,
EU endpoint). The ranking and vision calls appear as metadata only ([docs/operations.md](docs/operations.md)).

**Error handling.** Catalog 429/5xx and timeouts pause the catalog and the reply says so; the request counter
refuses traffic when its store is unavailable (fail closed); a tool error or refusal goes back to the model as an
observation; a failed ranking keeps the local order; a failed photo reading is an unread photo, not a failed chat;
actions on an older list are refused; every request gets an answer the page can show. Logs and LangSmith traces
are redacted; catalog data, photos and keys never reach them.

**Known limitations.**
- One automatic catalog search per message (2,000 requests a month in Numista's free tier; metadata lists and
  detail requests are counted separately): a page may not cover everything, and the reply says so.
- Our identification and the AI suggestions are hypotheses; only a catalog record confirms an item, and matching
  pictures do not prove the year.
- The knowledge base is small; no evaluation report (Ragas or DeepEval) measures the answer quality yet.
- Customers cannot rate answers; nothing is learned from feedback.
- English only.

**Possible improvements:** an evaluation set with a Ragas or DeepEval report; answer ratings used to tune the
prompts; a larger knowledge base with embeddings (e5, prepared in `requirements-e5.txt`, not measured); more
catalog coverage per request where the terms allow.
