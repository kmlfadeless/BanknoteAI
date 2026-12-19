# BanknoteAI

A chat assistant that helps collectors identify a **banknote or coin** from what they remember or can read on it
(country, value, currency, years, inscriptions, a catalog number) or from one or two photos, and shows matching
catalog entries with pictures, museum records, sources and how confident the match is.

- **Who it is for:** people who inherited or found notes and coins, beginner collectors, and anyone who wants to
  know what an item is before searching marketplaces. The interface is in English.
- **Why it is useful:** the customer describes the item in their own words ("Ukrainian 100 hryvnias 2014", "a
  German note from 1923", "it says Banco Nacional"). The agent works out the issuer, period and currency, decides
  how to search the catalog, and explains the evidence. It does not just return a keyword search.

## Using it

1. Sign in with Google, then **New chat** → **Banknote** or **Coin**, and the period (modern, historical, unknown).
2. Choose **By photo** or **By description**:
   - **By photo:** one or two photos, ideally the front and the back. Choose the files, drop them on the chat or
     paste them. Two different notes are searched together and shown as one list.
   - **By description:** describe the item in your own words, or type its catalog number (P-222, KM# 123,
     N# 201951).
3. The list shows each result with its pictures and how sure the agent is (strong, tentative, ambiguous, weak).
   Pictures come from Wikimedia Commons, and museum records from the Smithsonian and Europeana. Mark the right one
   as **Mine** and it is kept in **Found**. Use **More details** for the catalog's description and **Printing
   figures** for the mintage.
4. Ask questions about the results ("which one is older?"), add details, or say "none of these".
5. **One more search** offers another way to search when the first one did not settle it.
6. **Search settings:** the AI model (two to choose from) and **Save my photos** (off by default; saved photos are
   listed in **My photos**, where they can be removed). Buttons there clear all data in the account or remove it.
   The **Help** page gives examples and explains costs. Under each reply: the model calls, tokens and cost.

Example messages are listed in [docs/examples.md](docs/examples.md).

## How it works (short)

| Part | Where | Docs |
|---|---|---|
| Dialogue graph (LangGraph, PostgreSQL checkpointer) | `app/agent/graph.py` | [agent-graph.md](docs/agent-graph.md) |
| Typed tool registry and plugins | `app/tools/`, `app/plugins/` | [tools.md](docs/tools.md) |
| Tool-calling search step (the model chooses its tools) | `app/tools/search_agent.py` | [tools.md](docs/tools.md) |
| Agentic RAG over our own reference notes (multilingual) | `app/knowledge/` | [tools.md](docs/tools.md#retrieval) |
| Numista requests: metered, budgeted, quota, fail closed | `app/integrations/`, `app/services/` | [operations.md](docs/operations.md) |
| Evidence ranking and confidence | `app/domain/ranking.py` | [agent-graph.md](docs/agent-graph.md) |
| Search by photo (one vision call per photo) | `app/agent/vision.py`, `app/services/photos.py` | [images.md](docs/images.md) |
| Pictures and museum records (Wikimedia Commons, Smithsonian, Europeana) | `app/agent/pictures.py`, `app/integrations/open_sources.py` | [agent-graph.md](docs/agent-graph.md) |
| Usage, cost, model choice, daily limits | `app/services/usage.py`, `models.py`, `quota.py` | [operations.md](docs/operations.md) |
| Decisions | | [decisions.md](docs/decisions.md) |
| Course requirements (Sprint 3): done and not done | | [requirements-status.md](docs/requirements-status.md) |

## Running

```sh
cp .env.example .env      # fill in keys (never commit .env)
make start                # web + PostgreSQL in Docker
make test-image           # build once before running Docker tests
make test                 # isolated suite including throwaway PostgreSQL (Git Bash on Windows)
make knowledge            # rebuild and validate the reference data
```

The offline suite uses fake HTTP sessions and scripted models, so it needs no keys and makes no paid calls.
