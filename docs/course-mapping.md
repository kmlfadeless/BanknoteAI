# Sprint 3 (135.md) requirements → where they are

## Required

| Requirement | Where |
|---|---|
| Agent purpose, usefulness, target users | [README.md](../README.md) |
| Core functionality and user interactions | chat graph (`app/agent/graph.py`), buttons, Found, details, questions, [examples.md](examples.md) |
| User interface | `app/templates/`, `app/static/`: chat, Found, Search settings, Help |
| Tools and libraries | LangGraph, LangChain, OpenRouter, PostgreSQL, Flask ([decisions.md](decisions.md)) |
| Error handling | catalog pause on 429/5xx, timeouts, fail-closed quota, stale/cross-chat actions (`ChatStateError`), tool errors as observations, middleware fallbacks |
| Real-world usage | budgets, quotas, bounded memory, per-chat locks, offline test suite ([operations.md](operations.md)) |
| Documentation | README, docs/ |

## Optional tasks

| Task | Status | Where |
|---|---|---|
| E3 choose from a list of LLMs | done | Search settings → model (`app/services/models.py`) |
| E5 interactive help | done | `/help` |
| M1 token usage and costs | done | under each reply, `/api/chat/<id>/usage` (`app/services/usage.py`) |
| M2 short/long-term memory | done | PostgreSQL checkpointer (long-term chat state), short-term catalog memory, Found list |
| M3 extra tool calling an external API | done | `find_pictures` (Wikimedia Commons), catalog tools (Numista) |
| M4 authentication and personalisation | done | Google sign-in, per-user tool switches, model choice, Found |
| M6 5+ tools, UI to enable/disable, plugin system | done | [tools.md](tools.md), `/settings/search`, `app/plugins/` |
| M7 multi-model support | done | allowlist of models from several providers via OpenRouter, role defaults |
| M8 security guard | done | per-call permission checks, chat-scoped item numbers, English-only guard, budgets; developer settings kept apart |
| H1 agentic RAG | done | `search_issuer_knowledge` and `search_theme_knowledge` chosen by the search model; hybrid multilingual retriever over issuers, themes and sourced motif notes ([tools.md](tools.md#retrieval)) |
| H2 observability | done | LangSmith tracing (our data only, redacted), developer log (allowlisted, pseudonymous; [operations.md](operations.md#redaction-and-privacy-of-diagnostics-appservicesredactionpy)) |
| H5 external data sources | done | Numista catalog, Wikimedia Commons |

That is well over "2 medium and 1 hard".
