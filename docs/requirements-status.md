# Sprint 3 project (135.md): what was done and what was not

State of the `main` branch on 19 December 2026. Live at https://banknote.lozhkin.dev.

Status: **Done**, **Partly** (done in part, or done and later changed), **Not done**.

## Summary

| Section | Done | Partly | Not done |
|---|---|---|---|
| Task requirements (5) | 5 | 0 | 0 |
| Easy (5) | 2 | 0 | 3 |
| Medium (8) | 6 | 1 | 1 |
| Hard (5) | 3 | 0 | 2 |

Bonus points ask for at least 2 medium and 1 hard task: 6 medium and 3 hard are done.

## Task requirements

| # | Requirement | Status | Where / comment |
|---|---|---|---|
| 1 | **Agent purpose**: a clear purpose, why it is useful, target users | Done | [README.md](../README.md): it identifies a banknote or coin from a description or photos. It is for people who inherited or found notes and coins, beginner collectors, and anyone checking an item before looking at marketplaces. |
| 2 | **Core functionality**: main features, primary tasks, user interactions | Done | Search by description or catalog number; search by photo (one or two photos: upload, drop or paste); a results list with how sure the match is; **Mine** → the **Found** list; **More details**, **Printing figures**, **One more search**; questions about the results. Graph: `app/agent/graph.py`. |
| 3 | **User interface**: user-friendly, intuitive | Done | Flask templates and plain JavaScript (`app/templates/`, `app/static/`): chat with buttons for every decision, Found, My photos, Search settings, Help, and the legal pages. **Comment:** the course suggests Streamlit or Next.js. Flask was chosen for a production site with Google sign-in, sessions and PostgreSQL. |
| 4 | **Technical implementation**: tools and libraries, error handling, real-world usage | Done | LangGraph and LangChain, OpenRouter, PostgreSQL, Flask ([decisions.md](decisions.md)). **Error handling:** catalog pauses on 429/5xx, timeouts, the request counter refuses traffic when its store is unavailable, and actions on an older list are refused. Tool errors go back to the model as observations, and every request gets an answer the page can show. **Real-world use:** deployed with Docker, a CI/CD pipeline and a non-root, read-only container. Each action has its own limits. There are monthly and daily allowances for catalog requests, and a daily limit of AI model calls per customer. 610 offline tests. |
| 5 | **Documentation**: how to use, examples, technical decisions | Done | Usage: [README.md](../README.md) and the in-app Help page. Examples: [examples.md](examples.md). Decisions: [decisions.md](decisions.md). Plus [agent-graph.md](agent-graph.md), [tools.md](tools.md), [images.md](images.md), [operations.md](operations.md). Updated for search by photo, My photos, the museum sources and the simpler settings page. |

## Optional tasks

### Easy

| # | Task | Status | Where / comment |
|---|---|---|---|
| 1 | Ask an LLM to critique the solution (usability, security, prompt engineering) | Not done | The project was built and reviewed with an AI assistant, but no critique report is in the repository. Missing: a short written critique with the changes it led to. |
| 2 | Give the agent a personality (formal, friendly, concise) | Not done | The tone is fixed in the prompts (short and friendly, English only). The customer cannot choose a style. |
| 3 | Choose from a list of LLMs | Done | Search settings → AI model: Gemini Flash (default) or Claude Haiku, both through OpenRouter (`app/services/models.py`). The list is configured with `LLM_MODEL_CHOICES`. |
| 4 | Main model settings (temperature, max tokens) as sliders or fields | Not done | **A deliberate choice:** the settings page keeps only what a customer understands (the AI model and "Save my photos"). Temperature, output tokens and reasoning effort are fixed in code (`app/agent/llm.py`). |
| 5 | Interactive help or chatbot guide | Done | `/help`: a Help page with expandable sections (what to write, how sure the answer is, sources, settings and costs, photos, about the project). In the chat, every step offers buttons, and the agent answers questions about the results. **Comment:** a guide page, not a separate help chatbot. |

### Medium

| # | Task | Status | Where / comment |
|---|---|---|---|
| 1 | Token usage and costs | Done | Under each reply: model calls, tokens and cost. Chat totals at `/api/chat/<id>/usage`. The cost comes from OpenRouter's usage accounting, and calls without a reported cost are marked as unknown (`app/services/usage.py`). |
| 2 | Long-term or short-term memory | Done | Long-term: the PostgreSQL checkpointer (chat state), the Found list, saved photos and preferences. Short-term: catalog data is kept in memory only, with an expiry (`app/agent/memory.py`), as the Numista terms require. |
| 3 | One more tool calling an external API | Done | `find_pictures` (Wikimedia Commons), the catalog tools (Numista), and museum records (Smithsonian Open Access, Europeana). |
| 4 | User authentication and personalisation | Done | Google sign-in. Per customer: AI model choice, "Save my photos", Found, My photos, chat history. Clearing all data and removing the account each need a confirmation. |
| 5 | Users rate responses; feedback improves the agent | Not done | No rating buttons. Marking an item as **Mine** confirms a result, but it is not used to tune the agent. |
| 6 | 5+ tools, a UI to enable or disable them, a plugin system | Partly | **Done:** 14 tools in a typed registry ([tools.md](tools.md)), and a plugin system (`app/plugins/`, example `convert_calendar_year`). **Changed:** the on/off switches were on the Search settings page, then removed to keep the page simple; switches saved earlier are ignored. **Comment:** plugins are added by the developer in code, not by customers at runtime. |
| 7 | Multi-model support | Done | Google and Anthropic models through one OpenRouter client. A role the chosen model cannot do (tools, structured output, vision) keeps the default model. |
| 8 | A security guard; developer settings kept apart from the user experience | Done | **Guards:** an English-only guard; permission checks on every tool call; item numbers scoped to their chat. Limits on each action, plus monthly and daily catalog allowances and a daily limit of AI calls per customer. Logs and traces are redacted, photos are checked by type and size, and the session key is required in production. **Developer settings** (model ids, prompts, limits, keys) are in configuration, and the developer log is only for `DEVELOPER_EMAILS`. |

### Hard

| # | Task | Status | Where / comment |
|---|---|---|---|
| 1 | Agentic RAG | Done | `search_issuer_knowledge` and `search_theme_knowledge`: the search model decides when to use them. A hybrid retriever (aliases, fuzzy matching, BM25, character n-gram vectors, rank fusion) runs over our own sourced notes in `app/knowledge/` ([tools.md](tools.md#retrieval)). **Comment:** the optional e5 embeddings were not built or measured. |
| 2 | LLM observability (LangSmith, Langfuse) | Done | LangSmith tracing with redaction (our data only, no catalog content), one thread per chat. Developer log per chat. **Comment:** traces go to a LangSmith agent environment (`LANGSMITH_AGENT_ID`, `LANGSMITH_AGENT_ENVIRONMENT`, EU endpoint); production tracing starts with the deploy that passes those settings. |
| 3 | AI evaluation report with Ragas or DeepEval | Not done | Left out on purpose and planned as a later phase (`BANKNOTEAI_REFACTOR.md`). What exists instead: live model tests on manual cases (`tests/live/`) and 610 offline tests. That is not a Ragas or DeepEval report. |
| 4 | An agent that learns from user feedback | Not done | Depends on Medium 5 (ratings), which is not done. |
| 5 | External data sources to enrich knowledge | Done | Numista catalog (details and printing figures), Wikimedia Commons pictures, Smithsonian Open Access and Europeana museum records. Each source is metered and has its own limits. |

