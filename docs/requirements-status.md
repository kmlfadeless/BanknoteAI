# Sprint 3 project (135.md): what was done and what was not

What the code in this repository implements, task by task. The site https://banknote.lozhkin.dev is deployed from
the `main` branch (see the README): a feature described here is live once the code that contains it is merged into
`main` and deployed. Statements about production that have not been checked are marked as not verified.

Status: **Done**, **Partly** (done in part, or done and later changed), **Not done**.

## Summary

| Section | Done | Partly | Not done |
|---|---|---|---|
| Task requirements (5) | 5 | 0 | 0 |
| Easy (5) | 3 | 0 | 2 |
| Medium (8) | 6 | 1 | 1 |
| Hard (5) | 3 | 0 | 2 |

Bonus points ask for at least 2 medium and 1 hard task: 6 medium and 3 hard are done.

## Task requirements

| # | Requirement | Status | Where / comment |
|---|---|---|---|
| 1 | **Agent purpose**: a clear purpose, why it is useful, target users | Done | [README.md](../README.md): it identifies a banknote or coin from a description or photos, for people who inherited or found notes and coins, beginner collectors, and anyone checking an item before looking at marketplaces. |
| 2 | **Core functionality**: main features, primary tasks, user interactions | Done | Search by description or catalog number; search by photo (one or two photos); a results list with how sure each match is; **Confirm match** → **Found**; **More details**, **Check in catalog**, **One more search**; a review step after an unclear search; **History** and **Where to buy** (checked shop offers in the customer's country); questions about the results. Graph: `app/agent/graph.py`; agents: [agents.md](agents.md). |
| 3 | **User interface**: user-friendly, intuitive | Done | Flask templates and plain JavaScript (`app/templates/`, `app/static/`): a chat with buttons for every decision, Found, My photos, Settings, Help, legal pages; an Android app on the same `/api/` routes. **Comment:** the course suggests Streamlit or Next.js; Flask was chosen for a production site with Google sign-in, sessions and PostgreSQL. |
| 4 | **Technical implementation**: tools and libraries, error handling, real-world usage | Done | LangGraph, LangChain (`@tool`, `create_agent`, middleware), OpenRouter, PostgreSQL, Flask ([decisions.md](decisions.md)). **Error handling:** catalog pauses on 429/5xx and timeouts; the request counter fails closed; tool errors and refusals go back to the model; a failed ranking keeps the local order; actions on an older list are refused. **Real-world use:** Docker, CI/CD, a non-root read-only container, per-action limits, monthly and daily catalog allowances, daily limits of AI calls and shop searches per customer. An offline test suite (unit and integration, no network) and optional, budgeted live model tests ([operations.md](operations.md#tests)). |
| 5 | **Documentation**: how to use, examples, technical decisions | Done | [README.md](../README.md) (purpose, use, a demonstration, architecture, one function call end to end, memory, retrieval, errors, limitations), the in-app Help page, [examples.md](examples.md), [decisions.md](decisions.md), [agents.md](agents.md), [agent-graph.md](agent-graph.md), [tools.md](tools.md), [images.md](images.md), [operations.md](operations.md), [mobile-app.md](mobile-app.md). |

## Optional tasks

### Easy

| # | Task | Status | Where / comment |
|---|---|---|---|
| 1 | Ask an LLM to critique the solution (usability, security, prompt engineering) | Done | Independent reviews by ChatGPT and Gemini during development; what they led to is under [LLM critique](#llm-critique-easy-1). |
| 2 | Give the agent a personality (formal, friendly, concise) | Not done | The tone is fixed in the prompts (short and friendly, English only); the customer cannot choose a style. |
| 3 | Choose from a list of LLMs | Done | Settings → AI model: Gemini Flash (default) or Claude Haiku, both through OpenRouter (`app/services/models.py`, `LLM_MODEL_CHOICES`). |
| 4 | Main model settings (temperature, max tokens) as sliders or fields | Not done | **A deliberate choice:** the settings page keeps only what a customer understands. Temperature, output tokens and reasoning effort are fixed in code (`app/agent/llm.py`). |
| 5 | Interactive help or chatbot guide | Done | `/help` with expandable sections; in the chat every step offers buttons, and the QA agent answers questions about the results. **Comment:** a guide page, not a separate help chatbot. |

### Medium

| # | Task | Status | Where / comment |
|---|---|---|---|
| 1 | Token usage and costs | Done | Under each reply: model calls, tokens and cost; chat totals at `/api/chat/<id>/usage`. The cost comes from OpenRouter's usage accounting; calls without a reported cost are marked unknown (`app/services/usage.py`). |
| 2 | Long-term or short-term memory | Done | Long-term: the PostgreSQL checkpointer (chat state), chats, Found, saved photos, preferences. Short-term: catalog data in process memory only, with an expiry (`app/agent/memory.py`), as the Numista terms require. |
| 3 | One more tool calling an external API | Done | `search_catalog` / `search_by_catalog_number` (Numista), `search_free_pictures` and the graph's `find_pictures` (Wikimedia Commons), museum records (Smithsonian Open Access, with a key), `search_tavily_offers` and `search_openrouter_offers` (web search for shop offers). |
| 4 | User authentication and personalisation | Done | Google sign-in (web and app). Per customer: AI model, "Save my photos", timezone, profile country for shop offers, Found, My photos, chat history; clearing all data and removing the account each need a confirmation. |
| 5 | Users rate responses; feedback improves the agent | Not done | No rating buttons. **Confirm match** confirms a result but is not used to tune the agent. |
| 6 | 5+ tools, a UI to enable or disable them, a plugin system | Partly | **Done:** more than 20 model-callable LangChain `@tool`s in five agent groups plus 3 capability flags, in a registry with server-side permissions ([tools.md](tools.md)); a plugin system (`app/plugins/`, example `convert_calendar_year`). **Not any more:** the on/off switches were on the settings page and were removed to keep it simple; tools follow the deployment. **Comment:** plugins are added by the developer, not by customers at runtime. |
| 7 | Multi-model support | Done | Google and Anthropic models through one OpenRouter client; a role the chosen model cannot do (tools, structured output, vision) keeps the default model. |
| 8 | A security guard; developer settings kept apart from the user experience | Done | **Guards:** English-only check; permission checks on every tool call; item numbers scoped to their chat; per-action limits, catalog allowances, daily AI-call and shop-search limits; redacted logs and traces; photo type and size checks; the session key required in production. **Developer settings** (model ids, prompts, limits, keys) are in configuration; the developer log is only for `DEVELOPER_EMAILS`. |

### Hard

| # | Task | Status | Where / comment |
|---|---|---|---|
| 1 | Agentic RAG | Done | The search agent decides when to call `search_issuer_knowledge`, `resolve_currency` and `search_theme_knowledge`; the QA agent has the first two. A hybrid retriever (aliases, fuzzy matching, BM25, character n-grams, rank fusion) over our own sourced notes in `app/knowledge/` ([tools.md](tools.md#retrieval)). **Comment:** the knowledge base is small (16 issuer and currency notes, 28 themes, 9 motif notes, 284 countries); the optional e5 embeddings were not built or measured. |
| 2 | LLM observability (LangSmith, Langfuse) | Done | LangSmith: one `banknote_chat` trace per message with graph nodes, model calls and the search and QA agents' tool calls; ranking and vision as metadata-only runs; one thread per chat; redaction; traces sent to an agent environment (EU). **Verified:** offline (what would be sent) and one synthetic trace delivered to the production agent environment. **Not yet verified:** traces of the deployed application, which need the deploy with `LANGSMITH_AGENT_ID` (and the infrastructure change that accepts it). |
| 3 | AI evaluation report with Ragas or DeepEval | Not done | Live model tests on manual cases (`tests/live/`, scenarios in `tests/live/extended/scenarios.json`) and the offline suite exist, but no Ragas or DeepEval report and no measured accuracy. |
| 4 | An agent that learns from user feedback | Not done | Depends on Medium 5 (ratings). |
| 5 | External data sources to enrich knowledge | Done | Numista (search, details, printing figures), Wikimedia Commons pictures, Smithsonian Open Access museum records (with a key), web search for shop offers (Tavily, OpenRouter with Exa); each metered with its own limits. |

## LLM critique (Easy 1)

The project was reviewed independently by ChatGPT and by Gemini during development. Examples from the ChatGPT
review, and what became of them:

| Side | Finding | Status |
|---|---|---|
| Usability | Photo results: a result not compared with the photo could move in the order | Fixed: only compared results move, within their own places |
| Usability | Result cards should look the same in the web page and the app | Partly: the page and the app get the same card data from the server (`render.result_items`, `render.card_view`); the app's layout is in its own repository |
| Usability | Possible stale replies when switching chats quickly in the Android app | Open (Android repository) |
| Security, privacy | OAuth codes in the query string end up in the nginx access log | Fixed: logged without query strings or referrers ([nginx-logging.md](nginx-logging.md)) |
| Security, privacy | Malformed tool arguments could reach tracing metadata | Fixed: only whole list numbers and known tool names are recorded |
| Security, privacy | Internal catalog identifiers sent to models without need | Fixed: no N# or record link reaches a model (D27) |
| Prompt engineering | Keep model instructions apart from customer-facing replies | Done: `prompts.py` vs `replies.py` |
| Prompt engineering | Limit the tool schemas and context a model sees | Done: per-step tool sets in the registry; short briefs instead of records |
| Prompt engineering | Send no unneeded catalog fields | Done: the ranking model alone gets name, years and Pick/KM (D27) |
| Prompt engineering | Validate the model's ranking against local evidence | Done: every result kept, reasons need a tool's support, the photo guard |

Gemini's review is not recorded here item by item. Not every recommendation of either review was implemented.

## Evaluation criteria: where to look

| Criterion | Evidence |
|---|---|
| Problem definition, and how the app addresses it | [README.md](../README.md), first section |
| How agents work; different agent types | A workflow graph with conditional routing (deterministic) plus five tool-calling agents: manual tool loops (search, ranking, review, goals) and LangChain `create_agent` with middleware (QA). README "AI agents and tools", [agents.md](agents.md), [tools.md](tools.md) |
| Function calling | README "AI agents and tools"; [tools.md](tools.md) "One tool call, end to end" |
| Code organisation | `app/agent/` (graph, agents, prompts, replies), `app/tools/` (tools, registry), `app/services/`, `app/domain/`, `app/knowledge/` |
| Error scenarios and edge cases | README "Architecture" (error handling); [operations.md](operations.md); regression tests in `tests/` |
| Front end | Flask templates and JavaScript; the Android app |
| Knowledge base | `app/knowledge/data/` with sources; `make knowledge` validates it |
| Security | Medium 8 above; [operations.md](operations.md) (redaction, quotas) |
| Reflection: problems, improvements, prompt engineering vs RAG vs agents | README "Known limitations"; [decisions.md](decisions.md) |

## Gaps that could matter in the review

- No evaluation report (Hard 3) and no measured accuracy: quality claims rest on tests and manual cases.
- Production tracing is configured but not yet seen in LangSmith for the deployed app.
- Medium 6 is only partly done: no UI to switch tools.
- From the reviews: stale replies on fast chat switching in the Android app are not handled yet.
