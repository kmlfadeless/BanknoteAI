# Tools, plugins and agentic retrieval

## Registry (`app/tools/registry.py`)

Every capability is a `ToolSpec`. Each spec has:
- a name, a description for the model and typed Pydantic arguments;
- a function, a short description of what it returns, a cost class (`local`, `catalog`, `external`, `model`);
- a group and title for the settings page;
- `for_model`: whether a model may call the tool, or only the graph.

`ToolRegistry`:
- `register(spec)` rejects duplicate names.
- `enabled(user_switches, runtime)` gives the tools that are on: not unavailable in this deployment and not removed
  by local-only mode. The app passes no customer switches (see below).
- `check(name, context)` is the permission check. It runs **again on every call**, so a tool switched off during
  a run is refused at its next call.
- `call(name, args, context)` validates the arguments, checks permission, charges `tool_calls` to the turn budget
  and returns an observation `{ok, result}` or `{ok: false, refused}`.
- `as_langchain(names, context)` gives the LangChain tools for `bind_tools` / `create_agent`, built per run.

Plugins (`app/plugins/`) add tools at start-up. `DEFAULT_PLUGINS = "calendar_years"` (app/plugins) loads
`app.plugins.calendar_years`. Only modules in that package can be loaded. The example plugin is
`convert_calendar_year` (Islamic, Japanese era, Thai Buddhist, Minguo and Iranian solar years to ours).

## Built-in tools (`app/tools/builtin.py`)

| Tool | Cost | Model | Does |
|---|---|---|---|
| `resolve_country` | local | yes | the country finder: aliases, scripts, historical issuers for the years |
| `search_issuer_knowledge` | local | yes | agentic RAG over our reference notes, with sources |
| `resolve_currency` | local | yes | currency names and the countries using them |
| `search_theme_knowledge` | local | yes | what a theme means (same / related / distinct terms) and our sourced motif notes |
| `ask_customer` | none | always on | the search step's decision to ask ONE question instead of searching |
| `finish_without_catalog` | none | always on | the search step's decision that no lookup can help now (with a reason) |
| `search_catalog` | catalog | yes | runs ONE of our search options (country, description) |
| `search_by_catalog_number` | catalog | yes | a catalog-number search (P-, KM#, N#) |
| `browse_currency` | catalog | graph only | a currency overview page |
| `get_identification` | local | yes (QA) | our own identification of a listed item |
| `compare_identifications` | local | yes (QA) | differences between listed items, our data only |
| `analyze_photo` | model | never | the switch for search by photo; the photos are read in the upload step ([images.md](images.md)) |
| `find_pictures` | external | graph only | Wikimedia Commons pictures |
| `convert_calendar_year` | local | yes | plugin |

The tool groups are `SEARCH_AGENT_TOOLS` and `QA_TOOLS`. The tools are no longer switched on or off by customers:
the Search settings page now has only the AI model and "Save my photos". The registry still supports per-user
switches and a local-only mode (no catalog requests), but the app ignores switches saved earlier
(`ToolSettings(customer_switches=False)`), so the deployment's defaults apply to everyone.

When switched off (in tests or by a future setting), a switch also applies where the graph uses the same knowledge
directly, without a tool call: with `search_theme_knowledge` off there are no reference hypotheses and no motif
notes in replies; with `search_issuer_knowledge` off there are no issuer notes and no "which issuer?" question from
our notes (`app/services/search_flow.py`). Fundamental internal operations (country finder, ranking, unit
comparison, redaction, quota) are code, not tools, and cannot be switched off.

## Tool-calling search step (`app/tools/search_agent.py`)

When a turn has more than one way to search, the search model gets our options and the local and catalog tools
through `bind_tools`, and chooses. `SearchJob` makes sure at most **one** catalog lookup runs per turn, whatever
the model asks. The metered transport enforces the same limit for Numista. Catalog records go to the graph, never
to the model: the model learns counts and which of **our** hypotheses were confirmed. The loop has at most 4
rounds and ends at the first settled decision: a lookup, `ask_customer` or `finish_without_catalog` (any later call
of the same reply is recorded as refused). A reply without a decision, a provider error, an exhausted budget or the
round limit is reported as a failure outcome; the graph then searches only in a documented safe case (the
customer's catalogue number, or one page of the country the customer named), never "option zero" by default.
Deterministic fast paths skip the model when the choice is obvious (see [agent-graph.md](agent-graph.md), "The
search step").

Example sequences:

1. "German note from 1923, 1000 marks"
   - `resolve_country("German", 1923)`: de, plus related issuers (weimar_republic)
   - `search_catalog(option=1)`: country search, one request
   - observation: 12 hits, our hypothesis 1 confirmed
2. "P-222"
   - `search_by_catalog_number("P-222", country=…)`
   - observation: confirmed or not
3. "a 5 rial coin, year 1350"
   - `convert_calendar_year(1350, "iranian_solar")`: 1971–1972
   - `resolve_country("Iran", 1971)`
   - `search_catalog(option=1)`
4. A second catalog call in the same turn is refused (`budget_search`). The model gets that observation and
   stops.

The question agent (`app/agent/qa_agent.py`, LangChain `create_agent`) gets `QA_TOOLS` built per invoke from the
registry, with middleware (`app/agent/middleware.py`): chat-scoped item numbers, error handling, call limits.

## Retrieval

`app/knowledge/` is our own reference data. It is validated JSON, so it is safe to show and to send to a model:
- `countries.json`: 284 countries and issuers, 991 aliases in several languages and scripts, periods, relations;
- `issuers.json`: notes on ambiguous issuers and historical changes, each with sources;
- `themes.json`: 27 themes (animals, vehicles, buildings, landscapes, portrait, polymer) with the same, related and
  distinct terms. Expansion is conservative: "steam locomotive" is not every train, "trains" is not "electric
  trains". `app/knowledge/themes.py` expands a customer's word, typo-tolerant ("squarrel");
- `motifs.json`: a small seed of sourced motif notes (which issue shows which theme), each with its Wikipedia source
  and only the facts stated there (Belarus 1992 squirrel, Indian rupee animals, Kenya 2019 series, Swiss 50
  francs 1978 eagle owl). No Numista data, nothing invented; a theme without a verified note (for example cows on
  Indian notes) has none. Validated by `python -m app.knowledge.validate`.

`retriever.py` combines several ways to find a note, all local:
- exact alias match;
- fuzzy match;
- BM25;
- character n-gram vectors (multilingual and typo-tolerant), or multilingual-e5-small embeddings when
  `KNOWLEDGE_EMBEDDINGS=e5` and the model is installed. To install it, build with `--build-arg WITH_E5=1`
  (`requirements-e5.txt`, CPU torch; the model is downloaded into the image at build time, because the container
  file system is read-only). Without it, or if loading fails, the n-gram vectors are used and a warning is logged.
  **Not tested:** the e5 path was not built or run in this project's test runs (the suite runs offline without the
  model); its retrieval quality has not been measured against the n-gram vectors;
- a filter by period.

The ranked lists are fused with reciprocal rank fusion. The retrieval is *agentic*: the search model decides when
to call `search_issuer_knowledge`, and the graph uses the same index on its own:
- the informative "Banco Nacional" question;
- typo fallback;
- historical issuers.

`make knowledge` rebuilds and validates the data (`app/knowledge/build.py`, `validate.py`).
