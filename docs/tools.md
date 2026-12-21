# Tools, plugins and agentic retrieval

## Map: each model role, its tools, prompt and call site

Start at `app/tools/__init__.py` (`build_registry`). Model prompts are in `app/agent/prompts.py`; what the customer
reads (fixed replies, questions, labels) is in `app/agent/replies.py`. Every model goes through OpenRouter:
`create_chat_model` in `app/agent/llm.py` (an OpenAI-compatible `ChatOpenAI`), one per role via `ModelPool`
(`app/services/models.py`).

| Role | Tools | Prompt | Invoked from |
|---|---|---|---|
| Message reader (analysis) | none: structured output `InputAnalysis` / `FirstDescription` | `ANALYZE_SYSTEM`, `FIRST_DESCRIPTION_SYSTEM`, `DENOMINATION_RULE` | `LlmBrain.analyze` (llm.py), graph node `analyze_input` |
| Clarifying question | none: plain text | `CLARIFY_SYSTEM` with `REASON_*` | `LlmBrain.clarification_question`, graph nodes `ask_clarification`, `ask_more_details` |
| Identification | none: structured `Identifications` | `IDENTIFY_SYSTEM` (+ `IDENTIFY_THEMATIC`, `IDENTIFY_SHORTER`) | `LlmBrain.identify`, graph node `identify_item` |
| Currency overview | none: structured `CurrencyOverview` | `OVERVIEW_SYSTEM` (+ `OVERVIEW_SHORTER`) | `LlmBrain.overview`, graph nodes `name_items`, `name_currency` |
| Search step | `SEARCH_AGENT_TOOLS` (`bind_tools`) | `SEARCH_AGENT`; the JSON brief `_brief` beside the loop | `search_agent.run`, called by `search_flow.run_search` (nodes `search_catalog`, `search_more`) |
| Ranking step | `RANKING_AGENT_TOOLS` (`bind_tools`) | `RANKING_AGENT`; the JSON brief `brief` beside the loop | `ranking_agent.run`, called by `search_flow.rank_with_agent` (node `rank_results`) |
| Questions (QA) | `QA_TOOLS` (LangChain `create_agent`) | `QA_SYSTEM`, set by `BanknoteQAMiddleware.wrap_model_call` (middleware.py) | `QAAgent.invoke` (qa_agent.py), graph node `answer_question` |
| Vision | none: structured `PhotoReading` / `SameNote` | `PHOTO_SYSTEM`, `SAME_NOTE_SYSTEM` | `VisionAnalyzer.read` / `same_note` (vision.py), from `ChatService.submit_photos`; `same_note` through `PictureCheck` (picture_check.py) |

Where things are:

```
app/agent/   search_agent.py, ranking_agent.py, qa_agent.py (+ middleware.py): the agents
             llm.py (models), prompts.py (what models are told), replies.py (what customers read), graph.py, ...
app/tools/   builtin.py: the model-callable @tools, their registration and the tool groups
             graph.py: the graph's own @tools (find_country, find_pictures)
             registry.py: permissions, budget, log; settings.py: the deployment's tools
app/plugins/ calendar_years.py: an example plugin @tool
```

Three kinds of things are easy to mix up:
- **model-callable tools**: LangChain `@tool(args_schema=…)` functions in `app/tools/builtin.py` (and the plugin).
  The function name is the tool name, the docstring is the description the model reads (written with line
  continuations, so the model gets one paragraph), and `args_schema` is the Pydantic model of the arguments. Each
  agent is offered the enabled tools of its group (`SEARCH_AGENT_TOOLS`, `RANKING_AGENT_TOOLS`, `QA_TOOLS`, together
  at the bottom of builtin.py) and refuses a call outside them;
- **capability flags**: registry entries without a tool (`analyze_photo`, `find_pictures`, `browse_currency`). They
  only say whether the deployment offers the capability; program logic runs it, never a model;
- **graph helpers**: `app/tools/graph.py`, the `@tool`s `find_country` and `find_pictures` that graph nodes invoke
  themselves (not registered, not offered to a model). They stay LangChain tools so their calls appear in a trace;
  both wrap the one implementation (`countries.find_places`, `pictures.search_with_prefixes`) the model tools use too.

What the model reads besides the prompt: each tool's docstring, the `Field(description=…)` of its argument model,
and, for structured output, the `Field` descriptions of the answer schema (`app/agent/schemas.py`,
`vision.PhotoReading`), sent as JSON schema by `compact_schema` (llm.py), which drops titles, defaults and class
docstrings: class docstrings are for developers, `Field` descriptions are for the model.

### One tool call, end to end (`search_catalog` in the search step)

1. **Defined**: `@tool(args_schema=CatalogPlanArgs) def search_catalog(option: int = 0, *, config: RunnableConfig)`
   in builtin.py.
2. **Registered**: `register_builtin` adds `ToolSpec(search_catalog, cost="catalog", available=has_catalog, …)`.
3. **Offered**: `search_agent.run` takes `registry.offered(context, SEARCH_AGENT_TOOLS)` (the enabled tools of the
   group: the decorated objects themselves) and calls `model.bind_tools(tools)`.
4. **Selected**: the model answers with a tool call `{"name": "search_catalog", "args": {"option": 1}}`.
5. **Invoked**: the loop refuses a name outside what it offered, then `registry.call(name, args, context)`: the
   permission is checked again, `tool_calls` is charged to the turn budget once, the arguments are validated against
   `CatalogPlanArgs` (an invalid call is refused), and `search_catalog.invoke(args, config=context.config())` runs it.
6. **Returned**: the result (our own data: count, outcome, which of our hypotheses it confirmed) goes back to the
   model as a `ToolMessage`; the call is logged in `context.calls` and the step in the run's report.

**Runtime context.** The run's `ToolContext` (user, chat, phase, enabled tools, the `SearchJob` / `RankJob`, our
reference notes) is built by the server and passed in LangChain's `config`
(`{"configurable": {"tool_context": …}}`). A tool with a `config: RunnableConfig` parameter gets it injected and
reads it with `tool_context(config)`; that parameter is not part of the schema, so the model can neither see nor set
it. Nothing is global: each run has its own context. The QA agent passes the same config to `create_agent`; its
tool node runs the tools and the middleware sends each call through `registry.call` (check, budget, log).

## Registry (`app/tools/registry.py`)

Why it is still there next to plain lists of `@tool`s: the server, not the model, decides which tools a run may
use, and that depends on the deployment (no catalog, image recognition off), on the phase (QA tools only after a
list) and on dependencies; every call must be checked again and charged to the turn's budget once. A `ToolSpec`
holds only that: the tool (or `None` for a capability flag), phases, `requires`, cost class,
`available(deployment)` and a readable title.

`ToolRegistry`:
- `register(spec)` rejects duplicate names and unknown dependencies.
- `enabled(choices, deployment)` gives the tools that are on: available in this deployment, with their
  dependencies on. The app passes no choices (`ToolSettings`, app/tools/settings.py); tests use them to switch one
  tool off.
- `offered(context, names)` gives the decorated tools an agent may be offered now (enabled, for this phase, in its
  group).
- `check(name, context)` is the permission check. It runs **again on every call**, so a tool switched off during
  a run is refused at its next call.
- `call(name, args, context)` checks, charges `tool_calls` once, validates the arguments and runs the tool's own
  `.invoke`; a refusal raises `ToolRefused`, which the agents turn into an observation `{"refused": reason}`.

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
| `browse_currency` | catalog | flag (the graph runs it) | a currency overview page |
| `get_identification` | local | yes (QA) | our own identification of a listed item |
| `compare_identifications` | local | yes (QA) | differences between listed items, our data only |
| `analyze_photo` | model | flag (never a model) | the switch for search by photo; the photos are read in the upload step ([images.md](images.md)) |
| `find_pictures` | external | flag (the graph runs it, app/tools/graph.py) | Wikimedia Commons pictures |
| `convert_calendar_year` | local | yes | plugin |
| `compare_with_photo` | external | yes (ranking) | our local comparison of the customer's photo with each result's catalog picture: a verdict (same design, another design, inconclusive, not compared) |
| `score_parameters` | local | yes (ranking) | how each result fits the description and the photo: country, face value, currency, years, design words, colours |
| `search_free_pictures` | external | yes (ranking) | the model's own Wikimedia Commons searches for one result; fitting files are checked and shown |
| `finish_ranking` | none | always on (ranking) | the order of all results with reason codes, checked by the server |

The tool groups are `SEARCH_AGENT_TOOLS`, `RANKING_AGENT_TOOLS` and `QA_TOOLS`. Customers do not switch tools:
the Settings page has only the AI model and "Save my photos", and the deployment's defaults apply to everyone
(switches saved by earlier versions are ignored and deleted with the account).

A tool that is not enabled (a deployment without a catalog, or a test) is also off where the graph uses the same knowledge
directly, without a tool call: with `search_theme_knowledge` off there are no reference hypotheses and no motif
notes in replies; with `search_issuer_knowledge` off there are no issuer notes and no "which issuer?" question from
our notes (`app/services/search_flow.py`). Fundamental internal operations (country finder, ranking, unit
comparison, redaction, quota) are code, not tools, and cannot be switched off.

## Tool-calling search step (`app/agent/search_agent.py`)

When a turn has more than one way to search, the search model gets our options and the local and catalog tools
through `bind_tools`, and chooses. `SearchJob` makes sure at most **one** catalog lookup runs per turn, whatever
the model asks. The metered transport enforces the same limit for Numista. Catalog records go to the graph, never
to the model: the model learns counts and which of **our** hypotheses were confirmed. The loop has at most 4
rounds and ends at the first settled decision: a lookup, `ask_customer` or `finish_without_catalog` (any later call
of the same reply is recorded as refused; so is a tool outside `SEARCH_AGENT_TOOLS`, as in the ranking step). A reply without a decision, a provider error, an exhausted budget or the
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

## Tool-calling ranking step (`app/agent/ranking_agent.py`)

After the catalog search, when at least two catalog results are shown, the search model orders them with tools
(graph node `rank_results`, after `name_items`). It gets the customer's description (what the photos showed is
already applied to it), and per result only its list number, name, years and Pick or KM number (D27: no N#, no
link, nothing else of the record). The tools return our own labels and numbers, never the catalog's text or
pictures:

- `compare_with_photo`: the customer's photo (in memory, at most 1 hour) against each result's catalog picture
  (downloaded into memory and dropped), by feature matching (OpenCV ORB keypoints, one consistent perspective by
  RANSAC, `app/agent/picture_check.py`): a verdict per result. The catalog picture is scaled to 800 px on its longer
  side first, small ones enlarged. "Same design" from 60 points, "another design" under 15, both only on catalog
  pictures at least 179 px long before scaling (`MIN_REFERENCE_SIDE`); everything else is "inconclusive", no
  evidence either way. "Same design" never means the same issue, year or catalogue number: one design is printed
  in several years and signatures. The model gets the verdict, and matched points only with a same-design verdict.
  Offered only in a search by photo. How these numbers were measured: "Photo comparison" below.
- `score_parameters`: country, face value, currency, years, design words and colours found, our catalog check score.
- `search_free_pictures`: up to 3 Commons searches and 3 file-name prefixes ("10UAH", "10-Hryvnia") per call, which
  the model writes for one result; searches and prefixes share the message's 6 picture queries with the
  `find_pictures` step that runs after the ranking; files that fit the result by name are checked against the catalog picture, or else the
  customer's photo, and go on its card with their licence.
- `finish_ranking`: the order of all results, each with reason codes.

The server decides what counts: every shown result keeps its place in the list (the model only orders them; AI
suggestions stay after the catalog results), and a reason is kept only when a tool's result supports it ("closest
to your photo" and "looks like your photo" need the same-design verdict, "looks different" the another-design
verdict; when identifying one item, "free picture found" is no reason: a picture for the card says nothing about
which result is the customer's). The card shows the reasons ("AI ranking: closest to your photo, years fit").
At most 4 rounds; model calls, tool calls, picture searches and downloads count against the turn's budget; a
failure keeps the earlier order. The model calls run with LangSmith tracing off (the results' names and years are in
them); the developer log gets the tools used, their outcomes, the order and, per photo comparison
(`ranking.photo_checks`), the verdict, the best matched points, each catalog picture's width, height, keypoints and
matched points, and the photo's keypoints: numbers only, no picture and no catalog content.

Example: a photo of a 10 hryven note with Ivan Mazepa. `compare_with_photo([])` finds the 2004–2015 design;
`score_parameters([])` says the 1918 notes are outside the reading's years; `search_free_pictures(1, ["10 hryvnia
2004"])` finds a Commons file; `finish_ranking` puts the closest note first.

The question agent (`app/agent/qa_agent.py`, LangChain `create_agent`) gets `QA_TOOLS` built per invoke from the
registry, with middleware (`app/agent/middleware.py`): chat-scoped item numbers, error handling, call limits.

### Photo comparison: measurements (21 Dec 2026)

A photo search for a 10 hryvnia note ranked a 1994 design first. The comparison ran on the catalog's search
thumbnails (179-180 px; the full pictures are 600-2,900 px). Compared at that size, the right design got 18
points, the wrong one 23: noise. Offline measurements, with no picture kept:

- **Data**: 38 reference pictures (10 catalog pictures of 5 designs; 28 freely licensed Commons pictures of about
  18 designs from Ukraine, Russia and Poland, including notes of the same series). 39 photos: **one real customer
  photo**, and 38 **simulated** ones, each made from one of the references: a flat note on wood, light paper, a
  white sheet or a dark surface, tilted, turned, unevenly lit, as JPEG. Each photo was compared with every
  reference except its own source: 100 same-design pairs and 1,344 others (catalog thumbnails: 27 and 353).
- **Results** (same design found / another design wrongly passing 25 points / weakest same design / strongest
  other design):

  | Method | Reference | Found | Wrong at 25 | Weakest same | Strongest other |
  |---|---|---|---|---|---|
  | earlier (reference at its own size) | catalog thumbnail | 52% | 4.8% | 8 | 48 |
  | earlier | 180 px | 47% | 2.5% | 7 | 65 |
  | earlier | full size (≤ 800 px) | 100% | 1.4% | 147 | 56 |
  | reference enlarged to 800 px | catalog thumbnail | 100% | 0 | 135 | 15 |
  | reference enlarged to 800 px | 180 px | 100% | 0.3% | 85 | 32 |

  The real photo, enlarged thumbnails: the right design 197 and 135 points (two catalog records of it), the other
  three designs 5 or fewer (earlier: 18 and 13 against 23).
- **Thresholds**: every other-design pair over 25 points was a note of the same series (shared frame, emblem and
  patterns), up to 56. Hence 60: with the enlarged reference, no measured pair crossed it either way. 15 for "another
  design" had no same-design pair under it. 179 px is the smallest catalog picture measured.
- **Tried and left out**: finding the note's edges in the photo (failed on the real photo, which shows a white
  sheet behind the note, and on 3 of 39 simulated ones), a second alignment pass (more wrong matches), colour
  (separates some series, not those printed in the same colours), the catalog's full pictures (0.17-1.8 MB each,
  not needed once thumbnails are enlarged).
- **Limits**: one real photo; the simulated photos are flat, clean and unworn; folded, worn or partly shown notes
  were not tested, nor photos of a back side as positives. 18 designs from 3 countries are a small sample. Synthetic
  notes whose shared series corner is pixel-identical reached 58-98 points on full-size references, so the margin
  to 60 is thin there: a high score is strong evidence, not proof. The Commons file check (a Commons picture vs the
  catalog's, `COMMONS_SAME_DESIGN` = 25, no enlarging) was not part of these measurements and is unchanged.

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
