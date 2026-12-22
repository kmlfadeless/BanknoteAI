# Tools, plugins and agentic retrieval

## Map: each model role, its tools, prompt and call site

Start at `app/tools/__init__.py` (`build_registry`). Model prompts are in `app/prompts/v<version>.yaml`, used
through `app/agent/prompts.py` ([prompts.md](prompts.md)); what the customer reads (fixed replies, questions,
labels) is in `app/agent/replies.py`. Every model goes through OpenRouter:
`create_chat_model` in `app/agent/llm.py` (`ChatOpenRouter`: LangChain's `ChatOpenAI` that keeps the provider's name), one per role via `ModelPool`
(`app/services/models.py`).

| Role | Tools | Prompt | Invoked from |
|---|---|---|---|
| Message reader (analysis) | none: structured output `InputAnalysis` / `FirstDescription` | `ANALYZE_SYSTEM`, `FIRST_DESCRIPTION_SYSTEM`, `DENOMINATION_RULE` | `LlmBrain.analyze` (llm.py), graph node `analyze_input` |
| Clarifying question | none: plain text | `CLARIFY_SYSTEM` with `REASON_*` | `LlmBrain.clarification_question`, graph nodes `ask_clarification`, `ask_more_details` |
| Identification | none: structured `Identifications` | `IDENTIFY_SYSTEM` (+ `IDENTIFY_THEMATIC`, `IDENTIFY_SHORTER`) | `LlmBrain.identify`, graph node `identify_item` |
| Currency overview | none: structured `CurrencyOverview` | `OVERVIEW_SYSTEM` (+ `OVERVIEW_SHORTER`) | `LlmBrain.overview`, graph nodes `name_items`, `name_currency` |
| Search agent | `SEARCH_AGENT_TOOLS` (`bind_tools`) | `SEARCH_AGENT`; the JSON brief `_brief` beside the loop | `search_agent.run`, called by `search_flow.run_search` (node `search_catalog`; not for **One more search** or a fast path) |
| Review agent | `REVIEW_AGENT_TOOLS` (`bind_tools`) | `REVIEW_AGENT`; the JSON brief `ReviewJob.brief` | `review_agent.run`, called by `search_flow.review` (node `review_search`) |
| Ranking agent | `RANKING_AGENT_TOOLS` (`bind_tools`) | `RANKING_AGENT` with one of `RANK_*` (by search mode); the JSON brief `brief` with `local_checks` | `ranking_agent.run`, called by `search_results.rank_with_agent` (node `rank_results`) |
| Goals agent | `GOAL_AGENT_TOOLS` (`bind_tools`) | `GOAL_AGENT`; the JSON brief `GoalJob.brief` | `goal_agent.run`, graph node `pursue_goals` |
| Questions (QA) | `QA_TOOLS` (LangChain `create_agent`) | `QA_SYSTEM` (+ `QA_HISTORY`, `QA_SHOPPING` or `QA_NO_SHOPPING`, by the tools offered), set by `BanknoteQAMiddleware.wrap_model_call` (middleware.py) | `QAAgent.invoke` (qa_agent.py), graph node `answer_question` |
| History writer | none: structured texts | `HISTORY_SYSTEM` (+ `HISTORY_INTRO`, `HISTORY_DETAIL`) | `LlmBrain.history`, through the tools `write_history_intros` / `write_history` |
| Offer check | none: structured verdicts per page | `OFFER_CHECK` | `LlmBrain.judge_offers`, inside the shop tools (`offers.assess`) |
| Vision | none: structured `PhotoReading` / `SameNote` | `PHOTO_SYSTEM`, `SAME_NOTE_SYSTEM` | `VisionAnalyzer.read` (vision.py) from `ChatService.submit_photos`; `same_note` through `PhotoCheck` (picture_check.py) |

The search, review, ranking and goals agents use the run's tool-calling model (role "search"); every role falls back
to the default model when the customer's chosen model lacks what the role needs (`models.ROLE_NEEDS`). What each
agent decides, and what the server decides instead: [agents.md](agents.md).

Where things are:

```
app/agent/   search_agent.py, review_agent.py, ranking_agent.py, goal_agent.py, qa_agent.py (+ middleware.py): the agents
             tool_loop.py: the loop the first four share
             llm.py (models), prompts.py (loads the prompts), replies.py (what customers read), ...
             graph.py (wires the graph), nodes/ (what each step does), routing.py (which step is next)
app/prompts/ v<version>.yaml: what models are told
app/tools/   builtin.py: the model-callable @tools, their registration and the tool groups
             graph.py: the graph's own @tools (find_country, find_pictures)
             registry.py: permissions, budget, log; settings.py: the deployment's tools
app/plugins/ calendar_years.py: an example plugin @tool
```

Three kinds of things are easy to mix up:
- **model-callable tools**: LangChain `@tool(args_schema=…)` functions in `app/tools/builtin.py` (and the plugin).
  The function name is the tool name, the docstring is the description the model reads (written with line
  continuations, so the model gets one paragraph), and `args_schema` is the Pydantic model of the arguments. Each
  agent is offered the enabled tools of its group (`SEARCH_AGENT_TOOLS`, `REVIEW_AGENT_TOOLS`, `RANKING_AGENT_TOOLS`,
  `GOAL_AGENT_TOOLS`, `QA_TOOLS`, together at the bottom of builtin.py) and refuses a call outside them;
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

1. **Defined**: `@tool(args_schema=CatalogPlanArgs) def search_catalog(option: int = 0, title_words: str = "", *,
   config: RunnableConfig)` in builtin.py (`title_words`: optional, for the text search option only).
2. **Registered**: `register_builtin` adds `ToolSpec(search_catalog, cost="catalog", available=has_catalog, …)`.
3. **Offered**: `search_agent.run` takes `registry.offered(context, SEARCH_AGENT_TOOLS)` (the enabled tools of the
   group: the decorated objects themselves) and calls `model.bind_tools(tools)`.
4. **Selected**: the model answers with a tool call `{"name": "search_catalog", "args": {"option": 1}}`.
5. **Invoked**: the shared loop (`app/agent/tool_loop.py`) refuses a name outside what it offered (and any call after the turn's lookup or decision),
   then `registry.call(name, args, context)`: the permission is checked again, `tool_calls` is charged to the turn
   budget once, the arguments are validated against `CatalogPlanArgs` (an invalid call is refused), and
   `search_catalog.invoke(args, config=context.config())` runs it. `SearchJob.run_option` then refuses an option
   that does not exist, an inferred catalogue number while a stronger page exists (`not_now`), and title words that
   are not our own evidence, before any request.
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
| `find_pictures` | external | flag (the graph runs it, app/tools/graph.py) | Wikimedia Commons pictures (and Smithsonian Open Access when configured) |
| `convert_calendar_year` | local | yes | plugin |
| `compare_with_photo` | external | yes (ranking) | our local comparison of the customer's photo with each result's catalog picture: a verdict (same design, another design, inconclusive, not compared) |
| `score_parameters` | local | yes (ranking) | how each result fits the description and the photo: country, face value, currency, years, design words, colours |
| `search_free_pictures` | external | yes (ranking) | the model's own Wikimedia Commons searches for one result; fitting files are checked and shown |
| `finish_ranking` | none | always on (ranking) | the order of all results with reason codes, checked by the server |
| `search_again` | catalog | yes (review; needs `search_catalog`) | one more search with an untried option (and optional `title_words`); the server runs it as the message's follow-up |
| `ask_before_showing` | none | always on (review) | one question before showing unclear results (fields: other side, years, value, country, colours, inscription, catalogue number); the results are kept |
| `show_results` | none | always on (review) | show the list as it is |
| `write_history_intros` | llm | yes (goals, QA; result phases) | 1-3 sentences for several results, one AI request, our identification only |
| `write_history` | llm | yes (goals, QA; result phases) | one or two paragraphs about one result, one AI request |
| `search_tavily_offers` | external | yes (goals, QA; with `TAVILY_API_KEY`) | one Tavily request (1 credit) with the server-built query; every page checked |
| `search_openrouter_offers` | external | yes (goals, QA; with `OPENROUTER_API_KEY`) | one OpenRouter web search (Exa); same query building and checks |
| `finish_goals` | none | always on (goals) | why the goals agent stops (a reason code; the customer reads our fixed reply) |

The tool groups are `SEARCH_AGENT_TOOLS`, `REVIEW_AGENT_TOOLS`, `RANKING_AGENT_TOOLS`, `GOAL_AGENT_TOOLS` (the four
`GOAL_TOOLS` plus `finish_goals`) and `QA_TOOLS` (its own five plus the four `GOAL_TOOLS`). Each agent's loop may
narrow its group further for the run: no `compare_with_photo` without a customer photo, no `search_free_pictures`
with picture search off, no `search_again` when no untried plan is left or the results are equally strong records,
no shop tool unless buying is a goal or was asked for, and none for a provider that is not configured. Customers do
not switch tools: the Settings page has the AI model, the shopping country, "Save my photos" and the time zone, and
the deployment's defaults apply to everyone (switches saved by earlier versions are ignored and deleted with the
account).

A tool that is not enabled (a deployment without a catalog, or a test) is also off where the graph uses the same knowledge
directly, without a tool call: with `search_theme_knowledge` off there are no reference hypotheses and no motif
notes in replies; with `search_issuer_knowledge` off there are no issuer notes and no "which issuer?" question from
our notes (`app/services/search_flow.py`). Fundamental internal operations (country finder, ranking, unit
comparison, redaction, quota) are code, not tools, and cannot be switched off.

## Tool-calling search agent (`app/agent/search_agent.py`)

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
4. A second catalog call in the same reply is refused ("this turn already has a catalog lookup or a decision"),
   and the loop ends after that round with the outcome `searched`. A second request in the same message would
   also be refused by the turn budget and the metered Numista transport.
5. An illustration (not a recorded run): for "Nepal 1000 rupees with a stupa", with a country page and a text search
   as options, the model may call
   `search_catalog(option=1, title_words="Nepal Boudhanath stupa")` only if every word is in our hypotheses or the
   customer's description; otherwise the call is refused with `invalid_arguments` and the model can choose again.

## Tool-calling review agent (`app/agent/review_agent.py`)

After an unclear automatic search (outcomes `empty`, `unconfirmed`, `ai_only`, `weak`, `ambiguous`; never for **One
more search**, a thematic search or an overview), the model gets our coarse outcome, the listed results' labels, the
untried search options, the fields asked before and the customer's goals, and calls ONE of `search_again`,
`ask_before_showing` or `show_results` (at most 2 rounds; a refused call is an observation it can correct). The
decision is checked by `ReviewJob` and run by the graph: `search_follow_up` (the turn budget gets one more catalog
search), `ask_clarification` with the results held, or the list. Details: [agents.md](agents.md#repeated-searches-and-alternative-strategies).

## Tool-calling goals agent (`app/agent/goal_agent.py`)

The goals agent's tools act on the run's `GoalJob`: the result numbers in scope, our own identification facts
(`ShopFacts`), the profile country, the daily shop allowance, the kept history and offers. The shop tools take
options, never words (`language`, `currency_spelling` from the offered list, `year_strategy`,
`include_catalogue_reference`, `feature` from the offered identifying features); the server builds the query,
reserves the daily search, sends ONE provider request, checks every page (deterministic checks, then the semantic
`OFFER_CHECK`) and returns an observation with the outcome, sites, matched facts, reason counts, `quality`,
`offers_for_this_result` and `shop_requests_left`. `GoalJob.search_shops` shows these steps in order: `_shop_query`
(the model's options), `_earlier_search` and `_check_again` (the same search is never sent twice), `_reserve_request`
and `_new_search` (the allowance; a request not sent is given back). After a successful `finish_goals` every later call of the same reply
is refused (`already_finished`) before it runs or costs anything. At most 5 rounds, 3 provider requests and 2 history writer calls
per run. Details: [agents.md](agents.md#the-customers-goals-history-and-shopping).

## Tool-calling ranking agent (`app/agent/ranking_agent.py`)

After the catalog search, when at least two catalog results are shown (not in an overview), the tool-calling model
orders them (graph node `rank_results`, after `name_items`). The program runs `compare_with_photo` (with a photo)
and `score_parameters` for all results first and puts their labels into the brief (`local_checks`); the tools stay
offered for a second look. It gets the customer's objective (search mode, themes, field statuses) and description
(what the photos showed is already applied to it), and per result only its list number, name, years and Pick or KM number (D27: no N#, no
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
- `finish_ranking`: the order of all results, each with reason codes from `reasons_you_may_give`: the brief lists only
  codes this run could support (`applicable_reasons`); whether one holds for a result is checked at the end.

The server decides what counts: every shown result stays in the list (the model only orders them; AI
suggestions stay after the catalog results; when one item is identified by its photo, the order is guarded by the
customer's facts and the photo's design, see [agents.md](agents.md#retrieval-comparison-and-ranking-of-catalog-candidates)), and a reason is kept only when a tool's result supports it ("closest
to your photo" and "looks like your photo" need the same-design verdict, "looks different" the another-design
verdict; when identifying one item, "free picture found" is no reason: a picture for the card says nothing about
which result is the customer's). The card shows the reasons ("AI ranking: closest to your photo, years fit").
At most 4 rounds; model calls, tool calls, picture searches and downloads count against the turn's budget; a
failure keeps the earlier order. The model calls run with LangSmith tracing off (the results' names and years are in
them); the developer log gets the tools used, their outcomes, the order and, per photo comparison
(`ranking.photo_checks`), the verdict, the best matched points, each catalog picture's width, height, keypoints and
matched points, and the photo's keypoints: numbers only, no picture and no catalog content.

Example: a photo of a 10 hryven note with Ivan Mazepa. The program's `compare_with_photo` finds the 2004–2015
design; its `score_parameters` says the 1918 notes are outside the reading's years; `search_free_pictures(1, ["10 hryvnia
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
- `themes.json`: 28 themes (animals, vehicles, buildings, landscapes, portrait, polymer) with the same, related and
  distinct terms. Expansion is conservative: "steam locomotive" is not every train, "trains" is not "electric
  trains". `app/knowledge/themes.py` expands a customer's word, typo-tolerant ("squarrel");
- `motifs.json`: a small seed of 9 sourced motif notes (which issue shows which theme), each with its Wikipedia source
  and only the facts stated there (Belarus 1992 squirrel, Indian rupee animals, Kenya 2019 series, Swiss 50
  francs 1978 eagle owl). No Numista data, nothing invented; a theme without a verified note (for example cows on
  Indian notes) has none. Validated by `python -m app.knowledge.validate`.

`retriever.py` combines several ways to find a note, all local:
- exact alias match;
- fuzzy match;
- BM25;
- character n-gram vectors (multilingual and typo-tolerant), or multilingual-e5-small embeddings when
  `KNOWLEDGE_EMBEDDINGS=e5` and the model is installed. To install it, build with `--build-arg WITH_E5=1`
  (the `e5` extra in `pyproject.toml`, CPU torch; the model is downloaded into the image at build time, because the container
  file system is read-only). Without it, or if loading fails, the n-gram vectors are used and a warning is logged.
  **Not covered by the test suite**, which runs without the model: the e5 image was built once and the model loaded
  offline (2026-12-22); its retrieval quality has not been measured against the n-gram vectors;
- a filter by period.

The ranked lists are fused with reciprocal rank fusion. The retrieval is *agentic*: the search model decides when
to call `search_issuer_knowledge`, and the graph uses the same index on its own:
- the informative "Banco Nacional" question;
- typo fallback;
- historical issuers.

`make knowledge` rebuilds and validates the data (`app/knowledge/build.py`, `validate.py`).
