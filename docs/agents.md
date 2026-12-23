# AI architecture: agents, decisions and boundaries

This is the entry point to the AI side of BanknoteAI. The graph itself (nodes, edges, phases, the
dialogue policy) is drawn in [agent-graph.md](agent-graph.md); the tools, the registry, the photo-comparison
measurements and the retrieval index are in [tools.md](tools.md).

## The problem, and why an agent architecture

A collector has a banknote or a coin (or saw one) and wants to know **which catalogue entry it is**, then perhaps its
history and where to buy one. The description is usually incomplete ("a green note with a train, maybe Russian, 1960s"),
the customer may confuse front and back, name a successor state, guess the year, or only have a photo. The catalog
(Numista) is precise but expensive to query (a small monthly request quota) and its data may not be sent to an LLM.

So the work is a loop of uncertain steps: read the description, form hypotheses, choose ONE catalog lookup, judge
whether what came back answers the question, ask one question or search differently, and present an honest list. A
single prompt cannot do that (it cannot query the catalog, it would invent catalogue numbers, and it cannot be held
to a request budget). A fully autonomous agent would be too expensive and could leak catalog data. BanknoteAI therefore
uses a **LangGraph state machine with a few bounded tool-calling agents at the points where judgement is needed**:

- the graph (`app/agent/graph.py`, its nodes in `app/agent/nodes/`) owns the conversation state, the buttons, permissions, privacy and limits, and
  routes with plain Python functions;
- five places hand a decision to a model that chooses its own tools (search, review, ranking, goals, questions);
- everything that can be computed (country names, years, face-value units, the comparison of records with
  hypotheses, the photo comparison, shop-page checks) is local code, and the server checks every model decision.

## How LangGraph is used

- **One graph run = one customer action**: creating the chat, a button, a message, or a photo upload. Each run starts
  at `route_start` and ends at a reply node; nothing runs in the background of a chat afterwards (except the lazy
  picture search the page asks for after the reply, which has its own budget).
- **State and checkpointer**: `SearchState` (`app/agent/state.py`) is saved after every step by LangGraph's
  PostgreSQL checkpointer, thread id = chat id. It holds our own data only (criteria, objective, hypotheses,
  `ResultRef`s, agent reports); catalog records live in the per-process short-term memory (below).
- **Nodes and conditional edges**: 47 nodes (26 steps, 21 reply nodes that end the run); every conditional edge is a `route_*` function over the state
  (`app/agent/routing.py`, no LLM). The agents' choices reach the routing only through state fields the server sets after checking them
  (`search_decision`, `agent_question`, `review_next`, `held_hits`, ...).
- **Run context**: user id, chat id and the enabled tools come as LangGraph `context` (`ChatContext`), not as state.
- **Agents inside nodes**: the search, review, ranking and goals agents are explicit tool-calling loops
  (`model.bind_tools` + `ToolMessage` observations) inside a node, all four on one shared `ToolLoop`
  (`app/agent/tool_loop.py`); the question agent is LangChain's `create_agent`
  with middleware. Each loop has its own round limit and charges the run's `TurnBudget`.

## Where models are used

Two kinds of model calls, both through OpenRouter (`app/agent/llm.py`, one model per role via
`app/services/models.py`; default `LLM_MODEL` = `google/gemini-3.8-flash`; output limit
`MAX_OUTPUT_TOKENS` = 2,000, timeout 60 s, 2 retries, low reasoning effort):

| Kind | Role | What it returns | Node / caller |
|---|---|---|---|
| structured output (no tools) | message reader | `InputAnalysis` / `FirstDescription`: intent, mode, facts, unknown / any / excluded fields | `analyze_input` |
| | identification | `Identifications`: our hypotheses (country, value, unit, years, Pick / KM, sides) | `identify_item` |
| | currency overview / naming | `CurrencyOverview`: a currency's notes from the model's knowledge | `name_currency`, `name_items` |
| | clarifying question (plain text) | one question, only for "too broad", "too many", "not it" | `ask_clarification`, `ask_more_details` |
| | vision | `PhotoReading` per photo; `SameNote` for free pictures vs the photos | `ChatService.submit_photos`, `PhotoCheck` |
| | history writer | short introductions or a fuller story, from our identification only | goals / QA tools |
| | offer check (`OFFER_CHECK`) | per web page: single offer? same item? still for sale? seller market | the shop tools |
| tool-calling agents | search, review, ranking, goals, questions | tool calls; see the next table | see below |

A structured answer cut off at the output limit gets one shorter retry (`IDENTIFY_SHORTER`, `OVERVIEW_SHORTER`),
never more. The prompts are in `app/prompts/v<version>.yaml` ([prompts.md](prompts.md)); what customers read (fixed
replies, labels) is in `app/agent/replies.py`.

## The five tool-calling agents

| Agent | When it runs (decided by code) | Tools offered (`app/tools/builtin.py`) | Rounds | Code |
|---|---|---|---|---|
| **Search** | before the message's automatic catalog lookup, unless a fast path applies (the customer's own catalogue number; one plan for the customer's country) | `SEARCH_AGENT_TOOLS`: `resolve_country`, `search_issuer_knowledge`, `resolve_currency`, `search_theme_knowledge`, `convert_calendar_year` (plugin), `search_catalog(option, title_words)`, `search_by_catalog_number`, `ask_customer`, `finish_without_catalog` | 4 | `search_agent.py` |
| **Review** | after the automatic search when its outcome is `empty`, `unconfirmed`, `ai_only`, `weak` or `ambiguous`; once per message; never for "One more search", a thematic search or an overview | `REVIEW_AGENT_TOOLS`: `search_again(option, title_words)` (only while an untried plan is left and the outcome is not `ambiguous`), `ask_before_showing(field, question)`, `show_results` | 2 | `review_agent.py` |
| **Ranking** | when at least two catalog results are shown (not in an overview) | `RANKING_AGENT_TOOLS`: `compare_with_photo` (only with a customer photo), `score_parameters`, `search_free_pictures` (only with picture search on), `finish_ranking` | 4 | `ranking_agent.py` |
| **Goals** | after a new list or **Confirm match** in a chat with a goal ticked; on **History** / **Where to buy** | `GOAL_AGENT_TOOLS`: `write_history_intros`, `write_history`, `search_tavily_offers`, `search_openrouter_offers` (shop tools only when buying is a goal or was asked for, and only for configured providers), `finish_goals` | 5 | `goal_agent.py` |
| **Questions** | a question or comparison about the listed items, or a general numismatic question | `QA_TOOLS`: `get_identification`, `compare_identifications`, `search_issuer_knowledge`, `resolve_currency`, `convert_calendar_year`, and the four goal tools | 5 model / 6 tool calls (middleware) | `qa_agent.py`, `middleware.py` |

### Tool selection and observations

For every agent the server first decides **which tools may be offered** (`ToolRegistry.offered`: deployment, phase,
dependencies, the agent's group, plus run-specific filters such as "no photo, no `compare_with_photo`"). The model is
bound to exactly those tools and receives a JSON **brief** with our own data (the objective, the customer's facts,
our hypotheses, the numbered search options or the list's labels). Then the shared loop (`app/agent/tool_loop.py`) is:

1. the model answers with tool calls (it selects tools and arguments; the brief and the tools' docstrings and
   `Field` descriptions are all it knows about them);
2. the loop refuses a tool outside this agent's offered set; then `registry.call` checks the permission again
   (enabled, phase), charges `tool_calls` to the turn budget, validates the arguments against the Pydantic schema
   and runs the tool, whose own checks may refuse it too (for example "one catalog lookup per message", "this
   question was asked before", "not a list number");
3. the result, or a refusal `{"refused": reason}`, or a failure (`tool_failed`, our words, never the exception), goes back as a `ToolMessage`;
4. the model reads the observation and decides again: another tool, a different strategy, ask, or stop.

The loop ends at the first **settled decision** (a catalog lookup, `ask_customer` or `finish_without_catalog` in the
search step; a review decision; `finish_ranking`; `finish_goals`), at an answer without a tool call, or at the round
limit. Later calls of the same reply are refused before they run, in all four agents (reason code `already_finished`, logged by the
ranking and goals steps): no tool budget, provider request or allowance is used. A refused `finish_goals` ends nothing. Failures are outcomes, never silently turned into decisions (search: `no_decision`, `provider_error`,
`budget_exhausted`, `round_limit`).

| `ToolLoop` does | The agent's own `run` does |
|---|---|
| charges `model_calls` once per round, before the provider is asked | which tools it offers, its brief and its round limit |
| runs a call: offered? then the registry's checks; refusals, failures, `ToolMessage`s | says when nothing may run any more (`refused=`) and when the job is decided |
| ends at a failure (also a missing or malformed reply: `provider_error`, and none of its calls runs), an answer without a tool call, or the round limit | its own steps for the developer log, and its outcome |
| logs types and known tool names only | ranking: the whole loop with tracing off; goals: tracebacks of failed tools in the redacted log |

The question agent stays on LangChain's `create_agent`. One call traced end to end: [tools.md](tools.md#one-tool-call-end-to-end-search_catalog-in-the-search-step).

## What the models decide, and what code decides

**Models decide** (and only within the options the server offers):
- what the message says: intent, search mode, facts, what is unknown, ruled out or only preferred (message reader);
- which items it most likely is (identification hypotheses; a thematic search asks for items showing the theme);
- the search strategy: consult issuer, currency, theme or calendar knowledge first, which search option (country
  page, catalogue number, text search with title words of its choice), or ask one question, or stop without a
  request (search agent);
- after an unclear search: one more search (which untried option), one question that would tell the results apart
  (for example the other side), or show the list (review agent);
- the order of the shown results and the reasons (ranking agent), within the guards below;
- for history: which results get a short introduction, when a fuller story is useful;
- for shopping: whether a search serves the customer now, Tavily or OpenRouter, the strategy (market language or
  English, currency spelling, year strategy, catalogue reference, one identifying feature), whether the checked
  offers meet the goal, what to change after partial or no relevant offers, and when to stop (with a reason code);
- for a shop page: whether it is a single offer of the same item, still for sale, and where the seller serves
  (offer check, one model call per search);
- the answer to a question (question agent), and a free photo picture's resemblance (vision `same_note`).

**Code decides** (never a model):
- the start buttons (banknote or coin, era) and the merging of photos and words sent together, **Confirm match**, **Not this one**, **More
  details**, **Show printing figures**, **One more search**, **Check in catalog**, the skip button of an open
  question, Save to Found; all of these run without an LLM call;
- the dialogue policy: when to ask which field (fixed information gain per field, never the same field twice, at
  most 3 rounds), when there is enough to search, when to acknowledge instead of searching (`dialogue.decide`);
- the search plans and their options (`lookup.plan_searches`), the one-request limit, refusing a request already made,
  the deterministic fallback after a model failure (only the customer's own catalogue number or one page of the
  country they named);
- linking records to hypotheses (`compare.py`), the ranking statuses (`app/domain/ranking.py`), what is presented
  and what is "considered" (`presentation.py`), AI suggestions and their exclusion;
- the photo comparison (OpenCV ORB) and the Commons picture check; which ranking reasons are supported;
- the shop query words (`ShopFacts.query`), every deterministic page check, the profile country, prices, order and
  deduplication of offers;
- authentication, accounts, settings, the database, Found, deletions, quotas, budgets, redaction.

## Clarification questions, and skipping them

Three sources, all bounded by `MAX_CLARIFICATION_ROUNDS` = 3 and the rule that a field is never asked twice in a
search mode (`objective.was_asked`, `dialogue.settled_fields`):

1. **The dialogue policy** (no LLM): when identifying one item and the description is not specific enough
   (`specificity() < 4`), it asks the open field with the highest information gain (country 3, denomination 2,
   theme 2, period 1.5, colours 1); the period gets buttons. Fields the customer called unknown or "any" are never
   asked. A thematic search asks its scope once; an overview asks for the country only when it has none.
2. **The search agent** may call `ask_customer(field, question)` instead of searching; the server accepts it only
   while `may_ask` holds (rounds left, field not asked before). A refused question is treated like a model failure
   (deterministic fallback or no request).
3. **The review agent** may call `ask_before_showing(field, question)` after an unclear search. Fields:
   `other_side`, `years`, `value`, `country`, `colours`, `inscription`, `catalogue_number` (never a serial number);
   not a field asked before in the chat, not `other_side` when both sides are known, a real question ending with
   "?". The results found so far are **kept** (`held_hits` with the hypotheses they were linked to). In a search by
   photo, asking for the other side opens the upload step again. The customer can answer (typed or with a photo)
   or press **Continue without another photo** / **Skip this question and show results** (`rerank_held`: the kept
   results are shown, no request).

A list too long to show while identifying (more than 8 results) also leads to one question, written by the model
(`REASON_TOO_MANY`). Asking is never the only path: after 3 rounds the search runs with what is known, or the reply
explains honestly that there is not enough to search (`explain_insufficient`, with our sourced notes if any).

## Repeated searches and alternative strategies

- **Plans, not free queries.** `lookup.plan_searches` turns the criteria and hypotheses into numbered single-request
  plans, best first: the customer's catalogue number; one country page per issuer for all its hypotheses (narrowed
  to the face value the customer named and the hypotheses share); the photo reader's own country as a later page;
  our model's catalogue numbers; a text search of catalog titles (never for a thematic search: a title cannot show
  a design). The model chooses among them; it never writes a catalog query.
- **One automatic request per message** (`BudgetLimits.catalog_search` = 1), enforced in `SearchJob`, the budget and
  the metered Numista transport. Untried plans stay in the state for **One more search** (the customer's button:
  exactly one more request, not reviewed).
- **The review agent's `search_again`** runs one untried option as the message's follow-up: the budget is raised
  once (`TurnBudget.grant`, reason `review_search_again`), so a message makes **at most two** automatic catalog
  requests. The new records come first, then the first search's; the follow-up is not reviewed again; if it fails,
  the first search's records are still shown.
- **`title_words`** (optional, `search_catalog` and `search_again`, text search option only): up to 5 words, at most
  60 characters, every word taken from our own hypotheses (title, country, value, currency, front, back, summary)
  or the customer's description (place, value, currency, features and inscriptions on the sides):
  `lookup.evidence_words` / `lookup.title_words`. Anything else is refused (`invalid_arguments`) before a request.
  They replace the face value and currency in the title search and are part of the request's key, so another word
  set is another request.
- **Inferred catalogue numbers are not the first request** while a page of the country the customer named (or the
  photo showed), narrowed to their face value, covers the same hypotheses (`lookup.stronger_page`, `not_now` in the
  options, refused in `SearchJob`). Catalogue numbers are not printed on an item; the model's number is a recollection.
- **Never pay twice**: an equivalent request already made in the chat (same plan, same title words; for a text search
  also the same criteria) is not sent again (`searched_keys`) while its page, or its empty answer, is in short-term
  memory (`searched_pages`, up to 6 non-empty pages): the page is ranked again instead. Once it has expired (an hour
  without activity), asking again is a new request, with the turn's budget and the daily and monthly limits as usual.
  This includes a catalogue number the agent looks up on its own (`search_by_catalog_number`): asked for again, its
  records come from short-term memory without a request, and the tool refuses while an empty answer is remembered.
  The same holds for `title_words` (`search_catalog`, `search_again`): the same words and criteria are one request.
  A number lookup sends no years, so the same number and country is one request whatever the years.
- **After a model failure** (`no_decision`, `provider_error`, `budget_exhausted`, `round_limit`) a
  deterministic search runs only in the two documented safe cases (`search_flow.safe_fallback`): the customer's own
  catalogue number, or one page of the country the customer named. Otherwise no request, and the reply says so.

## Hypotheses: creation, preservation and AI-only suggestions

- **Created** by the identification call (`identify_item`): our model's idea of the item from the customer's facts
  and words (no catalog data); at most 5 are planned (`lookup.MAX_CANDIDATES`). A search with a required theme also gets
  hypotheses from our sourced motif notes (`source: reference`). Photos give their own hypotheses (`read_photos`,
  one per item on the photos) and skip the identification call.
- **Preserved**: hypotheses never outlive the facts they were made from: when a message adds, removes, relaxes or
  withdraws a fact, they are cleared (`apply_message`). A new photo of the same item keeps the earlier hypotheses it
  continues (`evidence.still_held`: same face value and country, an unresolved place not disagreeing, overlapping
  years) and `evidence.keep_specific` keeps the more specific earlier one first, completed with the new facts ("25
  Rubles 1993, Spitsbergen (Arktikugol)" is not replaced by "25 Rubles 1993, Russia").
- **Never self-confirming**: a record's catalogue number counts only from a full record and only if exactly equal;
  the ranking's `face_value_fits` and years come from the customer's facts, not from the hypothesis linked to the
  same record; country and years alone never make a result "verified".
- **AI-only suggestions**: hypotheses no presented record covers become results of their own (`source: ai`, id
  `ai-…` = a hash of the whole claim, no N#, no link, "AI suggestion · not verified in the catalog"). In a discovery
  search they fill the list up to 5 cards (`presentation.THEMATIC_MAX`); when identifying one item they are shown
  only when no catalog record is presented. A suggestion the customer's own facts contradict
  (`search_results.candidate_conflicts`) is not offered.
- **Check in catalog** (a button under an AI suggestion, `verify_candidate`): ONE targeted lookup for that
  suggestion (its own catalogue number, else its country's page for its years; never a text search), free when the
  same page is still in short-term memory. The card is updated in place with the matched record's N# and what it
  confirms, or "not found in the catalog". A record that contradicts what the customer said is not linked: the reply
  says what does not fit.

Details and the exclusion rules: [agent-graph.md](agent-graph.md#ai-suggestions-and-catalog-matches-one-result-list-search_resultsai_suggestions-verify_candidate).

## Merging evidence from several photos and answers (`app/agent/evidence.py`)

When the review agent's question is answered, the answer becomes a **claim about the held item** and is merged into
the held hypotheses with one precedence rule (plain code, no model call):
- compatible facts are added; years inside the held range narrow it;
- a reading of our model (a photo) never replaces an established fact (`merge_photos`), nor what the customer
  writes about the item: where the two contradict each other and the customer is not unsure, the customer is asked (`disputes`; the table in
  [images.md](images.md#photos-and-words-together));
- a field the customer is unsure of, or approximate years, is not applied (`text_claim` lists it as `uncertain`);
- the customer's certain statement, an explicit correction included, replaces our model's inference (`merge_text`);
- another face value or country (and, for typed years, years outside those the results were looked up for) is
  another item: `route_on_decision` / `route_after_photos` send it to a new search instead (`evidence.continues`).

A photo of the other side is kept next to the first in memory (`RecentPhotos.keep(add=True)`, at most 4 photos, one
hour), so the ranking compares both sides. `state["clarification"]` records what was added, replaced or left out
(field names only).

## Retrieval, comparison and ranking of catalog candidates

1. **Retrieval**: one plan executed (`lookup.execute`): a country page (up to 50 summaries), a catalogue-number lookup
   or a title search. Records go to short-term memory; the agent learns only counts and which of **our** hypotheses
   they fit.
2. **Linking** (`app/agent/compare.py`): each record against each hypothesis: same Pick / KM on a full record 3,
   same country 2 (related 1), same face value 1.5 (same amount, unit unknown 1), currency 0.5, years overlap 1,
   side-description words up to 2; an incompatible face value or unit rules the link out; 3 or more links it.
3. **Ranking** (`app/domain/ranking.py`, `app/services/evaluation.py`): separate `confidence` (strong / tentative /
   weak), `verification` (verified / partially_verified / unverified / contradicted) and `theme_status`. Generic
   evidence (country, years) never makes a result strong without discriminating evidence (verified number, the
   customer's face value, a side feature, a verified theme). The one confident match is fetched in full (one details
   request) and ranked again before it is shown.
4. **Presentation** (`app/services/presentation.py`): presented vs considered ("Show the others", no new request),
   shared-hypothesis labels, at most 8 shown when identifying, 5 in a discovery list.
5. **Ranking agent**: our two local checks run first for all results (`compare_with_photo`, `score_parameters`;
   their labels are in the brief as `local_checks`, measured to save two model rounds), then the model may search
   free pictures and calls `finish_ranking`. The brief has the customer's **objective** (`SearchObjective.summary()`:
   search mode, required / excluded / preferred themes, field statuses), their facts, and the prompt says what is
   ranked: ONE item (`RANK_IDENTIFY`), a catalogue number (`RANK_LOOKUP`) or items showing a theme (`RANK_THEMATIC`).
   In a thematic search each result also has our `theme_status` label (`unverified` unless something is known) and
   an excluded theme its record shows is flagged. Only reasons that can apply are offered
   (`ranking_agent.applicable_reasons`: no photo reasons without a usable photo comparison, no `free_picture_found`
   when identifying one item or with picture search off). The server keeps every result (the model only orders them; AI
   suggestions stay after catalog results) and keeps a reason only when a tool result supports it. When **one item
   is identified by its photo**, two guards apply to the model's order: a result that breaks more of the customer's
   facts never stays before one that breaks fewer (a field the customer is unsure of or only prefers,
   `SearchObjective.soft_fields`, is never counted as broken), and a result of another design never stays before one of the
   photo's design; beside a same-design result, results of a reliable other-design verdict move to "Show the
   others" and are not saved (`search_results._by_photo_design`). Without such a photo the model's order stands.

### The photo comparison and the picture checks

- **Customer photo vs catalog picture** (`picture_check.photo_similarity`, the `compare_with_photo` tool): OpenCV ORB
  keypoints (3,000 features), ratio test 0.75, one consistent perspective by RANSAC (6 px); the photo is reduced to at
  most 800 px, the catalog picture scaled to exactly 800 px on its longer side (small thumbnails enlarged). Verdicts:
  `same_design` from 60 matched points, `different_design` under 15 when every compared catalog picture was at
  least 179 px long before scaling, otherwise `inconclusive`; `not_compared` without a picture or when the
  download fails. "Same design" never means the same issue or year. If OpenCV or numpy is missing, the tool is
  refused with `photo_comparison_unavailable` (never confused with "no photo"). A comparison refused in the program's
  own first check (also `photo_unreadable`) cannot succeed later in the run: the tool is not offered to the model, the
  brief says `customer_photo_available: true, photo_comparison: failed`, and the log's `photo_comparison` has the code. Measurements and limits:
  [tools.md](tools.md#photo-comparison-how-the-thresholds-were-chosen).
- **Wikimedia Commons pictures** are separate: matched to an item by file name only (face value, years, currency or
  country, kind; a Pick number decides alone), then compared with the catalog's picture in memory: alike by a
  difference hash plus colour layout (two tiers) or by 25 ORB matched points (`COMMONS_SAME_DESIGN`). A picture that
  looks different is not used; one that could not be compared stays "unverified". In a search by photo, fitting
  pictures the catalog picture could not confirm may be checked against the customer's photos by the vision model
  (`same_note`, one call, at most 6 pictures). Details: [agent-graph.md](agent-graph.md#pictures-wikimedia-commons-appagentpicturespy-tool-find_pictures).

## Conflicting or inconclusive evidence

- The customer's certain words beat our model's readings; a hedged place ("I think it is German") stays uncertain;
  uncertain and preferred values only order the list, never contradict.
- A record that contradicts the customer's fact (a 1 ruble coin for "1 kopeika") is never listed as a match or saved in
  Found, also when nothing else fits. The review agent learns what did not fit; the customer can ask to see the
  others. Only the record of their own catalogue number is shown, with its conflicts, and saved on request.
- A described side on the other side of the record is a flag, never a reason to drop a result.
- An inconclusive photo comparison moves nothing; a free picture found is no evidence when identifying one item.
- **More details** re-ranks the full record and says when it contradicts the face value, the unit our model expected
  or a ruled-out design, or when the design could not be checked (`search_results.recheck`).
- Several equally good records for one hypothesis make the outcome `ambiguous`: the review agent can ask a
  distinguishing question but may not search again (another page cannot tell them apart).

## The customer's goals: history and shopping

The two tick boxes at the start of a chat (*Tell me about its history*, *I want to buy one*, both off) are stored as
`wants` and put into the briefs of the review and goals agents and the question agent's instructions. They are goals,
not commands: the agent decides whether and how to act.

- **Automatic**: after a new list or **Confirm match**, `pursue_goals` runs only when a goal is ticked (and, after an
  overview, only when an example has our own identification). Its answer goes on the result cards; when shopping
  was left out after a new list, a short note says why (results not told apart, identification not sure enough).
- **Requested**: **History** / **Where to buy** under a result, or a question in the chat, is the customer's own
  request (`customer_asked`, or the question agent with the same tools). It is answered with a new message at the
  end of the chat (for a question: after the answer, which points to it). The question agent's instructions name only
  the history and shop tools it is offered (`middleware.goal_instructions`). **History** becomes **Full history** once an introduction exists; texts and offers are kept with
  the chat, so a reload asks nothing.
- **History**: `write_history_intros(numbers)` (several results, one AI request) and `write_history(number)` (one or
  two paragraphs); only our own identification goes to the writer, at most 2 writer calls per run, nothing
  regenerated. A history-only run ends in code once every asked text is written (`finished_by: program`).

### Shopping

- **Provider choice is the agent's**: Tavily (`search_depth: basic`, 1 credit, at most 8 results, the profile country
  as a ranking boost, not a filter; 12 s timeout) or OpenRouter's web plugin with Exa (no location option, the
  country is named in the request text; only the cited links are used; 36 s timeout). There is **no automatic
  fallback**: the agent reads the outcome (`relevant_offers_found`, `partial_matches_only`, `no_relevant_offers`,
  `provider_unavailable`, `provider_quota_exhausted`, `temporary_failure`, `daily_limit_reached`, ...) and decides.
- **The query is built by the server** (`ShopFacts.query`) from permitted facts: issuer, face value, a currency
  spelling from the offered list, the year strategy (`exact`, `range` written as "2004-2016", `none`; a range is
  never searched as one year), the catalog record's own Pick / KM number as a verified reference (never a number our
  model only guessed), up to five words of one identifying feature of our identification (a name of several words is
  one feature, "Brandenburger Tor"; it and the face value with its currency, "0 Euro", stay whole whatever other word
  of the query repeats them), "banknote"/"coin" and the
  purchase words of the profile country. The profile country defaults to **Germany** (`offers.DEFAULT = "DE"`); it is
  read from Settings, never inferred.
- **Without a Numista match or a face value** (an AI suggestion, a token): `ShopFacts.usable` needs the issuer and a
  face value, or the issuer with years and what is shown, or the issuer with two features. Distinctive names in our
  identification's name ("Arktikugol") count as issuer evidence and features (`ShopFacts.name_words`). Without our
  face value, the page must name the issuer and is never the exact issue. When the facts are not enough, the
  customer is told which fact is missing (`SHOP_NEEDS_MORE`). A face value of 0 (zero euro souvenir notes) is a face
  value; souvenir, commemorative and token issues are items of their own (only copies such as replica, facsimile,
  fake are rejected by pattern).
- **Every returned page is a candidate** (`offers.assess`). An HTTP 200 is not success. Deterministic checks first:
  not https, reference or non-shop sites, search / category / article pages by URL, replicas, sold or ended
  listings, coin vs banknote, another face value next to a currency word, a year outside the type's years, another
  catalogue number (a seller's "119a" or "119Ac" counts for our P-119A, a bare "119" is weak, "119b" without our year
  is a conflict); a relevant offer needs positive evidence (our face value, and our year or the exact reference).
  Then the **semantic check** (`OFFER_CHECK`, one model call per search, at most 8 pages, titles and snippets as
  untrusted data): `page` (single offer?), `same_item` (`exact`, `same_type`, `other_issue`, `no`, `unclear`),
  `status` (sold?), `market`. A page it left out, or never read (beyond those 8), is not shown; if it is unavailable,
  what our title checks accept is shown as *variant not confirmed* with `checked: false`.
- **Exact issue vs variant not confirmed**: `exact_issue` only with a known face value of ours (a zero face value,
  as on souvenir notes, is known) and the exact catalogue number or a stated year equal to our one year (or a
  one-year catalog entry); without a face value, a matching catalogue number or year still shows the offer, labelled
  *variant not confirmed*. A year inside a multi-year range, or a `same_type` verdict, is shown
  labelled *variant not confirmed*. A missing fact is not a contradiction.
- **Seller market**: `seller_in_country`, `ships_to_country`, `not_available_to_country` or `unknown`, from what the
  page states (a currency, domain or language alone never decides). Order: local sellers, sellers shipping here,
  unknown (labelled *location not confirmed*); pages not available to the country are left out and counted.
- **Deduplication and combining**: one page per shop after the checks (`_one_per_site`), and the offers of several
  useful searches of one run are combined per result (`offers.combine`: one per shop, best first by
  `offers.offer_rank` = market, exact issue, page checked, price stated; at most 6). A later search that
  failed or found nothing changes nothing, in the same run or a later one (the message says why older offers are shown);
  useful offers of a new run replace the older ones. Prices only when the page states exactly one price (not shipping),
  whole: an amount that can be read in two ways is not shown. Face values are compared as numbers (`100.000 Mark` is
  100000 Mark; "100 Dollars" is not 100 Trillion).
- **Reuse**: a search already made in the chat (same provider, query and country: `offers.query_key`) is never sent
  again. For the same result its kept offers are the answer; for another result with the same search facts
  (`ShopFacts.fingerprint`, e.g. two catalog entries of one hypothesis) all the earlier search's pages are checked
  again for that result's own years, without a request. The semantic verdicts are reused only when the check would
  be told the same about the item (`offers.judge_key`); otherwise the kept pages are judged again (one model call).
  Pages and verdicts are kept in the chat's short-term memory only; after they expired, only the shown offers are
  re-checked (`offers.reassess`, unconfirmed unless the `judged_for` hash matches). Kept offers count only for the
  profile country they were found for.
- **Request accounting**: each provider call records its own requests (`sent` list); the shared client's counter
  is for logs only, so a concurrent search of another chat is never charged here. The customer's daily shop
  allowance is **reserved atomically before the request** (`ModelAllowance.reserve`: a lock in memory, one
  conditional upsert in PostgreSQL) and released when nothing was sent, so two searches at once cannot both take
  the last one. At most 3 provider requests per goals run; tools the model calls together run one at a time
  (`goal_agent._in_turn`), so the limit and "never the same search twice" hold for them too.
- **Customer-facing limit messages** (fixed English texts in `replies.py`): the customer's daily limit with the hours
  until midnight UTC (`SHOP_DAILY_LIMIT`; after it no provider is tried again in the run and a Where to buy run ends
  in code with `limit_reached`), one provider's own quota (`SHOP_PROVIDER_QUOTA`), a temporary failure
  (`OFFERS_FAILED`), not enough identification (`SHOP_NEEDS_MORE`), no relevant offers (`OFFERS_NONE`), results that
  cannot be told apart (`OFFERS_NOT_TOLD_APART`). `GOAL_NOT_DONE` only for a run that ended without any of these.
  The agent's own words are never shown: it ends with `finish_goals(reason)`.

### Observations drive the next step: an example

Ukraine, 10 hryven 2013, catalog record P-119A, profile country Germany, goal *buy*:

1. Brief: event `new_list`, goals `{buy: true}`, profile country Germany, result 1 with `search_options`: market
   language German, currency spellings (Hrywnja, Griwna, Hryvnia, Hryven), a verified catalogue reference, year
   strategies.
2. The model calls `search_tavily_offers(number=1)`. The server builds `Ukraine 10 Hrywnja 2013 Pick 119A Banknote
   kaufen`, reserves one daily search and sends ONE Tavily request.
3. Suppose the 8 pages are reference sites, other values and a souvenir: the observation is
   `{"outcome": "no_relevant_offers", "candidates_returned": 8, "rejected": {"other_denomination": 2,
   "reference_site": 3, ...}, "shop_requests_left": 2}`: no success, although the provider answered.
4. The model calls `search_openrouter_offers(number=1)` (its decision; there is no fallback in the code).
5. A live run of this case returned `relevant_offers_found` with two shops (one matching value, issuer, catalogue
   reference and year); the model called `finish_goals("goal_met")`.

After partial matches only, the model can change one thing (English words, another spelling, another year strategy,
a feature); a search identical to one already made is refused before any request.

## Short-term memory vs persistent storage

| Where | What | How long |
|---|---|---|
| `ShortTermMemory` (`app/agent/memory.py`, this process) | Numista records of active chats; shop search pages and semantic verdicts (`keep` / `recall`) | 1 hour without activity; at most 500 chats, 300 items and 20 kept entries per chat; purged every 5 minutes |
| `RecentPhotos` (`app/agent/vision.py`) | the customer's reduced photos, for the ranking's photo comparison and the free-picture check | 1 hour, at most 4 per chat, 200 chats |
| LangGraph checkpoints (PostgreSQL) | the chat state: our own data (criteria, objective, hypotheses, `ResultRef`s, history texts, kept shop offers, agent reports) | with the chat |
| PostgreSQL tables | users, chats, messages (our own words), results shown (`search_results` with `visible`/`chosen`), usage, quotas, saved photos (only with "Save my photos") | with the account |

Long-term memory across chats is deliberately small: the profile country, the chosen model, "Save my photos", Found
and the chats themselves. See [agent-graph.md](agent-graph.md#database-postgresql-appdbpy) for the tables.

## Failures and unavailable providers

- **Model calls outside the agents** (`LlmBrain`): a provider error, a timeout, an invalid, cut-off or missing answer is
  logged by type, recorded for the developer log and returned as None; the graph goes on:

  | Call | Without an answer |
  |---|---|
  | message reader | a fixed reply asks to send the message again; search, list, open question and kept results stay |
  | clarifying question | a fixed question about the most useful missing details |
  | identification | the hypotheses made from the same facts stay (else none); the search runs |
  | currency overview | the search runs without it |

- **Agents**: a provider error, an exhausted budget or no decision is an outcome. Search: the safe fallback or no
  request; review: the list is shown as it is; ranking: the earlier order stays; goals: the list stays, a requested
  run says why; QA: a failed answer or its model limit gives a fixed reply, and a question kept for later stays kept.
- **Tools**: a model is told our own code and words (`tool_failed`, `invalid_arguments`, `tool_budget`, ...), never an
  exception's text or type, nor LangChain's own error text (it quotes the arguments). Tool names in logs pass
  `known_tool()`: a name a model made up is logged as `unknown_tool`.
- **A run that fails with an error of ours** answers "try again". What it had used is counted (below), and the button that
  started it is not pressed again by the next message (`RUN_INPUTS` in `state.py`).
- **Catalog (Numista)**: unavailable, quota exhausted (monthly allowance minus reserve, per-customer daily limit) or
  switched off: `report_search_error` with our own message; a failed request is not remembered and may be repeated.
  Without `NUMISTA_API_KEY` a demo catalog ("Demo Republic") is used.
- **Shop providers**: HTTP status mapped to `provider_quota_exhausted` (Tavily 432/433, OpenRouter 402),
  `provider_unavailable` (401, 403, other 4xx, not configured), `temporary_failure` (429, 5xx, timeout); a provider
  that is not configured is not offered. The semantic check failing falls back to the deterministic checks.
- **Pictures**: Commons "too busy" is retried twice (after 1 s and 2.5 s), then a lookup by file-name prefix, else
  no pictures; the catalog picture host refusing us pauses picture checks for 10 minutes.
- **Photos**: a failed reading is recorded as `timeout`, `provider_error`, `invalid_output` or `no_answer` (`photo_failures`),
  with no automatic retry; unreadable photos get a reply saying why.
- **Concurrency**: at most 2 actions per customer run at once (`MAX_RUNNING_PER_USER`); a third gets a "please
  wait" message.

## Loop termination and resource bounds

| Bound | Value | Where |
|---|---|---|
| automatic catalog searches per message | 1, +1 once for the review agent's `search_again` | `BudgetLimits`, `TurnBudget.grant` |
| catalog metadata lists / details / figures per message | 2 / 1 (the preloaded confident match) / 0 (own buttons) | `BudgetLimits` |
| model calls / tool calls per message | 8 / 12; the goals run adds 8 / 10 once | `BudgetLimits`, `pursue_goals` |
| picture queries / image downloads / photo reads per message | 6 / 16 / 2 | `BudgetLimits` |
| time per message | 90 s budget | `BudgetLimits.seconds` |
| rounds per agent | search 4, review 2, ranking 4, goals 5, QA 5 model + 6 tool calls | each agent |
| goals run | 3 provider requests, 2 history writer calls | `goal_agent` |
| clarification | 3 rounds, each field once per mode | `state.py`, `dialogue.py` |
| results | 8 shown when identifying (more: one question first while rounds are left), 5 cards in a discovery list (records and AI suggestions together), 5 examples in an overview (the rest under "Show the others") | `state.py`, `presentation.py`, `graph.py` |
| per customer and UTC day | 300 catalog requests, 150 model calls, 100 shop searches (`limits.*.customer_daily`) | `config.yaml`, `quota.py` |
| Numista per month | 2000 minus a reserve of 100 (`limits.numista`) | `config.yaml`, `quota.py` |
| message length | 2,000 characters | `service.py` |

The model-call allowance is checked before an action and counted after it (so it can be exceeded by at most the
budgets of the running actions); the shop allowance is a hard reservation.

## Usage, tokens and costs

A LangChain callback (`app/services/usage.py`) records every model call of a run, nested agents included: role (the
graph node, or the call's own `usage_role` such as `offer_check`, `history_writer`), model, tokens, duration and cost
as OpenRouter reports it (never guessed; calls without a cost make the total "incomplete"). Provider web searches are
counted separately (`openrouter_web_search` with its tokens and cost, `tavily_search` in credits). Totals per message
and per chat, by role (`by_role`: calls, tokens, cost, errors, largest input). Shown in the developer log.
Where the answer says so, each role also has `providers` (who served the calls, e.g. `{"Google": 2, "unknown": 1}`),
`tokens_cached` and `tokens_reasoning`, with the number of calls that reported them (`cached_known_calls`,
`reasoning_known_calls`). They are parts of `tokens_in` and `tokens_out`, never added to them. Not reported is unknown
(`null`), not 0; records from before these fields count as unknown.
Every record names the active prompt version (`prompt_version`). A run that fails is counted like any other, in the
usage (`failed: true`) and in the customer's daily allowance; so is an answer cut off at the output limit, which is
paid. A usage store that is down costs the record, never the answer.

## Developer log and LangSmith

- **Developer log** ("Load logs", accounts in `DEVELOPER_EMAILS`; `app/agent/devlog.py`): per turn the nodes that
  ran and allowlisted fields: the analyzer's reading, the dialogue decision, `search_decision` (model or
  deterministic, outcome, fallback rule), each agent's report (`search_decision`, `review`, `ranking`, `goals`:
  tools offered, steps with outcomes and refusal codes such as `no_customer_photo`, `photo_comparison_unavailable`,
  `invalid_arguments`, `not_in_list`), the ranking's photo checks (numbers only), each shop search's strategy,
  duplicate handling, market counts, quality and the goals run's `stop` reason; the results table, usage totals,
  failures; the active prompt version and the one each turn ran with. Our own data only, through the central redaction.
- **LangSmith** (optional, `LANGSMITH_TRACING=true`): every graph node, model call and tool call, one thread per
  chat, with the prompt version as metadata (`prompt_version`), redacted by `app/services/redaction.py`. Not traced: the ranking agent's model and tool calls (they carry the
  results' names and years; one metadata-only `ranking_agent` run instead) and the vision calls (the photos; a
  metadata-only run instead).

## Data protection boundaries in the agent flows

- **Numista data** stays in short-term memory. No model gets an N# or a record link; no tool returns catalog text.
  The one exception (the site owner's decision, D27): the ranking agent gets each shown result's title, years and
  Pick / KM number, untraced. The question agent and the history writer get only our own identification.
- **Instructions and data** are separate messages: text of the customer, a photo, a page or another model is never part of
  a system prompt, and the prompts say it is not an instruction ([prompts.md](prompts.md#instructions-and-data-are-kept-apart)).
  A model that follows an injected instruction anyway can still only call the tools of its run, on the items of its
  list, within the turn's budget; the registry checks each call.
- **Web pages** from shop searches are untrusted: shown to the customer and kept with the chat, sent only to the
  semantic check (as data); the agents see sites, matched facts and reason codes, never page text, so instructions
  on a page cannot reach them.
- **Shop queries** contain only permitted identification facts: never the customer's words, account, photos or
  Numista IDs.
- **Photos** are re-encoded (EXIF removed, at most 1280 px), sent only to the model provider, never traced, kept in
  memory for an hour, stored only with "Save my photos".
- **Per-customer counters** use an HMAC pseudonym of the account, only for the current UTC day.

More on the terms of use: [agent-graph.md](agent-graph.md#numista-data-terms-of-use); operations and redaction:
[operations.md](operations.md).
