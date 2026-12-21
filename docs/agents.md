# AI agents and decision boundaries

BanknoteAI is a LangGraph application. The graph (`app/agent/graph.py`) owns the conversation's state, the buttons,
permissions, privacy and limits. At five points it hands a decision to a **tool-calling agent**: the model is offered
LangChain `@tool`s (`app/tools/builtin.py`), calls them, receives each result as a `ToolMessage` observation, and
decides what to do next: call another tool, change strategy, ask the customer, or stop. The server checks every call
(`ToolRegistry.call`: permission, phase, turn budget, log) and the agent's choice then drives LangGraph's
conditional routing.

## The agents and their tools

| Agent | When it runs | Tools the model can choose | Code |
|---|---|---|---|
| **Search** | before every automatic catalog search | `resolve_country`, `search_issuer_knowledge`, `resolve_currency`, `search_theme_knowledge`, `convert_calendar_year`, `search_catalog(option)`, `search_by_catalog_number`, `ask_customer`, `finish_without_catalog` | `search_agent.py` |
| **Ranking** | after a search with results | `compare_with_photo`, `score_parameters`, `search_free_pictures`, `finish_ranking` | `ranking_agent.py` |
| **Review** | after a search whose outcome is unclear (empty, weak, AI-only, nothing linked, or several equally strong records) | `search_again(option)`, `ask_before_showing(field, question)`, `show_results` | `review_agent.py` |
| **Goals** | after a new list or a confirmed result when the customer ticked *history* or *buy*; on **History** / **Where to buy** | `write_history_intros(numbers)`, `write_history(number)`, `search_tavily_offers(number, options)`, `search_openrouter_offers(number, options)`, `get_identification`, `search_issuer_knowledge` | `goal_agent.py` |
| **Questions** | a question about the results (or a general one) | `get_identification`, `compare_identifications`, `search_issuer_knowledge`, `resolve_currency`, `convert_calendar_year`, and the four goals tools | `qa_agent.py` (LangChain `create_agent`) |

## What the agents decide

- **Search strategy**: whether to consult the issuer, currency or theme notes first, which catalog option to
  run (country page, catalogue number, text search), or to ask a question or stop without a request.
- **Ranking**: whether to compare the customer's photo with the candidates, which results to look for free
  pictures of, and the final order with reasons.
- **After an unclear search**: whether one more search is worth it (and with which untried option), whether one
  question would tell the results apart (for example a photo of the back, when variants differ there), or to show
  the results as they are. The customer's goals are in its brief: history alone tolerates an uncertain variant,
  buying a specific variant does not.
- **History**: for which results a short introduction helps, several in one call; after a confirmation, the
  fuller story; whether the evidence is enough (a story of the series when the exact variant is uncertain).
- **Shopping**: whether a shop search serves the customer now (a confirmed or sure result, or the item they asked
  about), which provider and search strategy (market language or English, currency spelling, with or without the
  year or the catalogue reference), whether the checked results met the goal, and what to change after partial or
  no relevant offers (another strategy or provider) or a provider problem, or to stop and say honestly that no
  suitable offer was found.
- **When to stop**: every agent ends by answering without a tool call (or with its finishing tool).

## What Python enforces (never the model)

- The buttons: banknote or coin, the period, photo or description, Confirm match, Not this one, More details
  (technical catalogue data from Numista, only on the customer's click), One more search, Show the results now.
- Authentication, accounts, settings (the profile country is read from the account, never inferred), the
  database, Found and deletions.
- **Privacy**: no Numista text, ID or link ever reaches a model or a web search; the history writer gets only our
  own identification; shop queries are built by the server from permitted fields (face value, currency, issuer,
  year, the catalog record's own Pick / KM number as a verified reference; never a number our model guessed): the
  model only picks options, never words.
- **Shop results are candidates**: every page a provider returns is checked before it is shown
  (`offers.assess`): deterministic conflicts (another face value, year outside the type's years, another catalogue
  number, coin vs banknote, replica or souvenir, sold, reference sites, search / category / article pages), positive
  evidence (our face value, and our year or the exact reference: a seller's "119a" or "119Ac" counts for our P-119A,
  a bare "119" only with the year, "119b" without our year is a conflict), then a semantic check by the model of the pages' titles and
  snippets as untrusted data (single offer? same item? still for sale?). An HTTP 200 is not a success. Prices only
  when the page states one price for the offer (not shipping, not other items). The agents see only sites, matched
  facts and reason codes, never page text, so instructions on a page cannot reach them.
- **The ranking's order**: the model's order stands, within two guards from our own evidence: a result that breaks
  more of the customer's facts (country, face value, currency, years) never goes before one that breaks fewer, and,
  with a photo comparison, a result of another design never goes before one of the photo's design. Without a
  comparison only the facts guard applies (it used to fall back to the local order and discard the model's).
- **The list when identifying one item**: a record that contradicts one of the customer's facts is not shown or
  saved next to a clear match (every fact fits and is verified) for the same hypothesis; it stays under "Show the
  others". Several equally good records, near misses without a clear match, discovery lists and a second item's
  records are not affected.
- **Scope**: every tool call names list numbers of the current list; anything else is refused.
- **Limits**: one catalog request per message, raised once (to two) only when the review agent chooses
  `search_again`; Numista's daily and monthly quotas; AI calls per customer and day; 20 shop searches per customer
  and day across both providers; per agent run a round limit (search 4, review 2, goals 5) and per goals run at most
  3 shop requests and 2 history writes; a search already made in the chat (same provider, query and country)
  is refused before any request; history already written is not written again and is kept with the chat, so a
  reload asks nothing.

## How the customer's intentions reach the agents

The two tick boxes at the start of a chat (*Tell me about its history*, *I want to buy one*, both off) are stored
as `wants` in the chat state and put into the briefs of the review and goals agents and into the question agent's
instructions, for the whole chat. They are goals, not commands: the agent still decides whether and how to act on
them. A **History** or **Where to buy** click, or a question in the chat, is the customer's explicit request and
becomes the goals agent's event (`customer_asked`).

## Observations drive the next step: an example

The first production test (Ukraine, 10 hryven 2013, P-119A, profile country Germany) as the improved code handles
it:

1. The goals agent's brief: event `new_list`, goals `{buy: true}`, profile country `Germany`, result 1 with
   `search_options`: market language German, currency spellings `Hrywnja, Griwna, Hryvnia, Hryven`, a verified
   catalogue reference.
2. The model calls `search_tavily_offers(number=1)`. The server builds `Ukraine 10 Hrywnja 2013 Pick 119A Banknote
   kaufen` (the incident's query was `10 hryven Hryvnia Ukraine 2013 Banknote kaufen`: no reference, the catalog's
   P-119A never reached it), checks the daily limit and sends ONE Tavily request.
3. Tavily answers with 8 pages. If they were the incident's pages the observation would be
   `{"outcome": "no_relevant_offers", "candidates_returned": 8, "rejected": {"other_denomination": 2,
   "reference_site": 3, "replica_or_souvenir": 1, "informational_page": 1, "no_matching_face_value": 1}}`: no
   success, although the provider answered.
4. The model reads it and calls `search_openrouter_offers(number=1)`, its own decision (no fallback in the code).
5. Live run of 2026-12-21: `{"outcome": "relevant_offers_found", "relevant_offers": [{"site": "worldnumis.com",
   ...}, {"site": "allcollect.online", "matches": ["value", "issuer", "catalogue_reference", "year"]}],
   "rejected": {"search_or_category_page": 4, "no_matching_face_value": 2}}`; the model stops.

After partial matches only, the model can try English words, another spelling, or no year; a search identical to
one already made is refused before any request; at most three provider requests per run.

## Observability

Each agent's run is kept in the chat state (`search_decision`, `ranking`, `review`, `goals`): outcome, model calls
and the tool steps with their outcome codes (a refusal also with a fixed reason code, e.g. `no_customer_photo`,
`photo_unreadable`, `photo_comparison_unavailable`, `invalid_arguments`, `not_in_list`; the ranking also records
`photo_comparison` and `photos_kept`; for a shop search also `search`: provider, country, strategy,
the facts used by name, candidates, accepted, partial, rejected, reason counts, whether the semantic check ran),
exported in the developer log (`app/agent/devlog.py`, allowlisted
fields only). With `LANGSMITH_TRACING` on, LangSmith shows every graph node, model call and tool call (redacted:
`app/services/redaction.py`).

## External calls added by history and shopping

- History: one AI request (OpenRouter, the configured model) per `write_history_intros` or `write_history` call,
  plus the goals agent's own model calls (usually 2). No Numista request.
- Shopping: one Tavily request (basic search, 1 credit) or one OpenRouter web search (Exa, about $0.01) per tool
  call, plus one semantic check of the returned pages (one model call, about $0.001), within the message's budget.
- Nothing of this runs without a goal ticked or a click or question by the customer.
