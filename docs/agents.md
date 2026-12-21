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
| **Goals** | after a new list or a confirmed result when the customer ticked *history* or *buy*; on **History** / **Where to buy** | `write_history_intros(numbers)`, `write_history(number)`, `search_tavily_offers(number, detail)`, `search_openrouter_offers(number, detail)`, `get_identification`, `search_issuer_knowledge` | `goal_agent.py` |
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
  about), which provider to try first, and how to react to each outcome.
- **When to stop**: every agent ends by answering without a tool call (or with its finishing tool).

## What Python enforces (never the model)

- The buttons: banknote or coin, the period, photo or description, Confirm match, Not this one, More details
  (technical catalogue data from Numista, only on the customer's click), One more search, Show the results now.
- Authentication, accounts, settings (the profile country is read from the account, never inferred), the
  database, Found and deletions.
- **Privacy**: no Numista text, ID or link ever reaches a model or a web search; the history writer gets only our
  own identification; shop queries are built by the server from permitted fields (face value, currency, issuer,
  years, a catalogue number the catalog confirmed): the model only chooses `exact` or `broad`. Web pages are shown
  to the customer but the model sees only counts, so instructions on a page cannot reach it.
- **Scope**: every tool call names list numbers of the current list; anything else is refused.
- **Limits**: one catalog request per message, raised once (to two) only when the review agent chooses
  `search_again`; Numista's daily and monthly quotas; AI calls per customer and day; 20 shop searches per customer
  and day across both providers; per agent run a round limit (search 4, review 2, goals 5) and per goals run at most
  3 shop requests and 2 history writes; a search already made in the chat (same provider, item, detail, country)
  is refused before any request; history already written is not written again and is kept with the chat, so a
  reload asks nothing.

## How the customer's intentions reach the agents

The two tick boxes at the start of a chat (*Tell me about its history*, *I want to buy one*, both off) are stored
as `wants` in the chat state and put into the briefs of the review and goals agents and into the question agent's
instructions, for the whole chat. They are goals, not commands: the agent still decides whether and how to act on
them. A **History** or **Where to buy** click, or a question in the chat, is the customer's explicit request and
becomes the goals agent's event (`customer_asked`).

## Observations drive the next step: an example

The customer ticked *I want to buy one* and set Czechia in Settings. After the list:

1. The goals agent's brief: event `new_list`, goals `{buy: true}`, profile country `Czechia`, result 1 "50 Demo
   Dollars 2010", how sure: strong match.
2. The model calls `search_tavily_offers(number=1)`. The server builds the query (`50 Demo Dollar Republic 2010
   bankovka koupit`), checks the daily limit, sends ONE Tavily request with `country: czech republic`.
3. Tavily answers HTTP 432. The tool returns `{"provider": "tavily", "outcome": "quota_exhausted", ...}`.
4. The model reads the observation and calls `search_openrouter_offers(number=1)`: a different tool, its own
   decision (there is no automatic fallback in the code).
5. The observation: `{"outcome": "success", "relevant_offers": 3, "with_price": 2, ...}`. The model stops; the
   offers appear on the card. The developer log shows the steps:
   `search_tavily_offers → quota_exhausted`, `search_openrouter_offers → success`.

Had the second search found nothing relevant, the model could try `detail: "broad"` once, or stop and tell the
customer; a third identical search is refused by the server.

## Observability

Each agent's run is kept in the chat state (`search_decision`, `ranking`, `review`, `goals`): outcome, model calls
and the tool steps with their outcome codes, exported in the developer log (`app/agent/devlog.py`, allowlisted
fields only). With `LANGSMITH_TRACING` on, LangSmith shows every graph node, model call and tool call (redacted:
`app/services/redaction.py`).

## External calls added by history and shopping

- History: one AI request (OpenRouter, the configured model) per `write_history_intros` or `write_history` call,
  plus the goals agent's own model calls (usually 2). No Numista request.
- Shopping: one Tavily request (basic search, 1 credit) or one OpenRouter web search (Exa) per tool call.
- Nothing of this runs without a goal ticked or a click or question by the customer.
