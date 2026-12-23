# Features and limitations

What BanknoteAI does, where each part lives in the code, and what it does not do. The website
https://banknote.lozhkin.dev runs the version of `main` that was deployed last (see the [README](../README.md)).

**Contents:** [Features](#features) · [Limitations](#limitations) · [Deliberate choices](#deliberate-choices) ·
[Possible next steps](#possible-next-steps)

## Features

### Identifying an item

| Feature | How it works |
|---|---|
| Search by description | Free text in English: country, value, currency, years, colours, inscriptions (also quoted in other scripts), what is depicted. Local code resolves countries, historical issuers and periods; one question is asked when its answer would change the search. |
| Search by catalogue number | Pick (P-222), Krause (KM# 123) and Numista (N# 201951) numbers. |
| Search by photo | One or two photos, for example the front and the back. A vision model reads them, the search runs as for a description, and OpenCV compares the photo with catalogue pictures locally ([images.md](images.md)). |
| Themes and overviews | Searches by motif ("steam locomotives") or by a broad theme ("animals, but not birds"), with exclusions; an overview of a country's currency, or of the several it has used. |
| Ranked results | Each match is labelled strong, tentative, ambiguous or weak, with the reasons. When a search is unclear, a review step decides once: one more search, one question, or show the results. |
| Follow-up | **Confirm match**, **Not this one**, **More details**, **Check in catalog**, **One more search**, and free questions about the listed results. |

### History and shop offers

| Feature | How it works |
|---|---|
| History | Short texts written by the model from the app's own identification, never from catalogue text. |
| Where to buy | A web search through Tavily or OpenRouter (Exa) for the customer's country. The server builds the query and checks every page; only offers of the item that are for sale are shown. |

### Account and interface

| Feature | How it works |
|---|---|
| Website and Android app | Flask templates with plain JavaScript; the Android app is a separate repository on the same `/api/` routes ([mobile-app.md](mobile-app.md)). |
| Sign-in | Google sign-in on the website and in the app. Removing the account signs out every browser and phone. |
| Personal data | Chats, **Found**, and **My photos** (only with **Save my photos** on; off by default). Clearing all data and removing the account each need a confirmation. |
| Settings | AI model (two by default: Gemini Flash and Claude Haiku), saved photos, timezone, country for shop offers. |
| Help | A guide page at `/help`, and buttons for the next step in the chat. |
| Usage | Model calls, tokens and cost under each reply. The cost is what OpenRouter reports; calls without a reported cost are marked unknown. |

### AI architecture

| Part | What it is |
|---|---|
| Dialogue graph | A LangGraph workflow with conditional routing; buttons and local data are handled without a model where possible ([agent-graph.md](agent-graph.md)). |
| Five tool-calling agents | Search, ranking, review, goals and QA, each with its own fixed tool group ([agents.md](agents.md)). |
| Tools | More than 20 model-callable tools in a registry that checks permission, arguments and budget on every call; developer plugins, for example calendar-year conversion ([tools.md](tools.md)). |
| Knowledge retrieval | A hybrid retriever (aliases, fuzzy matching, BM25, character n-grams, rank fusion) over sourced notes in `app/knowledge/data/`; the agents decide when to use it. |
| Memory | Long-term: PostgreSQL (chat state, messages, results, settings). Short-term: catalogue records in process memory only, for one hour, as the Numista terms require. |
| Several models | All models go through OpenRouter. A role that the chosen model cannot do (tools, structured output, vision) uses the default model. |
| External data | Numista, Wikimedia Commons, and optionally Smithsonian Open Access, Tavily and OpenRouter web search. |

### Safety, reliability and operation

| Area | What is in place |
|---|---|
| Limits | Budgets per action, a monthly catalogue allowance, and daily limits per customer for catalogue requests, AI calls and shop searches ([operations.md](operations.md)). |
| Guards | English-only check, item numbers scoped to their chat, photo type and size checks, server-side validation of model output. |
| Privacy | Redacted logs and traces; the account, name and e-mail are never sent to a model; photos are re-encoded without EXIF. |
| Errors | The catalogue pauses on 429, 5xx and timeouts; the request counter fails closed; a failed ranking keeps the local order; a failed shop search keeps the offers found before; actions on an older list, also from another browser tab, are refused. |
| Observability | Optional LangSmith traces, and a developer log for `DEVELOPER_EMAILS` only; both name the prompt version, as do the usage records ([prompts.md](prompts.md)). |
| Model failures and hostile text | A failed model call gives a fixed reply or question and keeps the chat; text from customers, photos and pages is sent as data, apart from the instructions, and the server checks every tool call. No defence against prompt injection is complete: a wrong answer remains possible. |
| Delivery and tests | Docker, GitHub Actions, a read-only non-root container; an offline test suite and static analysis in CI ([code-quality.md](code-quality.md)), and separate live model tests with a budget. |

## Limitations

### Quality of results

- **Identifications can be wrong.** The app is not an authentication, grading or valuation service. Only a catalogue
  record confirms an item, and even then the year or variant may differ.
- **Answer quality is not measured.** There is no evaluation report and no accuracy figure; quality rests on the
  offline tests and manually checked live scenarios.
- **Photos:** blurred, partial or worn items read poorly, and a matching picture does not prove the year or variant.
- **Misprints and printing defects** are not covered: only items as officially issued.
- **Small knowledge base:** 16 issuer and currency notes, 28 themes and 9 motif notes, besides 285 countries and
  issuers. A missing note says nothing about whether an item exists.

### Coverage

- **Catalogue:** one automatic Numista search per message, at most one more after an unclear result, within a monthly
  allowance. One page of results may not cover everything. Without a Numista key only demo items exist.
- **Shop offers** depend on what the web search returns: relevant offers can be missed, and prices are shown only as
  the page states them.
- **English only**, on the website, in the app and in the chat.

### Not available

- No answer ratings, and the assistant does not learn from feedback. **Confirm match** only keeps the item in Found.
- Customers cannot choose a tone, set temperature or token limits, or switch single tools on and off.
- Embedding-based retrieval (e5) is an optional build that is not used in production; its quality is not measured.

### Operation

- **Single process:** one gunicorn worker, because catalogue records and sign-in codes live in its memory. A restart
  clears them, and the app does not scale horizontally.
- **No database backups** on the production server yet.
- **Android app:** replies can be stale after switching chats quickly.

## Deliberate choices

- **Few settings.** Temperature, output tokens and reasoning effort are fixed in code (`app/agent/llm.py`), so the
  Settings page holds only what a customer understands.
- **Program logic before models.** Countries, periods, evidence, limits and permissions are plain code; models decide
  only where judgement helps.
- **Catalogue data stays out of storage and models.** Numista records are never stored, logged or traced. Models get
  only an item's name, years and Pick or KM number, and only where needed.

The reasons behind these and other choices: [decisions.md](decisions.md).

## Possible next steps

- An evaluation set with a repeatable quality report.
- Answer ratings, used to improve prompts.
- Database backups in production.
- A larger knowledge base, and a measured comparison with embeddings.
