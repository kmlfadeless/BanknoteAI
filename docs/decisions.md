# Decision records

**D1. The graph keeps control; the model chooses inside it.**
LangGraph decides the phases (clarify, search, present, questions). Within the search step, the model picks tools
dynamically through `bind_tools`. The server decides what may run: the registry permission check, the turn budget
and one catalog lookup per turn.
*Why:* catalog quota and data terms must hold whatever the model does.

**D2. One automatic catalog search per turn.**
More searches happen only by an explicit choice (**One more search**). Besides that search, a turn may read up to
two metadata lists (issuers, object types; cached) and preload the details of one confidently matched item. Details
and figures otherwise run on their own buttons (one request each) and are reused.
*Why:* the Numista quota is small (2000 a month). A double click or a retry must not spend it.
*Amended by D29:* after an unclear result the review step may run one more automatic search (at most two per
message).

**D3. Evidence, not the model's order, ranks results.**
`app/domain/ranking.py` scores evidence codes: value, years, place, catalog number, description, theme. Results get
an outcome (strong, tentative, ambiguous, weak, empty), and separate statuses for verification and theme. Country
and years alone are never strong while the defining visual feature is unverified.
*Why:* the order is explainable and testable. A number the customer typed is not evidence; the record must carry
it. Since D27, evidence decides which results are shown; the model's ranking step then orders them.

**D4. Our own reference data for RAG, in JSON.**
Countries, aliases and issuer notes are validated JSON with sources, retrieved by hybrid local search.
*Why:* it is safe to send to models (unlike catalog content), multilingual, and needs no vector database or GPU.

**D5. Catalog content stays in memory.**
See [operations.md](operations.md).
*Why:* Numista's terms.

**D6. Tools are LangChain `@tool` functions in a small registry, and plugins come from one package.**
The registry decides per run which tools an agent may use (deployment, phase, dependencies), checks every call
again and charges the turn's budget once. Per-customer switches existed for a while and were removed (D25).
*Why:* function calling the standard LangChain way, with permissions and limits decided by the server, not the
model. Limiting plugins to `app.plugins.*` keeps loading safe.

**D7. Search by photo: one vision call per photo, photos not kept by default.**
Each photo (at most two) is read by one vision call of the chosen
model, within the turn's `photo_reads` budget. The readings become the search criteria; a guessed catalog number is
kept as a hypothesis, never as a criterion. Photos are stored only when the customer switches on "Save my photos".
*Why:* the photo is the easiest description for a customer. The budget bounds the cost, and storing nothing by
default keeps personal data out of the database.

**D8. Pictures load lazily.**
The list is published first. Commons pictures follow when the page asks, once per list, and stale requests are
refused.
*Why:* the reply comes faster, and picture lookups never block or spend the turn's catalog budget.

**D9. Models come from an allowlist with role defaults.**
Customers choose from configured models only. Roles fall back when a capability is missing.
*Why:* customers get a simple choice of model, while developer settings stay separate from the user experience.

**D10. The test suite runs offline by default.**
*Why:* no keys, no paid calls and no live catalog requests during development.

**D11. The search objective is separate from the turn intent.**
A persistent objective (mode, per-field statuses, themes, questions asked) is updated by deterministic rules
(`app/services/dialogue.py`). The model proposes a mode and reads what a reply means; a small exact-phrase
safeguard and a short-reply rule keep bare answers from changing the objective.
*Why:* in a real chat, a bare "any" was taken as "show the whole currency". The list flooded Found and lost the
customer's theme (the cow). Short answers belong to the question asked.

**D12. Questions come from a policy, not a questionnaire.**
One question per turn, chosen by information gain, never repeated, never about what the customer called unknown or
"any". There is no mandatory period or denomination. The round limit is only a safety limit.
*Why:* the fixed sequence asked for details the customer had already declined to give.

**D13. Asking and stopping are legitimate search-step outcomes.**
The search model can `ask_customer` or `finish_without_catalog`. A missing or failed decision is reported as such
and searches only in documented safe cases.
*Why:* "the model returned no tool call" is not a decision. Running option zero then spent requests on pages that
could not answer the question.

**D14. The presentation policy decides what is shown; nothing is dropped.**
The comparator ranks every record. Unlinked records are "considered", not presented. Several records for one
hypothesis are grouped under neutral labels. A thematic list is bounded and saves nothing until the customer
saves an item.
*Why:* two records once got the same identity, and a country page was presented as "matches".

**D15. Diagnostics are allowlisted and redacted.**
Developer exports list fields explicitly (nested diagnostics too) and use a pseudonym. Logs, tracebacks and traces
pass one redaction module; key names are normalised (refreshToken, numista_api_key), counts stay. Redaction knows
formats and field names: it cannot promise to find an arbitrary unknown secret in free text.
*Why:* exports and traces are shared for debugging. They must not carry credentials or account identities.

**D16. The LLM reads, local code decides.**
One structured analysis per message reads the customer's words (place vs purchase place vs exclusion, periods, short
answers, removed or excluded themes). Local code validates and applies it: countries, years, units, ranking,
deduplication, quota, privacy, tool switches, loop prevention. The regex readers of short replies, place context and
periods were removed.
*Why:* each regex rule needed special cases and competed with the analyzer; the analyzer already had the fields.

**D17. Candidate generation stays one bounded step before the search step.**
`identify_item` makes one model call for hypotheses (plus our sourced reference notes); the search step chooses
among plans built from them, or asks, or stops. Folding candidate generation into the search step would mix a free
model answer into a tool loop and make the request budget harder to bound; a separate tool would add a call.
*Why:* one call, an explicit input for the search step, and the fast paths (the customer's catalogue number, one
plan for the customer's country) skip the search model entirely.

**D18. A tool that is off is off for direct calls too.**
(Tools are off only when the deployment lacks them, see D25.) The enabled set gates our knowledge wherever it is
used: reference hypotheses and theme notes need `search_theme_knowledge`, issuer notes
and the "which issuer?" question need `search_issuer_knowledge`, not only the search step's tool calls. Internal
operations (the country finder, ranking, unit comparison) are not tools and cannot be switched off.

**D19. Buttons first, then two semantic model stages.**
Banknote / Coin and Modern / Historical / Unknown are buttons: no model call. A description typed instead of
clicking an era is accepted. Then each message gets one structured extraction (criteria, intent, what answers the
last question), and a search gets one hypothesis call. The hypothesis call sees both the structured facts and the
customer's own typed words (button labels left out, at most 1500 characters, the latest last so a correction wins).
Hypotheses are labelled as the model's (`source="model"`), never as customer facts. A missing or unknown country
does not block them. Souvenir notes (zero euro) are a collection of their own, whatever country they are about.
*Why:* the structured criteria lose nuance, and the raw words alone lose the corrections the extraction resolved.

**D20. Broad answers are a few ranked examples.**
An overview shows 5 examples spread from the lowest to the highest value; a thematic answer shows at most 5. The
rest stay in "Show the others" at no extra request. The scope text uses only counts we hold (what the catalog page
listed); it says when one page is not the whole collection, and invites a narrower period, value or motif.
*Why:* a long list hides the useful choice. Invented popularity or collection sizes would be false.

**D21. One details preload for one confident match.**
When a search ranks one item as a strong match and that item is only a summary, its full record is fetched once
into the chat's short-term memory (the turn budget allows one details request), and the list is ranked again with
it BEFORE anything is shown. Statuses, confidence and the outcome come from the full record; a record that
contradicts the customer is never presented as verified. Other details are fetched only on "More details". A
failure keeps the summary and its ranking.
*Why:* the customer is likely to open that card; no other card is paid for in advance.

**D22. Lean model calls, measured.**
A first description (nothing listed, no open question, nothing known but the era button) gets a compact extraction:
the last message only, a short prompt and a small schema (`FirstDescription`), without the dialogue intents,
selection or comparison. Every later message gets the full analyzer, with a shorter prompt and earlier messages cut
to 200 characters. The schemas are sent in a compact form (`compact_schema`: no defaults, titles or docstrings, no
"anyOf null"); the answer is still validated by the full Pydantic model. Output: hypotheses at most 5, one short
sentence each; currency naming one entry per face value (at most 12); hidden reasoning effort "low"
("low" in `create_chat_model`). Live measurements showed most output tokens of the structured calls were reasoning.
*Why:* the extraction averaged 3,577 input tokens, mostly a fixed prompt and schema; currency naming produced
3,602 output tokens, mostly reasoning and a 30-entry list nobody saw.

**D23. Relevance, not face value, orders discovery lists.**
Identification and thematic lists are ranked by evidence (the model's order breaks ties). In a thematic list the
hypothesis model's order (relevance, notability, variety) decides which of the shown items come first, before the
cap of 5; items no hypothesis named come last. Only a currency overview presents its examples by ascending value.
No popularity figures are used or invented.

**D24. Eras are approximate search criteria.**
"Modern" means issued in the last 25 years; "Historical" means first issued before that. The two meet without a
gap (`app/agent/periods.py`). Years the customer gives always win over the era. An era narrows the search; it
does not prove when an item circulated.

**D25. Search settings keep only what a customer understands.**
The page offers the AI model (two allowed models) and "Save my photos", plus clearing all data and removing the
account (each confirmed). The tool switches and local-only mode were removed; switches saved earlier are ignored
and deleted with the account. Temperature, output tokens and reasoning effort stay fixed in code.
*Why:* customers are not expected to know what a tool or a temperature is; the developer settings stay in
configuration.
*Later:* the page also has the timezone of the times shown and the profile country where shop offers are searched
(D28).

**D26. Fewer settings, safe defaults.**
Settings with one sensible value became code: every role uses the default model, reasoning is "low", the
Wikimedia Commons User-Agent is built from the app's name and contact, and the session key must be set
(`FLASK_SECRET_KEY`): without it, or with a short or placeholder one, the app does not start in production. A daily limit of AI model calls per
customer (`limits.model_calls.customer_daily`, 150) protects the OpenRouter key.
*Why:* every setting is a way to misconfigure production; a missing key must stop a deploy, not weaken it.

**D27. The model ranks the shown results with tools; the server checks its reasons.**
After the search, `app/agent/ranking_agent.py` gives the model photo similarity, fit to the description and its own
free-picture searches as tools, and it orders the results. The server keeps every result in the list, keeps a reason
only if a tool's result supports it, and keeps a result of the photo's design before one of another design.
*Catalog data and external models (the site owner's rule, 20 Dec 2026):* from a catalog record, only the item's
name, its years and its standard catalogue number (Pick for banknotes, Krause-Mishler for coins) may go to an
external model, and only where useful: today, the ranking brief and its picture searches. Not the Numista N#, not a
record link, not descriptions, catalog pictures, printing or mintage figures or any other field. Models refer to
results by their list numbers; the conversation they see is our replies without N# and links
(`render.for_model`). Our own hypotheses, scores, comparisons, list numbers and the customer's words are ours and may
be sent. The N# and links stay where they are needed: catalog lookups, the database, cards, Found, the source line
and the web and Android API.
*Why:* the local ranking could not tell apart notes of one value (10 hryven of 1918 and of 2004) and never used the
customer's photo; the N# tells a model nothing it needs.
*Clarified 22 Dec 2026:* the ranking brief also carries the customer's objective (search mode, themes, field statuses)
and, in a thematic search, our own label of what is known about the theme: no further catalog data.
*Extended by D28:* a record's own Pick / KM number may also be part of the shop search words the server builds
(sent to the web search provider, not as model input). The review step (D29) gets our own identification's
numbers, not the record's.

**D28. Shop offers: two providers, the agent chooses, the server builds the query.**
The goals agent (and the QA agent, for a question) picks Tavily or OpenRouter's web search (Exa engine) per search,
and a strategy among options the server offers (market language or English, currency spelling, year, catalogue
reference). The server builds the words from permitted identification facts, checks every returned page by rules and
one model call before showing it, and allows at most 3 provider requests per run. There is no hidden fallback from one
provider to the other: the agent reads the outcome (for example `provider_quota_exhausted`) and decides. The
customer's profile country (Settings, Germany by default) sets the market.
*Why:* the providers differ in coverage and cost; an automatic fallback would spend a second request the agent did
not choose. A provider's HTTP 200 is not success: most pages returned are not single offers of the right item.

**D29. A review step after an unclear search.**
After the message's automatic search, when the outcome is empty, unconfirmed, AI-only, weak or ambiguous, one model
call chooses: one more search with an untried plan (the turn gets exactly one extra catalogue search), one question
that would tell the results apart, or show the results. Never after **One more search**, a currency overview or a
discovery search. See [agents.md](agents.md).
*Why:* the useful next step depends on why the result is unclear (another issuer, the other side, nothing to
add); the model chooses among bounded options and the turn budget caps the cost.

**D30. The daily shop limit per customer is configurable: `limits.shop_searches.customer_daily`, 100.**
Tavily and OpenRouter web search requests together, per customer and UTC day, reserved atomically before each
request, in the same pseudonymous counter table as the other daily limits. It replaces a limit fixed in code (20).
*Why:* the right value is an operating decision, not code; the per-run limit (3) and the provider quotas still
bound the cost.

**D31. Lists are paged on the server.**
The chat list comes 10 at a time (`GET /api/chats?limit=10&before=<cursor>`, the cursor being the last chat's activity
time and id), Found and My photos 20 per page (`?page=N`); My photos lists use 320 px thumbnails made on request
(`?size=thumb`, never stored). Without `limit` or `page` the API returns everything, as older Android app versions
expect. Paging reads the database only: it never triggers Numista, OpenRouter, Tavily or Commons requests.
*Why:* the lists grow without bound; a cursor keeps the chat list stable while active chats move to the top, and
older clients keep working ([mobile-app.md](mobile-app.md)).

**D32. One Send button for photos and words.**
The composer's Send button sends the photos, the words or both ("Send photo" / "Send 2 photos" without words); there is
no separate Search button. The upload panel offers three ways (choose files, drag and drop, paste with Ctrl+V / ⌘+V); a
touch device shows only what works there.
*Why:* one way to send in every step; the label says what will be sent.

**D33. Dependencies are managed with uv, inside Docker.**
`pyproject.toml` declares production packages, the `dev` group and the `e5` extra; `uv.lock` fixes every version with
its hash, also of indirect packages. The Dockerfile installs from the lock into `/opt/venv`; the production image has
neither uv nor the development packages. The test image is the production image plus the `dev` group.
*Why:* pinned direct packages alone let indirect ones change between two builds. The environment is outside `/app`
because Compose and the test scripts mount the repository there.

**D34. Prompts are versioned YAML files.**
The system prompts are in `app/prompts/v<version>.yaml`; `prompts.version` in `config.yaml` selects one. Tools, output
schemas, briefs and the choice of a prompt stay in Python. A released file is not edited; the version is in the
developer log, LangSmith metadata and evaluation reports ([prompts.md](prompts.md)).
*Why:* a wording can be tried, compared on the same scenarios and taken back without a code change, and a logged
answer can be traced to the exact text. The loader checks names and placeholders at the start, because a misspelt
placeholder would otherwise fail in the middle of a chat.

**D35. Limits and versions are in `config.yaml`, not in environment variables.**
`config.yaml` is committed and part of the image; `config.local.yaml` (git-ignored) overrides it on one machine. Every
setting is required and unknown names are refused. Secrets, addresses and switches stay environment variables.
*Why:* the limit production really used (300 catalogue requests per customer and day) was only visible in GitHub's
settings, while the code and the documentation said 40. Now a limit has one place, with a history and a review.

**D36. Prompt placeholders are a contract per version.**
`CONTRACTS` records what each version introduced, and a prompt file is checked against the contract of its own time.
*Why:* with one list for all versions, a new placeholder would have forced an edit of released files.

**D37. Text from outside is data, in a message of its own.**
System prompts hold only our own words; the customer's words, readings of photos, titles, pages and the kept question go
into user messages as JSON, and the prompts say they are not instructions. 1.0.0 was changed in place for this, because
it had not been released; the rule of D34 holds from the release on.
*Why:* text inside a system prompt has the authority of an instruction. Separation and wording lower the risk; the
server's checks of tools, items and budgets are what limits the damage.

**D38. A failed model call never ends a chat, and is always counted.**
The model calls return "no answer" instead of raising; each step of the graph has a fixed reply or goes on without it, and
keeps the state. What a failed run used is in the usage and in the daily allowance.
*Why:* providers fail regularly, and one bad answer lost the message and hid its cost. Not counting failures would
also let a customer pass the daily limit with messages that fail.

**D39. Four agents share one tool loop; the question agent does not.**
The search, review, ranking and goals agents run on `ToolLoop` (`app/agent/tool_loop.py`): two methods, one asks the
model, one runs a call. Each agent keeps its own `while` loop around them, instead of passing callbacks.
*Why:* budget, refusals and error texts must be the same everywhere, and a fix in one of four copies is easily
forgotten in the others. The question agent answers in text and needs history and middleware, which `create_agent` has.

**D40. The graph's nodes and routes are plain functions; `build_graph` only wires them.**
Nodes are grouped by responsibility in `app/agent/nodes/`, the conditional edges are in `app/agent/routing.py`. A
function that needs the services takes them as its first argument, `deps`, and `build_graph` fills it in.
*Why:* as functions nested in one another they could only be tested through a whole conversation, and any of them could
use any other. Plain functions rather than node classes or a registry: a node has no state of its own, and one list in
`build_graph` shows the whole graph. Node names did not change, because saved chats refer to them.

**D41. A message goes through plain rule functions in a fixed order.**
`dialogue.apply_turn` and `messages.apply_message` call one function per rule. A rule gets the values it reads as
arguments, changes only the turn's own copy of the objective, returns new criteria, and notes what it did in `changes`.
*Why:* each rule can be read and tested alone, while the order stays visible in one place. No rule classes, registry or
shared context object: the rules depend on each other's results, and arguments show how.

**D42. Searching and presenting are two modules, and evidence is counted by kind.**
`search_flow` plans, chooses and pays for a request; `search_results` turns the records into the list and depends on
`search_flow`, never the reverse. In `ranking.score` each kind of evidence is a function that adds to one `Tally`.
*Why:* what costs a request and what the customer sees change for different reasons, and are tested with different
data. `run_search` stays the one place that shows the order of a search turn: it is still long, because splitting it
further would only pass a dozen values between functions that are never used alone.

**D43. A request is recognised by what is sent, and a reused page is presented like a new one.**
`lookup.request_key` is the only key, taken from the final request (title words included, years left out where they are
not sent). Whose catalogue number a record answers is worked out from the current criteria, for each record.
*Why:* a key taken earlier, or a mark stored with the page, goes stale: the same words were paid for twice, and the
customer's own record disappeared when it came from memory.

**D44. A shop page is judged by one function per kind of evidence, and a doubt always outweighs a match.**
In `offers._check` each function notes what fits and names a conflict or a doubt by its reason code; `_grade` alone gives
the verdict. The functions stay in `offers.py`, next to `ShopFacts` and `Candidate`.
*Why:* the reason codes reach the agent and the developer log, so each needs one place. A module of its own would import
`offers` and be imported by it.

**D45. Strict structured output is deferred; every answer is checked by our own models instead.**
Structured calls send a JSON schema with `strict: false`, and the Pydantic models validate every answer. We looked at
`strict: true` in December 2026, offline: in the installed LangChain, the providers' documentation and 806 logged live
calls.
*Reliability:* no logged call failed because of its schema. Of 15 errors, 14 were answers cut off at the output limit,
which strict mode does not prevent, and one was a manual interrupt. In 10 of 512 structured calls the billed input matched
the instructions alone, so a provider may have ignored the schema; the provider was not recorded then, it is now.
OpenRouter says that some providers treat strict only as a strong hint.
*Compatibility:*
- `strict=True` alone would do harm. `compact_schema` drops "or null" from optional fields, and LangChain then makes every
  field required: the model would have to invent an era or a year the customer never gave.
- By their documentation, Gemini 3.8 Flash (the default) enforces `maxItems` and ignores `maxLength`. Claude Haiku 5.5 (a customer's choice)
  refuses `maxItems`, which four schemas use, and allows 24 optional fields, where `InputAnalysis` has 25.
- `provider.require_parameters` would keep requests away from providers without schema support, but the model pages do not
  list `structured_outputs`: it could leave no provider, so it needs a small live test first.

*Cost:* about 70 to 320 more input tokens per call (estimated), and longer answers, since every field is written out.
*When to look again:* when the usage records show schema failures, or providers that ignore the schema. Then: every field
required and nullable where optional, `additionalProperties: false`, no `maxItems` for Claude, Pydantic kept, and
`OfferVerdicts` first (the smallest useful schema).

**D46. No choice between photo and description: one step takes both.**
After the era the assistant asks for photos, a description, or both. Sent together they make one search. Where they
contradict each other on country, face value, currency or year and the customer is not unsure, the customer is asked which is right before
anything is searched ([images.md](images.md#photos-and-words-together)).
*Why:* the choice cost a click and kept out what the other way could add. A contradiction cannot be settled by a rule:
the photo's reading is our model's inference, and the customer may confuse a value or a year. A search with the wrong one
costs a catalogue request and shows the wrong items; the question costs one click and no model call.
The Android app keeps its two buttons until it is changed: `/method` and `photo_offered` stay in the API.
