# Agent schema (LangGraph)

The chat that helps a customer find a banknote or a coin. Code: `app/agent/`.

**Status:** the whole dialogue works end to end with the real services: models through OpenRouter, the Numista
API (made-up "Demo Republic" items when `NUMISTA_API_KEY` is not set), PostgreSQL, and search by photo (the vision
model reads one or two photos, [images.md](images.md)). The app works in **English only**.

## The dialogue in one picture

One graph run = one customer action: creating the chat, clicking a button, or sending a message. Each chat's
state is saved in PostgreSQL (LangGraph checkpointer, thread id = chat id), and its `phase` says where the
dialogue is. Rounded boxes are graph nodes; diamonds are conditional edges (plain functions over the state, no
LLM). Three nodes contain a model that chooses its own tools: `search_catalog` / `search_more` (the search agent),
`rank_results` (the ranking agent) and `answer_question` (the QA agent); see [tools.md](tools.md).

```mermaid
flowchart TD
    START([run]) --> first{route_start<br/><i>what came in? program logic, no LLM</i>}
    first -->|button Confirm match| mine
    first -->|button Not this one<br/>under the only result| notmine[not_mine<br/><i>out of Found and later searches;<br/>how to search again</i>]
|new chat, no input| askkind[ask_item_kind<br/><i>greeting; buttons Banknote / Coin</i>]
    first -->|button Banknote / Coin| setkind[set_item_kind<br/><i>buttons Modern / Historical / Unknown</i>]
    first -->|button Modern / Historical / Unknown| setera[set_era] --> askdesc[ask_description]
    first -->|button By photo / By description| setmethod[set_method<br/><i>the upload step or the description</i>]
    first -->|photos read by the vision model<br/>before the run| photos[read_photos<br/><i>readings applied like the customer's words;<br/>each item a hypothesis</i>]
    first -->|button Modern / Old / I don't know<br/>when asked later| setperiod[set_period]
    first -->|button One more search| more[search_more<br/><i>exactly one more lookup</i>]
    first -->|button Confirm match| mine
    first -->|button Check in catalog| verify[verify_candidate<br/><i>one lookup for one AI suggestion</i>]
    first -->|text, mostly non-Latin letters| notenglish[reply_not_english]
    first -->|text| analyze[analyze_input<br/><i>LLM, structured output: intent, search mode,<br/>details, unknown / any / removed / excluded</i>]

    analyze -->|not English| notenglish
    analyze -->|defects mentioned| defect[defect_notice] --> route
    analyze --> route{route_after_analysis<br/><i>phase and intent</i>}
    route -->|off topic| offtopic[reply_off_topic]
    route -->|describe / refine / correct / relax /<br/>change mode| merge[merge_criteria<br/><i>local place and period readers;<br/>dialogue.apply_turn and dialogue.decide</i>]
    route -->|not the right one| reject[reject_results] -->|details| merge
    reject -->|no details| askmore[ask_more_details]
    route -->|select / question / compare / more<br/>that also state details| note[note_details<br/><i>details first, then the message's intent</i>]
    note -->|more, with a material change| decision
    note --> qa
    route -->|show more results| considered[show_considered<br/><i>rest of the same page, no request</i>]
    route -->|show more, page used up| more
    route -->|this is mine / save| mine[mark_mine]
    route -->|question / compare| qa[answer_question<br/><i>QA agent: create_agent + middleware + tools</i>]
    route -->|new item| newchat[suggest_new_chat]
    route -->|done| finish

    merge & setperiod & photos --> decision{route_on_decision<br/><i>app/services/dialogue.py</i>}
    decision -->|ask one field, never twice| clarify[ask_clarification]
    decision -->|ask the period| askperiod[ask_period / ask_years]
    decision -->|nothing new after a list| ack[acknowledge]
    decision -->|nothing to search| insufficient[explain_insufficient<br/><i>sourced notes, no request</i>]
    decision -->|currency overview| namecur[name_currency<br/><i>LLM names the currency</i>] --> browse[browse_currency<br/><i>one catalog page</i>]
    browse -->|empty| noov[report_no_overview]
    browse -->|catalog unavailable| searcherr
    browse --> names
    decision -->|search| identify[identify_item<br/><i>LLM hypotheses + sourced reference motifs</i>]
    identify --> search[search_catalog<br/><i>search agent: search / ask / finish,<br/>at most one catalog request</i>]
    search & more -->|ask| clarify
    search & more -->|finished, no request| without[report_without_catalog]
    search & more -->|catalog unavailable| searcherr[report_search_error]
    search & more -->|nothing| none[report_no_results]
    search & more --> compare[compare_results<br/><i>local ranking and presentation policy</i>]
    compare -->|unclear: empty, weak, ambiguous,<br/>AI only, nothing linked| review[review_search<br/><i>review agent: one more search,<br/>one question, or show</i>]
    review -->|search again| followup[search_follow_up<br/><i>one more request, allowed once per message</i>] --> compare
    review -->|ask, results kept| clarify
    review -->|show| unconfirmed & names
    first -->|answer or Show the results now| held[rerank_held<br/><i>kept results, no new request</i>] --> compare
    compare -->|nothing linked| unconfirmed[report_unconfirmed]
    compare -->|identification, too many| clarify
    compare -->|nothing / no request| none & without
    compare --> names[name_items] --> rank[rank_results<br/><i>ranking agent: photo similarity,<br/>fit, free pictures; server checks the order</i>]
    rank -->|pictures now| pics[find_pictures]
    rank -->|pictures later, lazy| list & overview
    pics --> list[present_results]
    list & mine -->|a goal ticked: history, buy| goals[pursue_goals<br/><i>goals agent: history, shop offers</i>]
    first -->|button History / Where to buy| goals
    pics --> overview[present_overview]

    askkind & setkind & setmethod & askdesc & askperiod & notenglish & offtopic & askmore & clarify & ack & insufficient & without & searcherr & none & noov & unconfirmed & considered & list & overview & mine & verify & qa & newchat & finish --> END([reply])
```

The diagram LangGraph draws from the code (`graph.get_graph().draw_mermaid()`) has the same nodes and edges; this
one adds the conditions and groups a few of them (`name_currency` can also end the run, and `read_photos` ends it
when nothing on the photos could be read).

## Search objective and dialogue policy

What the customer is trying to achieve is kept for the whole chat in `state["objective"]` (`app/domain/objective.py`),
separately from what one message does (the turn intent):

| Search mode | Means | Typical start |
|---|---|---|
| `identification` | one item the customer has or saw | "I have a green note with a train" |
| `thematic_search` | items showing a theme (animal, vehicle, building, person, material) | "banknotes with steam locomotives" |
| `currency_overview` | a currency or a country's issues in general | "show me all Indian banknotes" |
| `catalog_lookup` | a catalogue number to look up | "Belarus Pick P-1" |

Turn intents: describe, refine, correct, relax_constraint, change_search_mode, select, reject, question, compare,
request_more_results, finish, off_topic (and `overview`, read only for older chats). The mode changes only when
the customer states a different goal (the analyzer's proposal backed by the words, or "forget the cows, show all
denominations"); a **short reply** ("any", "all", "I don't know", "nothing specific") answers the question asked
last and never changes the mode or drops a theme.

**One structured reading per message.** The analyzer (one LLM call) gets the message, the recent history, what we
know so far (the objective and the criteria, our own data) and the fields our last question asked about, and returns
a typed `InputAnalysis`: new or corrected values, `place` (the issuer only), `bought_in`, `not_place`,
`unknown_fields`, `unrestricted_fields`, `uncertain_fields`, `preferred_fields`, `removed_features`,
`excluded_features`, `answers_last_question`, `category` (a special kind of item, never a place), the period as years
or an era, and the proposed mode. It reports only what the message changes: anything it leaves out stays. A message
that selects, asks, compares or asks for more AND states details keeps them (`note_details`), without reading a
place from a question. Local code (`merge_criteria`, `dialogue.apply_turn`) validates and applies it:
- countries come from the local country finder on the analyzer's `place` (a misspelling corrected locally); when the
  reading names no place, no purchase place and no exclusion, the finder also reads the customer's own words;
- the customer's place wording is kept next to the codes (`place_words`: historical context for our model); a region
  that contains the named issuer restricts it instead of replacing it;
- every structured answer is read leniently (schemas.py): a face value given as a number (0.5, 0) is a value, years
  are checked (impossible years dropped, a reversed range turned round), unknown field names are left out; a new
  period replaces the old one, a corrected amount without a unit keeps the earlier unit;
- safeguards: the commonest bare replies ("any", "I don't know", exact whole message) answer the last question even
  when the analyzer misreads them, and a short answer (at most four words) never removes a theme, never relaxes a
  field we did not ask about that has a value, and never switches the mode. A newly named place right after a hedge
  ("I think this is a German banknote": "I think", "probably", "maybe", "could be", ... within a few words before
  the place, and no "I'm sure") stays uncertain even when the reading made it certain (`dialogue.hedges_place`);
- a discovery search by a physical trait ("polymer banknotes", "banknotes with unusual shapes") takes the material
  or the trait as its required theme when it has no other (our vocabulary knows "polymer" and "unusual shape");
  a material or shape the reading left out is read locally (`dialogue.local_traits`: "polymer", "plastic",
  "bimetallic" anywhere; "paper", "silver", "gold", ... and "round", "triangular", ... only next to the item, as in
  "silver coins" or "round-shaped notes"; never when negated), and a request for examples of it ("show me",
  "which banknotes ...", "from different countries"; no face value, catalogue number or item in hand) is a
  thematic search even when the reading proposed identification (code `trait_discovery`). The first-message schema
  always asks for `material` and `other`. A material or category of one currency ("Transnistria, plastic tokens
  which served as coins") is a thematic search too, never the currency's overview, with the material and the
  category as required themes (code `material_narrows_overview`);
- a design clue about the customer's own note after a currency overview ("Mine has Mount Fuji on it"), not a
  hedged or preferred one, switches to identification;
- "Only Germany" about zero euro souvenir notes keeps their issuer first (`zero_euro`, then the country): the
  catalog lists all of them under one issuer, so the overview keeps the notes whose title or design names the
  country. A face value of 0 euro always makes `zero_euro` the issuer, never the Eurozone (`eu`), so the model's
  zero euro suggestions are no country conflict; Numista has no issuer of that name, so its browse and its search
  are the same one request as a text search ("0 euro"), never the page of a country named next to it ("about
  Ukraine": the notes that name Ukraine are kept locally).
- when identifying one item, a record the catalog returned for the customer's words that contradicts their facts
  (a 1 ruble coin for "1 kopeika") is only considered, not presented, while another record fits without a
  contradiction (`presentation.select`); with nothing that fits, such near misses are still shown.
- an overview searches an uncertain single year ("approximately 2015") with five years either side; when none of
  the catalog page's titles names the currency in our model's words and the customer named no currency, the page
  of their country and years is kept (sorted by face value) instead of being thrown away.
There is no other reading of the customer's words: the former regex readers of short replies, place context and
periods were removed, because they competed with the analyzer and needed special cases.

Each field (country, denomination, period, theme, colors, currency, catalog number, material) has a status:
unspecified, unknown, unrestricted ("any"), required, preferred, excluded or uncertain ("probably Russian"). A new
value replaces an earlier status ("Actually Belarusian"); "forget the cow" removes a theme; "but not electric trains"
excludes one (directional matching: "electric trains" is not "trains"). Uncertain and preferred values stay as hints
(`SearchObjective.soft_fields`): the ranking counts a match but never a difference as a contradiction. "Actually I
don't know the year" withdraws the value (unknown). Rejected items stay out of later searches; one comes back only
when a fact it was rejected under is later corrected, and the list says so. A whole currency overview rejected at
once ("none of these") was rejected without its designs (summaries have none): a record whose own title or sides
show a design clue named later comes back, the others stay out. The questions asked are recorded, so the
same field is never asked twice in one mode. Older chats get an objective built from their criteria
(`objective_from_legacy`).

`dialogue.decide` chooses the next step (no LLM):
- **Currency overview**: browse once, or ask for the country.
- **Catalogue lookup**: ask for the issuer if missing, else search.
- **Thematic search**: a theme is required. The scope ("a particular country, or worldwide?") is asked once when no
  country is known. A period or a denomination is never required.
- **Identification**: search when the description is specific enough (`specificity() >= 4`). Otherwise ask the open
  field with the highest information gain (country 3, denomination 2, theme 2, period 1.5, colours 1); the period
  gets the Modern / Old / I don't know buttons. Otherwise search with what is known if it is searchable, or explain
  that there is not enough to search.
- **After a list**: a message that changes nothing gets an acknowledgement, not a new paid search.

`MAX_CLARIFICATION_ROUNDS` (3) is only a safety limit.

### The search step (`app/services/search_flow.py`, `app/agent/search_agent.py`)

At most one catalog lookup per turn. Outcomes:
- **searched**: the model chose a plan.
- **clarify**: the model called `ask_customer`. Its question is sent, with no request.
- **finished**: the model called `finish_without_catalog`, with a reason (insufficient information, answered from
  knowledge, no plausible candidates, the catalog cannot verify the theme). No request.
- **Failures**: no_decision, provider_error, budget_exhausted, round_limit. A failure is never turned into "option
  zero" by itself. A deterministic search runs only in two documented safe cases: the customer's own catalogue
  number, or one page of the country the customer named, covering our hypotheses. Otherwise nothing is requested.
- **Deterministic fast paths, without a model call**: the customer's catalogue number, or a single plan for the
  customer's country (identification).
- **Thematic search without any hypothesis**: no request (a catalog page cannot show what is depicted). If the
  place is still open, the scope question is asked here (code `thematic_scope`). With hypotheses, a broad discovery
  search shows examples first; narrowing to a country or region is offered after the list (optional).
- **The customer's issuer**: when the customer named an issuer (for example a historical state) and our model
  names its predecessor or successor, the plan looks up the customer's issuer first and the model's with it
  (`lookup.plan_searches`). A model assumption never replaces a stated fact.
- **Inferred catalogue numbers**: a Pick or KM number in our hypotheses is our model's recollection (catalogue
  numbers are not printed on the item, so a photo never shows one). It cannot be the turn's automatic request
  while a page of a country the customer named (or their photo showed), narrowed to the face value they named,
  covers the same hypotheses (`lookup.stronger_page`). `SearchJob` refuses it on every path: `search_catalog` with
  that option, `search_by_catalog_number`, and the deterministic choice after a model failure (`first_option`). The
  options say so (`not_now`) and state the face-value filter they send. The customer's own number, a number with no
  such page, and "One more search" are unaffected.
- **A lookup that finds nothing does not discard our hypotheses**: with hypotheses the graph still goes to
  `compare_results`, which shows them as AI suggestions (below).

An equivalent request already made in the chat (same plan, and for a text search the same words) is not sent again.
Its page is ranked again from short-term memory while it is there. A successful empty answer is a result too: an
empty page is remembered for the whole chat (`search_flow.page_update`, `cached_page`), so neither the search,
the "Check in catalog" button nor a repeated currency overview (keyed by its countries and years) asks again. A
record the catalog answered does not exist is marked in short-term memory (`ShortTermMemory.mark_absent`): More
details and the preload do not ask for it again. Failures (no answer) are never remembered and may be retried.
`search_decision` records who decided (`model`
or `deterministic`), the outcome, the code and whether a fallback rule was used.

### AI suggestions and catalog matches: one result list (`search_flow.ai_suggestions`, `verify_candidate`)

Our model's hypotheses are results in their own right. A `ResultRef` has a `source`:

| | catalog result | AI suggestion |
|---|---|---|
| id | `numista-…` (catalog key) | `ai-…`: a hash of the whole claim (country, value, unit, years, catalogue numbers, title), stable across lists |
| N#, link | yes | none until the customer's check matches a record (`catalog_item`); never invented |
| status | the ranking's coarse verification and theme status | "AI suggestion · not verified in the catalog" |
| `checked` / `conflicts` | what the record confirms / contradicts of the linked claim | after a check only |
| More details | the catalog record (one request the first time), printing figures | our model's own text, marked "(our AI)"; no request, no figures |

- **Discovery** (thematic search): the list is filled up to five cards with hypotheses no presented record covers,
  in the model's order of relevance. A suggestion must claim the theme asked for.
- **Identification**: suggestions are shown only when no catalog record is presented. A list of suggestions only
  confirms nothing, so the dialogue keeps collecting facts as before a list (`graph.catalog_listed`).
- **Excluded**: a suggestion the customer's own facts contradict (`search_flow.candidate_conflicts`): a ruled-out
  country or design; another issuer, where a current country the customer named admits its predecessors but a
  historical issuer they named never admits a successor or sibling (`allowed_issuers`: an East German note is not
  a modern German one); outside the regions; another face value, unit or currency; outside the period; another
  catalogue number. Fields the customer is unsure of, only prefers or does not mind never contradict, and missing
  evidence (no value, no years) is no contradiction. Also excluded: one rejected earlier, and duplicates of the
  same claim (same id). Equal titles alone never merge two items: different countries, years or numbers are two
  suggestions, and a catalog record's linked hypothesis hides only the same claim.
- **A catalog match does not verify every claim**: `checked` lists only what the record shows (a summary has no
  design, so a theme stays unchecked); `conflicts` is shown on the card ("does not fit: years").
- **Check in catalog** (a button on an unchecked suggestion, `ChatService.verify`, node `verify_candidate`): ONE
  targeted lookup for that suggestion, its own catalogue number if the model gave one, else its country's page for
  its years; never a text search, never the other suggestions. An equivalent request made earlier in the chat
  costs nothing while its page is in short-term memory. The card is updated in place: same id, same number, the
  matched record's N# and link, `checked` and `conflicts`, or "not found in the catalog". A record already listed
  is not added twice. The saved row is updated, not duplicated. One check per suggestion.
- **Saving**: an AI suggestion can be saved like any result. Its row keeps its status (`search_results.status`) and
  an empty N#. Found shows "Source: our AI's suggestion, not verified in the catalog", and removes it by its id.
- **Pictures**: Commons files whose names fit the suggestion's claim (value, years, currency or country), with
  author and licence. With no catalog picture to compare, they stay "unverified" and verify nothing.

### The review step after an unclear search (`app/agent/review_agent.py`, `search_flow.review`)

When a search ends empty, weak, ambiguous, with AI suggestions only, or with nothing linked to our hypotheses, the
review agent (one LLM step, at most two rounds) decides what happens next, with tools checked by the server:

- `search_again(option)`: one more catalog request from the options the search step did not try. The turn budget
  is raised once (`TurnBudget.grant`, reason `review_search_again`), so a message makes **at most two** catalog
  requests. Refused when the results are equal records (another page cannot tell them apart). The new hits come
  first, then the first search's, and the outcome is not reviewed again.
- `ask_before_showing(field, question)`: one question first (other side, years, value, country, colours, an
  inscription, a catalogue number; never a serial number, which catalogues do not list). Not a field asked before,
  not the other side when both are known. The results are **kept** (`held_hits`, with the hypotheses they were
  linked to); the answer ranks them again without a new request, and **Show the results now** shows them at once.
  The answer, a photo of the other side or typed words, is merged into those hypotheses by one rule
  (`app/agent/evidence.py`): compatible facts are added (years inside a range narrow it); a photo reading never
  replaces an established fact; a field the customer is unsure of (or approximate years) is not applied; the
  customer's certain statement, an explicit correction included, replaces our model's inference, as in the
  criteria. Another face value or country, or typed years outside those the results were looked up for, starts a
  new search instead. A photo of the other side is kept with the first for the photo comparison. The state's
  `clarification` records what was added, replaced or left out as uncertain (field names only).
- `show_results`: the list as it is. A failed or undecided review shows it too.

It sees our own data only (D27): list numbers, our names, Pick/KM, our scores and labels, the customer's details.
One more search asked by the customer (**One more search**) is not reviewed.

### The customer's goals: history and buying (`app/agent/goal_agent.py`, `app/services/offers.py`)

Above Banknote / Coin the customer may tick **Tell me about its history** and **I want to buy one** (both off). The
choice is kept in the chat (`wants`) and told to the review, goals and question agents. With a goal ticked, the
**goals agent** (`pursue_goals`) runs after a new list and after **Confirm match**; **History** and **Where to buy**
under a result run it for that request. It chooses its tools: short history introductions for several results in
one AI request, the fuller story of a confirmed result, and shop searches with Tavily or OpenRouter's web search,
reacting to each outcome (quota exhausted, nothing relevant, ...). Shop queries are built by the server from
permitted facts in the customer's profile country; 20 shop searches per customer and day across both providers.
History texts and offers are kept with the chat (a reload asks nothing). **More details** (Numista's technical
data) opens only on the customer's click. Details: [agents.md](agents.md).

### Ranking and presentation (`app/domain/ranking.py`, `app/services/presentation.py`)

The comparator links records to hypotheses but drops nothing: every record of the page is ranked. Separate statuses:
- `confidence`: strong / tentative / weak.
- `verification`: verified / partially_verified / unverified / contradicted. "Verified" means nothing the
  customer described conflicts with the record and at least two of its facts agree (country, face value, years, or
  a feature); it never confirms the exact issue, design or catalogue number. The card says "fits what you
  described", and a strong single result "I found one banknote that fits what you described".
- `theme_status`: verified (the catalog's own side description, title or material shows it: "1000 Yen - Mount
  Fuji", a polymer note), hypothesis (our model's assumption), reference (our sourced note), unverified, not_found
  (only a full record whose sides and title do not show it; a summary's silent title is unverified). Preferred
  themes are matched the same way (they only order the list).
- Coverage of the page: complete / partial.

Country + period alone never make a result strong while the defining visual feature is unverified.
Model-proposed Pick / KM numbers stay hypotheses until the catalog confirms them. A catalog record linked to a
hypothesis keeps the hypothesis, but the question agent never gets its number as the record's: `get_identification`
and `compare_identifications` leave it out unless the full record carries the same number
(`evaluation.stated_identification`).

**Face values: amount and unit** (`app/domain/denomination.py`). Equal amounts are not the same face value: 50
kapeek are not 50 rubles. A hypothesis carries its unit (`Identification.unit`) and the model may suggest spellings
(`unit_aliases`); a catalog record's unit comes from its face value text, or its title when the summary has a bare
number. A small table of common units and their spellings decides when both units are in it (a model alias never
overrides it: kopek vs ruble, cent vs dollar, pfennig vs mark, paisa vs rupee are incompatible). Units outside the
table match only by close spelling ("kapeek" / "kapeyek"); a missing or unknown unit is missing evidence, never a
contradiction. The comparator (linking) and the ranking use the same rule (`compare_denominations` / `same_unit`), so
a record the comparator rejects is never ranked as a match of that hypothesis.

**More details re-evaluates the record** (`search_flow.recheck`). Opening an item's details fetches its full record
(one request, the first time) and ranks it again with the same ranking: the customer's criteria and themes, the
hypothesis it was linked to. The transient match in short-term memory is updated; the list, its numbers and its
revision stay as published; no search, no model call. The customer gets a short note in our words when it matters:
the full description shows the theme; it does not mention it (not proof of absence); or something contradicts (the
face value, the unit our AI expected, a ruled-out country or design). A summary-only record says that the design is
not checked.

The presentation policy then sorts the page:
- **Presented**: linked to a hypothesis, supported by a value, number, side or theme match, or the customer's own
  text search when no unverified required theme is at stake. A thematic list is at most 8.
- **Considered**: the rest, shown only on "show the others" (no new request).
- **Several records sharing one hypothesis**: grouped. Each gets a neutral label ("Possible catalog entry for …")
  instead of the same precise title and description.
- **Counts**: raw hits, considered, presented, saved and confirmed by the customer are kept apart. Identification
  lists are saved to Found as possible matches ("Confirm match" narrows them). A thematic list saves nothing until
  the customer presses **Save to Found**. An overview states when it shows one catalog page, not the whole
  collection.

### Phases

| Phase | Customer can | Next phase |
|---|---|---|
| `choose_kind` | click **Banknote** or **Coin** (only the buttons; text is refused) | `choose_era` |
| `choose_era` | click **Modern**, **Historical** or **Unknown** | `describe` |
| `describe` | describe; or click **By photo** (`await_photos`); answer clarifying questions | `choose_period`, `results` |
| `await_photos` | send one or two photos (`read_photos`), or go back to the description | `describe`, `results` |
| `choose_period` | click **Modern (still issued)**, **Old** (then: approximate years) or **I don't know**; or type the years | `describe`, then the search |
| `results` | open **More details** on any item (one catalog request the first time, no graph run); click **Confirm match** (no LLM) or say "number 3 is mine": Found keeps only that; ask about the items; add details or say "none of these" (search again); stop | again `results`, or `describe` |
| `selected` | only in chats from before the list showed every item's details: treated like `results` | |

A **different** item (another country, a coin instead of the banknote) gets "please start a new chat".

### Rules from the brief, and where they are

| Rule | Where |
|---|---|
| Banknote or coin first, before any input | a new chat runs the graph once: `ask_item_kind` → buttons with pictures; the click goes to `POST /api/chat/<id>/kind` → `set_item_kind`. No LLM |
| Photo or description | **By photo** after the period (`POST /api/chat/<id>/method` → `set_method`); the photos go to `POST /api/chat/<id>/photo`, are read by the vision model before the run, and `read_photos` applies the readings ([images.md](images.md)) |
| English only | local check first (mostly non-Latin letters → `reply_not_english`, no LLM call); other languages in Latin script are recognised by the analyzer (intent `not_english`). Inscriptions quoted from the item may be in any script |
| Off-topic message | intent `off_topic` → `reply_off_topic` (phase unchanged) |
| Too broad / too many results: ask more | the dialogue policy asks the most informative open field (never twice; never what the customer called unknown or "any"); more than 8 results in an identification → `ask_clarification`; at most 3 rounds, then search if searchable, else `explain_insufficient` |
| The list is the answer | identification: `present_results` saves the list to Found as possible matches; thematic: nothing until **Save to Found**; `present_overview` saves the page and says when it is one page only; every item's details are folded under **More details** |
| "This one is mine" | the **Confirm match** button (`POST /api/chat/<id>/mine`, not shown in a currency overview: the customer asked about the whole collection) or the analyzer's `select` → `mark_mine`: Found keeps only the item(s) named, the list stays. Changing it later works the same way |
| A question about an item | intent `question` → `answer_question` with the items named (number, name, year) or all of them; Found is unchanged. If unclear, the agent asks which number |
| Not happy with the result | more details → search again; "not it" / "not number 2" → those items are left out of later searches |
| No misprints / printing defects | `WELCOME` text, and `defect_notice` whenever a message mentions them |

### Numbers always mean the same item

The result list is numbered once (1–8), and these numbers stay: "the third" means number 3 from the list, also in
"number 3 is mine" and in questions. The analyzer sees the
items on screen with their numbers.

### "Not the right one"

| Customer says | What happens |
|---|---|
| more details ("it was red", "the year was 1990") | search again with all details collected so far |
| "not number 2" | number 2 is left out of every later search in this chat |
| "not it" about the chosen item(s) | the chosen items are left out; with details: search again, without: `ask_more_details` |
| "none of these" about the list | nothing is left out (the customer may be wrong about an item that matches); the new details decide |

## Two sides, named right or wrong

The customer may describe one side, both, name the side correctly or wrongly, or not name it.

- Each described side is kept separately: `SideDescription(claimed_side, features, colors, inscriptions)`, with
  `claimed_side` = `obverse` / `reverse` / `unknown`, exactly as the customer said it. The analyzer is told never to
  "correct" it.
- The search matches every side description against **both** sides of each item. The result's `MatchInfo` says
  which sides matched and sets `side_mismatch` when the customer named the other side.
- A mismatch never removes a result. It is shown in the list and on the card: "a feature you described is on the
  other side".

| Customer says | Search |
|---|---|
| one side, side named | matched against both sides; flagged if it is on the other side |
| one side, no side named | matched against both sides |
| both sides | each description matched on its own; both can count |
| front and back swapped | both match, flagged |

## Countries: local first (`app/agent/countries.py`)

Countries are resolved by local code: the analyzer gives the place in the customer's words (`place`, and separately
`bought_in` and `not_place`), and the tool `find_country` turns it into country codes; the customer's own words are
read by the finder too when the analyzer names no place.

- **Coverage:** about 280 entries.
  - existing countries
  - countries that no longer exist: Soviet Union, Yugoslavia, Czechoslovakia, East Germany, Russian Empire, ...
  - states that are not or only partly recognised but issue money that is really used: Transnistria, Somaliland,
    Abkhazia, Northern Cyprus, Taiwan, Kosovo, ...
  - fantasy and souvenir issuers, which are not legal tender: Sealand, zero euro souvenir notes, ...
- **Keyword variants:** each entry has names, short names, adjectives, abbreviations and what is written on the
  money. "Soviet", "USSR", "U.S.S.R.", "CCCP" and "СССР" all mean the Soviet Union. Words that are also common words
  ("turkey", "chad", "us") count only when written as a name ("Turkey", "US").
- **Several countries or uncertainty:** "Soviet or Russian", "Russia or Belarus" give all the named countries.
- **Related countries:** people often name a predecessor or successor, so related entries are searched as well,
  but only when their years fit the customer's period:
  - "a Russian note" from 1961 also searches the Soviet Union; from 1910, the Russian Empire
  - "a Soviet note" without years does not search its 15 successor states
- **Regions:** "somewhere in Europe", "Balkan", "Baltic", "Latin America", ... The search runs without a country
  filter, and the results are filtered by region locally.
- **LLM fallback:** only when the finder recognises nothing in the message is the LLM's reading of the place
  (`criteria_update.place`) looked up. If that fails too, the words are kept as the customer said them.

Numista's issuer list (about 12 000 issuers, including cities and notgeld) is matched to these entries by local
code:
1. an exact name match, ignoring years in brackets ("Russian Empire (1547-1917)");
2. among those, an issuer whose years fit, named like our country ("United Kingdom", not "England"), the most
   specific one (a parent issuer includes its children);
3. otherwise an issuer of a related country whose years fit: Weimar Republic → "Germany (1871-1948)".

A name that only contains the keyword ("Chinese Soviet Republic") is never taken for the Soviet Union while an
exact match exists.

## Numista data (terms of use)

Numista's terms decide where its data may go. The design keeps two kinds of data apart (`app/agent/schemas.py`):

| | Our own data | Numista data |
|---|---|---|
| What | the customer's words and criteria, our LLM's identification, list numbers, N# and links built from it | titles, years, mintages, catalogue numbers, side descriptions, pictures |
| Where | graph state, PostgreSQL, LangSmith traces; the LLM gets all but the N# and links (D27) | **only** the chat's short-term memory (`app/agent/memory.py`): this process, dropped after 1 hour without activity; the ranking model alone gets a result's title, years and Pick/KM number (D27) |
| Shown | always | only while the chat is active, with **Source: Numista · N#...** on every result and card |

How that is enforced:
- **Search:** `search_catalog` writes the items to the short-term memory and returns only their ids.
  `compare_results` reads them there and writes only references (`ResultRef`: N#, list number, our score, our LLM
  identification) to the state.
- **Saved messages:** a reply with results is saved in our own words (number, our identification, N# and link).
  `render.for_customer` adds the Numista data at the moment the reply goes to the browser. After the memory has
  expired, the chat shows our own lines (N#, link, and our LLM's description) and a note: "the catalog details are
  only kept while the chat is active".
- **Results:** every result shown is saved (`search_results`, see below) with the N#, its link, our score, and
  the title, years and description written by our LLM; never Numista data.
- **LLM:** never gets Numista data, except a result's title, years and Pick/KM number in the ranking brief (D27).
  No model gets an N# or a record link: the conversation goes to the models through `render.for_model` (list
  numbers and our own names).
  - The question agent sees only our identification and whether an item has a catalog record. For exact figures it
    points to the card and the Numista link.
  - The comparison is local code.
- **Tools:** no tool returns Numista data, because tool calls are traced and tool results go to the LLM.
- **Caching:** the Numista client keeps no item cache. Only the issuer and object type lists stay in memory, for
  an hour. Reuse within a chat goes through the short-term memory, which also saves requests (the quota is small).
- **Tests:** they check that the customer sees the catalog texts, but that the state, every database table
  (checkpoint blobs included), the Found list and everything sent to the LLM do not contain them. A real run checked
  all 63 steps of the LangSmith traces of one chat: no Numista text.

## Period: read by the analyzer, checked locally, or asked (`app/agent/periods.py`)

Customers often know no exact year. The analyzer reads their words into `year_from`, `year_to` and `era` (as the
prompt shows it, below); local code validates the years and turns an era into years to search:

| Customer says | Search period |
|---|---|
| "from 1961", "year 2003" | that year |
| "between 1950 and 1960", "1950-60" | that range |
| "around 1900" | 1895-1905 |
| "the 70s", "the sixties", "mid-80s", "early 1960s" | the decade, or its part |
| "late 19th century", "early twentieth century" | that part of the century |
| "before 1950" / "after 1990" | 1900-1949 / 1991 until today |
| "the newest one, still issued", "current", "modern" | era current: series still issued (searched as the last 25 years); LLM candidates whose issue ended more than 25 years ago are left out, even if still legal tender (a 1935 dollar). "Old" leaves out candidates first issued in the last 30 years |
| "old" | era old: more than 30 years ago |
| "I don't know the year" | era unknown: no period |

In "1000 rubles 1961" the 1000 is a face value, not a year (the analyzer's prompt says so). The period is not a mandatory question: `ask_period` (buttons **Modern (still in use)**, **Old** and **I don't
know**; or typed years) is asked only when the dialogue policy finds it the most informative open field of an
identification, and never in a thematic search or an overview. **Old** asks for approximate years next.

## Names of our own (`name_items`)

Found keeps our LLM's name for every item, never Numista's title. An item the LLM identification covers has its
name already. For the others, our LLM lists the currency's notes from its own knowledge (`CurrencyOverview.notes`:
title, face value, years, Pick / KM) and plain code compares them with the item (same rules as `compare_results`).
The overview gets that list with the currency (no extra call); a search asks for it only if a shown item has no name.
"Catalog item" remains only if our LLM does not know the note.

## Pictures: Wikimedia Commons (`app/agent/pictures.py`, tool `find_pictures`)

Numista's pictures may be shown only while the chat's short-term memory has the item; they are never saved. Pictures
that can be saved (Found) come from Wikimedia Commons (free licences), with their author and licence shown.

- `find_pictures` runs **after** the Numista lookup and the names, only for a list that is shown (not before a
  "more details, please" question).
- Queries come from OUR data only: the items' names from our LLM ("karbovanets 1995", "Ukraine banknote 1995"), the
  overview's currency names, or the customer's words. At most 3 queries, one at a time, and only what is left of the
  message's 6 picture queries after the ranking step's own searches (Commons answers parallel
  searches "too busy" sooner), cached for a day. After the reply (the page asks for the pictures), the searches
  have their own budget and are added to the chat's usage (`picture_queries`; a cached answer counts too). A search reads 200 file names and asks the pictures of up to 50
  that name the face value.
- Matching by file name is local: the item's face value, years within the item's years, the currency (any form of
  its name: "hryvnia" / "hryven", or its ISO code: "10UAH2015avers.jpg"; or the country and a word for money); a
  Pick number decides alone (not our model's guessed number for an AI suggestion); another country's file never fits, nor a coin's file for a banknote (or the reverse),
  nor a file naming a state our country data does not know ("Khorezm People's Soviet Republic": its "Soviet" alone
  would name the Soviet Union; `pictures.unknown_states`). The currency may be any spelling in the unit table
  ("roubles"). An item without a fitting file shows no Commons picture: none rather than a misleading one.
  Files naming one of the item's years come before files without a year.
- Then the picture itself (`app/agent/picture_check.py`): the Commons picture and Numista's are downloaded into memory,
  trimmed, reduced to a difference hash (64 bits) and a colour layout, and compared; a Commons picture that looks
  different is not used. Numista's picture is dropped right after (never saved or logged). Numista's picture host
  challenges unknown clients (Cloudflare); by the site owner's decision the check sends a browser-like User-Agent
  ("Mozilla/5.0"). If it is refused anyway, the check says "not checked", pauses for 10 minutes, and the file-name
  match alone decides. Alike: (shape bits <= 11 and colour <= 0.09) or (bits <= 20 and colour <= 0.05), calibrated
  on real karbovanets pictures (no other value passed; 22 of 34 same-item pairs did); or the same printed design by
  feature matching (25 or more matched points, OpenCV ORB, as in the ranking step's photo comparison).
- At most the front and the back. Shown: Commons pictures first; otherwise Numista's while the memory has them.
  Found: Commons or the "no image" icon.
- Commons answers a busy search with HTTP 200 and `cirrussearch-too-busy-error` (often, 20 Dec 2026): tried twice
  more (after 1 s and 2.5 s), then the files whose names begin like the query ("10 hryvnia", "10-Hryvnia": a lookup
  by name, `list=allimages`, which does not use the search engine); else no pictures (never a failed search). The User-Agent names the app and its public contact
  (`COMMONS_USER_AGENT` in config.py).

## A currency in general (`app/agent/overview.py`)

"What banknotes did the karbovanets have?" is the analyzer's intent `overview` (asking for one item, "the highest
one", stays `describe`). No period question:

1. `name_currency`: our LLM names the currency (`Brain.overview`): country, name as catalog titles write it
   (singular and plural), years of issue, and its notes (our own names); the customer's own years win;
2. `browse_currency`: **one** Numista request: the country's items of those years (one page of up to 50); program
   logic keeps the items whose title names the currency and sorts them by face value; the examples shown first are
   the ones showing a preferred theme ("preferably Berlin"), then examples spread over the face values;
3. `name_items`, `find_pictures`, `present_overview`: names, Commons pictures, the list;
4. the whole list is shown (not limited to 8), with the tick boxes; it is saved but not in Found: only the items
   the customer chooses go there. A full page (50) says that there are more and asks for the years.

Real runs: the karbovanets: 1 request, 20 banknotes, all named by our LLM, 14 with Commons pictures; the euro:
1 request, 13 banknotes. The LLM call with the notes takes about 20 s (about 3 s without them).

## Lookup: the LLM decides, Numista confirms (`app/agent/lookup.py`)

`identify_item` asks the LLM which items the description most likely is (`Identification`: title, country, face
value, years, Pick / KM number, description, both sides), most likely first, at most 5. Only the customer's
description goes to the LLM. Then `search_catalog` looks them up with as few Numista requests as possible. Numista
takes one issuer per request and has no way to fetch several items at once:

1. Candidates far from the customer's period (more than 5 years) are left out, with no request.
2. **By country and years:** ONE request per country for all its candidates (a page of 50), matched locally.
   Usually the only request.
3. **By number:** one request per Pick / KM number, only for a candidate the page did not confirm with its years,
   and only if the page was full (more items than one page) or the candidate ranks above everything found so far.
4. **By description:** only if nothing was found, a search with the customer's details.

Lookups return summaries (title, country, years). The full details (1 request) are fetched only when the customer
opens an item's **More details** (`POST /api/chat/<id>/details` → `ChatService.details`, no graph run, no LLM). The
yearly printing figures are one more request, made only when the customer clicks "Show printing figures" there
(`ChatService.printing_figures`). Both stay in the short-term memory with the item.

`compare_results` (`app/agent/compare.py`, plain code) **confirms** each item against its candidate:

| Evidence | Points |
|---|---|
| same Pick / KM number | 3 |
| same country (related country) | 2 (1) |
| same face value | 1.5 |
| same currency | 0.5 |
| years overlap | 1 |
| words in common in the side descriptions | up to 2 |

- A different face value rules an item out: a number that points to something else (the LLM was wrong) is not shown.
- An agreement of 3 or more confirms the item. The candidate's title and description then name it in the Found list.
- Order: the LLM's most likely candidate first, then the stronger agreement and the closer match with the
  customer's description.

Real runs (Gemini and Numista):

| Customer | Numista requests | Result |
|---|---|---|
| "A Soviet 1 ruble banknote from 1961" | 1 (was 11 with the description search) | P-222, a list of one |
| "A Soviet 3 rubles banknote, green", **Old**, "around 1960 I think" | 3 | P-223 (1961) and P-219 (1947) |
| "the current 20 euro note, still in use" | 2 | Europa series first, then the 2002 series |
| "Canadian 5 cents silver coin with Queen Victoria, late 19th century" | 2 | KM#2, a list of one |

## State (`app/agent/state.py`)

Saved after every step (PostgreSQL), so it holds no Numista data.

| Field | Content |
|---|---|
| `messages` | the conversation, in our own words |
| `phase` | `choose_kind`, `choose_method`, `describe`, `results`, `selected` |
| `item_kind`, `method` | set by the buttons |
| `criteria` | `SearchCriteria`: everything the customer described, over all messages (countries / related / regions / place text, face value, currency, years or era, approximate?, material, each side separately, other details) |
| `period_asked`, `period_choice` | the period question was asked (once per chat); a click on its buttons |
| `clarification_rounds` | clarifying questions asked so far |
| `identifications` | the LLM's own identification from the last search |
| `catalog_hits` | the last lookup: item id, how it was found, which candidate (their data: short-term memory) |
| `last_search` | how the last lookup ran: places, era, every query with its hit count, requests used |
| `results` | `ResultRef` per result, in the order shown (N#, link, number, score, side mismatch, linked identification) |
| `selected_item_ids` / `rejected_item_ids` | items marked "mine" / "not it" items (left out of later searches) |
| `pending_question` | a question kept while asking "which one do you mean?" |
| `analysis`, `search_failed` | this turn only |

User and chat id come as run context (`ChatContext`), not as state.

## Database (PostgreSQL, `app/db.py`)

| Table | Content |
|---|---|
| `users` | Google account id, name, email, first and last seen |
| `chats` | id (= LangGraph thread id), owner, `title` (the first description, shortened), kind, method, phase, `criteria` (JSONB: everything the customer described), created / updated, `deleted_at` |
| `messages` | per chat: role and text, in our own words |
| `search_results` | every result shown in a chat: list (`search_no`) and number, N#, link, our score, LLM title / years / description, and the flags `visible` and `chosen` |
| `checkpoint*` | LangGraph's own tables: the full graph state of every chat, so a chat continues after a restart |

Which results are **visible** (shown in the Found list; the chat itself shows all of its results):
- the items the customer chose, or, if nothing was chosen, the latest list shown;
- invisible: earlier (broader) lists, the items not chosen, and items the customer rejected ("not this one"),
  and items removed on the Found page (the chat keeps them).

Chats (`/chat` opens the latest one, with the list of all chats beside it):
- **New chat** reopens a chat that has not started yet (nothing chosen), so empty chats do not pile up.
- **Delete chat** deletes its messages, its graph state (checkpoints), its results and its catalog data in the
  short-term memory. If it has items in Found, the customer chooses whether to keep them. Kept items leave a stub
  of the chat (owner, kind, title, `deleted_at`) so the Found entry keeps its name; the stub goes when its last
  item is removed from Found. LangSmith traces, if tracing is on, are not deleted.

- Locally the `db` service of `docker-compose.yml` (PostgreSQL 17) runs with no published port, and its data is
  kept in the `db-data` volume.
- The schema is applied at start (`CREATE ... IF NOT EXISTS`).
- Without `DATABASE_URL`, everything stays in memory, as the tests do.
- The tests in `tests/test_database.py` run against the compose database, each in its own schema.
- The app still runs one gunicorn worker, because the short-term memory of Numista data is per process.

## The result list

Every item of the list, in the browser (`render.result_items`, built when shown, never saved):
- pictures (Wikimedia Commons first, else Numista's while the short-term memory has them, else the "No image" icon),
  title, country, years, catalogue numbers, the side-mismatch note, **Source: Numista · N#** with the link
- **More details** (folded; `render.details`, asked from the server when opened): catalogue numbers, type, series,
  issuer, ruler, material, size, weight, shape, printer / mint, both sides with their lettering (and translation),
  watermark, demonetization, comments, and **Show printing figures** (one request on the click). Once the
  short-term memory has expired, opening it fetches the details again; if the catalog has nothing, our LLM's
  description
- **Confirm match** (green, for a list of several, not in a currency overview): Found keeps only that item, and a
  "Yours" badge marks it
- **Not this one** (instead of **Confirm match** when a list has one item: it is saved to Found without a
  confirmation, and History and Where to buy work at once;
  `POST /api/chat/<id>/not-mine`, no LLM): the item leaves Found and later searches of the chat, a "Not
  yours" badge marks it, and the reply says what to tell for a new search (and offers **One more search** while a
  plan is left). Saying "not this one" about the only result, with nothing new, does the same
- **History** and **Where to buy** (quieter buttons in the same row, for results with our own identification): the
  customer's request to the goals agent (`POST /api/chat/<id>/history`, `/offers`: a chat turn). With an
  introduction shown the button says **Full history**, and it goes once the full story is in the chat; **Where to
  buy** goes while offers are shown (it stays after a failed search, to try again). The pages decide this from the
  saved chat, so a reload asks nothing again. Offers: a table (seller, listing, price or "see listing", link), on a
  phone one small card per offer

Older chats may still show item cards (`render.card_view`): drawn as they were, without buttons.

A banknote type is identified by its **Pick number**, a coin type by its **KM number**, and both by the **Numista
ID (N#)**. A serial number identifies one single note, not the type.

## Tools (`app/tools/`)

The model-callable tools are LangChain `@tool` functions (`app/tools/builtin.py`), registered with server-side
permissions and plugins; see [tools.md](tools.md). The graph calls its own tools directly (`app/tools/graph.py`:
`find_country`, `find_pictures`). When a turn has several ways to search, a
tool-calling search step (`app/agent/search_agent.py`) lets the model choose its tools, with at most one catalog
lookup per turn. Catalog records never reach a model; after the search, the ranking step
(`app/agent/ranking_agent.py`) orders the shown results with tools, seeing only each result's name, years and
catalogue number plus our own scores.

## Question-answering agent and its middleware

`answer_question` runs a LangChain `create_agent` (`app/agent/qa_agent.py`) with the middleware in
`app/agent/middleware.py`. A general numismatic question while describing ("what does uncirculated mean?") is
routed here too, with the conversation as it is (the question is not turned into a catalog search); details it
states are kept first (`note_details`). Its context holds only our own data: list numbers, N#, our identification, the items
the question is about, and a kept question.

| Hook | What it does |
|---|---|
| `before_model` | no items in the chat → answers "nothing found" and ends without calling the model (`jump_to: end`); not for a general question asked before any list (`QAContext.general`) |
| `wrap_model_call` | system prompt with our facts of this chat's items, the chosen ones, the item(s) asked about and a kept question; only the last 20 messages; logs the time |
| `after_model` | an empty answer is replaced by a fallback message |
| `wrap_tool_call` | **before the tool:** refuses item numbers that are not part of this chat; **after:** a failing tool becomes an error message the model can handle; logs the time |
| `ModelCallLimitMiddleware`, `ToolCallLimitMiddleware` | at most 5 model calls and 6 tool calls per answer |

## LLM calls per message

| Situation | Calls |
|---|---|
| buttons, text in another script, fixed replies | none |
| any other message | 1 (analyzer) |
| search | +1 (identification), +1 to 4 (search step, only when there are several ways to search), +1 (notes list) only if a shown item has no name, +1 to 4 (ranking step, two or more catalog results); Numista per turn: 1 automatic search, up to 2 metadata lists (issuers, object types; cached) and the details of one confidently matched item; More details and printing figures on their own buttons (1 request each) |
| **More details** | none (the record is re-ranked by local code) |
| clarifying question / "what else do you remember?" | +1 |
| an identification or overview answer cut off at the output limit (2,000 tokens) | +1 shorter retry, never more |
| question about the item(s) | +1 to 5 (agent) |

## Running it

- `.env`:
  - `OPENROUTER_API_KEY`, `LLM_MODEL` (default `google/gemini-3.8-flash`)
  - `NUMISTA_API_KEY`
  - `POSTGRES_PASSWORD` and `DATABASE_URL`
  - LangSmith (optional)
- `make restart`, sign in, **New chat**.
- `make test`: starts the database. No API key is needed, because a scripted analyzer stands in for the LLM.

## Developer log ("Load logs")

For accounts listed in `DEVELOPER_EMAILS`, the chat page has a **Load logs** button: a JSON file of the chat
(`app/agent/devlog.py`), built from its saved graph steps and results.
- per turn, the customer's message or button, the replies, and every node that ran with what it changed. That is
  allowlisted fields only:
  - the analyzer's reading and the proposed mode;
  - `dialogue`: the turn's changes and statuses, and the decision with its code;
  - `objective` before and after;
  - criteria, and our hypotheses with their source;
  - `search_decision`: model or deterministic, outcome, fallback rule;
  - the search step's tools offered and invoked, the retrieval used;
  - each catalog query with its family and hit count, page coverage;
  - presentation counts (presented / considered / shared hypotheses);
  - result statuses (confidence, verification, theme status)
- the results table (visibility and chosen flags, no account id), the chat's usage totals (calls, tokens, cost,
  duration), sanitized failures, the thresholds in use, and the LangSmith thread id
- our own data only, like the state: no Numista titles, descriptions or mintages (open the N# links); everything
  passes the central redaction (see [operations.md](operations.md))

From the command line: `docker compose exec web python -m app.agent.devlog <chat id> > chat-log.json`.

## Limitations of AI suggestions

- A suggestion is our model's knowledge, not a fact: it may name an item that does not exist. Only the
  customer's check compares it with the catalog, and only by summary data (country, value, years, catalogue
  number). Designs are confirmed only by a full record's side descriptions.
- One automatic lookup covers one country. Suggestions from other countries stay unchecked until the customer
  checks them, one at a time.
- "Not found in the catalog" after a check means that one page or number lookup had no agreeing record. The item
  may still exist under another country name, period or number.
- Contradictions are checked against the customer's stated facts only (country, value, period, excluded designs).
  Material and category are a small positive signal when a record's title names them, never a reason to exclude.
- The stable id follows the claim's wording: the model naming the same item differently gives a second card.
- Commons pictures of a suggestion are matched by file name only.

## Decisions

- English only: no translation of messages or replies.
- Buttons and local code wherever the answer is fixed or can be looked up; the LLM only where language has to be
  understood or written.
- Numista data stays in short-term memory, with attribution, and never goes to the LLM provider, the database or
  logs. The one exception: the ranking step's model gets each shown result's name, years and catalogue number,
  and our own scores about it (untraced).
- All results shown are kept (our own data only); the Found list shows the visible ones.
- No local LLM: the production server has no GPU. Comparison and country detection stay plain code.
- PostgreSQL, not a vector database: everything stored is structured and per customer and chat.
- Thresholds for now: 3 clarifying rounds, at most 8 results shown, minimum specificity 4.

## Next

- Database backups on the production server (PostgreSQL runs there; it has no backups yet).
- Rating of answers and an evaluation report (Ragas or DeepEval): see
  [requirements-status.md](requirements-status.md).
