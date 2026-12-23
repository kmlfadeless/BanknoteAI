# Agent schema (LangGraph)

The chat that helps a customer find a banknote or a coin. Code: `app/agent/`.

The services behind it: models through OpenRouter, the Numista
API (made-up "Demo Republic" items when `NUMISTA_API_KEY` is not set), PostgreSQL, and search by photo (the vision
model reads one or two photos, [images.md](images.md)). The app works in **English only**.

## The graph in four pictures

One graph run = one customer action: creating the chat, clicking a button, uploading photos or sending a message.
Each chat's state is saved in PostgreSQL (LangGraph checkpointer, thread id = chat id), and its `phase` says where
the dialogue is. Rectangles are graph nodes; diamonds are conditional edges, plain `route_*` functions over the state
(no LLM). Nodes marked **agent** contain a model that chooses its own tools: `search_catalog` / `search_more` (search
agent), `review_search` (review agent), `rank_results` (ranking agent), `pursue_goals` (goals agent) and
`answer_question` (question agent); see [agents.md](agents.md) and [tools.md](tools.md). Nodes marked **LLM** make one
structured model call. Every other node is program logic. The graph has 47 nodes: 26 steps and 21 reply nodes, each
of which ends the run (`END`). The diagrams follow `build_graph` in `app/agent/graph.py`; LangGraph draws the same
nodes and edges with `graph.get_graph().draw_mermaid()`, without the conditions.

| Module in `app/agent/` | Content |
|---|---|
| `graph.py` | `build_graph`: the nodes, the edges, and the services given to the functions that need them |
| `routing.py` | the `route_*` functions: a state in, the next node's name out |
| `nodes/start.py` | the greeting and the buttons before a description |
| `nodes/messages.py` | reading a message or photos and applying it to the criteria and the objective |
| `nodes/clarify.py` | questions, and saying that a search could not start |
| `nodes/search.py` | hypotheses, the lookup, its review, names, ranking, pictures |
| `nodes/results.py` | the list, what the customer does with it, and the replies when there is none |
| `nodes/currency.py` | the overview of a currency |
| `nodes/answers.py` | the goals agent and the question agent |
| `dependencies.py` | `Dependencies` (the services), the customer's tools of a run, whether goals can be pursued |
| `state_view.py` | reading the state: criteria, analysis, the list on screen, the policy's decision |

A node or route is a plain function of the state. One that needs a service takes `deps` as its first argument, which
`build_graph` fills in; one that needs the user or the chat takes LangGraph's `runtime`. Nodes do not import each
other, the routing or the graph. A new node needs its function in one of these modules, its name in `build_graph`, and
an edge. Node names are saved with the chats, so a renamed node breaks runs in progress and the usage history
(`tests/test_graph_wiring.py` pins them).

### 1. Where a run starts (`route_start`)

```mermaid
flowchart TD
    START([run]) --> start{"route_start: what came in?"}
    start -->|new chat, no message| askkind[ask_item_kind] --> E1([END])
    start -->|Banknote or Coin button| setkind[set_item_kind] --> E1
    start -->|Modern, Historical or Unknown at the start| setera[set_era] --> askdesc[ask_description] --> E1
    start -->|By photo or By description, only in the Android app| setmethod[set_method] --> E1
    start -->|photos already read by the vision model| photos["read_photos: see picture 3"]
    start -->|photos with words in English| analyze
    start -->|"the photo is right" or "my description is right"| settle["settle_photos: see picture 3"]
    start -->|period buttons when asked later| setperiod["set_period: see picture 3"]
    start -->|Confirm match| mine["mark_mine: see picture 4"]
    start -->|Not this one under the only result| notmine[not_mine] --> E1
    start -->|History or Where to buy| goals["pursue_goals, agent: see picture 4"]
    start -->|Check in catalog under an AI suggestion| verify["verify_candidate: one targeted lookup"] --> E1
    start -->|skip button of an open question| held["rerank_held: see picture 3"]
    start -->|One more search| more["search_more, agent: see picture 3"]
    start -->|text, mostly non-Latin letters| notenglish[reply_not_english] --> E1
    start -->|text| analyze["analyze_input, LLM: see picture 2"]
```

All of these except `analyze_input` and the agents run without a model call. `verify_candidate`, `not_mine` and
every other reply node end the run.

### 2. Reading a message (`route_after_analysis`, `route_after_note`, `route_intent`)

```mermaid
flowchart TD
    analyze["analyze_input, LLM: InputAnalysis"] --> ra{route_after_analysis}
    ra -->|sent with photos| photos["read_photos: picture 3"]
    ra -->|the answer while photo and description contradict each other| settle["settle_photos: picture 3"]
    ra -->|not English| notenglish[reply_not_english]
    ra -->|defects mentioned| defect[defect_notice] --> ra2{"route_after_analysis again"}
    ra -->|off topic| offtopic[reply_off_topic]
    ra -->|"before a list: a general question"| qa["answer_question, agent"]
    ra -->|"before a list: a question that states details"| note[note_details]
    ra -->|"before a list: a description or an answer"| merge
    ra -->|"after a list: select, question, compare or more that also state details"| note
    ra -->|after a list: the intent| intent{route_intent}
    ra2 --> intent
    note --> rn{route_after_note}
    rn -->|more results with a material change| decision["route_on_decision: picture 3"]
    rn -->|otherwise| intent
    intent -->|"more results, page not used up"| considered["show_considered: rest of the page, no request"]
    intent -->|"more results, a plan left"| more["search_more, agent: picture 3"]
    intent -->|"more results, nothing left"| merge
    intent -->|"describe, refine, correct, relax, change mode"| merge[merge_criteria] --> decision
    intent -->|not the right one| reject[reject_results] --> rr{route_after_reject}
    rr -->|the only result, nothing new| notmine[not_mine]
    rr -->|details given| merge
    rr -->|no details| askmore["ask_more_details, LLM"]
    intent -->|this one is mine| mine[mark_mine]
    intent -->|question or compare| qa
    intent -->|another item| newchat[suggest_new_chat]
    intent -->|done| finish[finish]
```

Before a list (phases `describe`, `await_photos`, `choose_period`, `choose_era`) a description goes to `merge_criteria`; a general
question goes to `answer_question`, through `note_details` first when it also states details. After `defect_notice`
the same routing continues (without the first two branches). The reply nodes (`reply_not_english`, `reply_off_topic`,
`show_considered`, `not_mine`, `ask_more_details`, `suggest_new_chat`, `finish`, `answer_question`) end the run.

### 3. Deciding, searching and reviewing

```mermaid
flowchart TD
    merge[merge_criteria] --> decision{route_on_decision}
    setperiod[set_period] --> rp{route_after_period}
    rp -->|Old without years| askyears[ask_years]
    rp --> decision
    photos[read_photos] --> rph{route_after_photos}
    settle[settle_photos] --> rph
    rph -->|"photo and words contradict each other: asked which is right"| E
    rph -->|other side of the held item| held[rerank_held]
    rph -->|hypotheses from the photos| identify
    rph -->|nothing readable| E([END])
    rph -->|otherwise| decision
    decision -->|"held results, answer about the same item"| held
    decision -->|"held results, typed answer about another item"| identify
    decision -->|ask one field| clarify[ask_clarification]
    decision -->|ask the period| askperiod["ask_period or ask_years"]
    decision -->|currency overview| namecur["name_currency, LLM: picture 4"]
    decision -->|nothing new after a list| ack[acknowledge]
    decision -->|nothing to search| insufficient[explain_insufficient]
    decision -->|search| identify["identify_item, LLM: hypotheses"]
    identify --> search["search_catalog, agent: at most one request"]
    more["search_more, agent: One more search"] --> rs
    search --> rs{route_after_search}
    followup["search_follow_up: the review's one more request"] --> rs
    rs -->|catalog unavailable| searcherr[report_search_error]
    rs -->|the search agent asks| clarify
    rs -->|records or hypotheses| compare["compare_results: local ranking and presentation"]
    rs -->|finished without a request| without[report_without_catalog]
    rs -->|nothing| none[report_no_results]
    held --> compare
    compare --> rc{"route_after_compare: unclear?"}
    rc -->|"empty, unconfirmed, AI only, weak or ambiguous; once per message"| review["review_search, agent"]
    rc -->|clear| rv
    review --> rv{route_after_review}
    rv -->|search_again| followup
    rv -->|ask_before_showing, results held| clarify
    rv -->|nothing presented, records exist| unconfirmed[report_unconfirmed]
    rv -->|nothing at all| none
    rv -->|nothing, search agent finished| without
    rv -->|"identification with more than 8, rounds left"| clarify
    rv -->|show| names["name_items: picture 4"]
```

`set_period` and `note_details` (when a "more results" message changed something) use the same decision as
`merge_criteria`. `route_after_review` is also the branch taken when no review is needed. `search_follow_up` sets
`follow_up_done`, so the review agent never runs twice in one message.

### 4. Overviews, the list and the goals

```mermaid
flowchart TD
    namecur["name_currency, LLM: the currency, country, years"] -->|plan| browse["browse_currency: one catalog page"]
    namecur -->|no place known| E([END])
    browse -->|catalog unavailable| searcherr[report_search_error]
    browse -->|nothing of the currency| noov[report_no_overview]
    browse -->|examples| names
    names["name_items: our own names, LLM only if one is unnamed"] --> rank["rank_results, agent: needs two catalog results"]
    rank -->|"pictures later: the page asks after the reply"| route{route_after_pictures}
    rank -->|"pictures now: lazy pictures off"| pics[find_pictures] --> route
    route -->|overview| overview[present_overview]
    route -->|search| list[present_results]
    list --> rg{"goals ticked?"}
    mine[mark_mine] --> rg
    overview --> rgo{"goals ticked and an example with our identification?"}
    rg -->|yes| goals["pursue_goals, agent"]
    rgo -->|yes| goals
    rg -->|no| E
    rgo -->|no| E
    goals --> E
```

The deployed app loads pictures lazily (`Dependencies.lazy_pictures`): `rank_results` goes straight to the
presentation, and the page asks for the pictures after the reply (`ChatService.enrich_pictures`, its own budget, no
catalog or model request except the optional photo check). `find_pictures` runs inside the graph only when lazy
pictures are off (tests, scripts).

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
place from a question. Local code validates and applies it (`messages.apply_message`), each rule a function of its own:

1. the facts (`messages.merged_facts`): the merged values, the period (`with_period`), the place (`named_places`,
   `with_places`), the zero euro issuer (`with_zero_euro_issuer`);
2. the objective (`dialogue.apply_turn`): a trait the reading left out and what it means for the mode
   (`add_local_traits`, `examples_wanted`), new and restated values (`note_values`), themes (`remove_themes`,
   `add_themes`, `exclude_themes`), fields that do not matter or are unknown (`answered_fields`, `relax_fields`,
   `withdraw_fields`), hedges (`soften_hedged`), and the mode (`traits_as_themes`, `switch_mode`);
3. the next step (`dialogue.decide`).

The order is part of the rules: a value wins over "any" in the same message, and the mode is chosen last. In detail:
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
- "Only Germany" about zero euro souvenir notes keeps our code for them first (`zero_euro`, then the country). A
  face value of 0 euro always makes it `zero_euro`, never the Eurozone (`eu`). Numista has no such issuer and does
  not list these notes among the banknotes: they are exonumia of the type "Souvenir banknotes › Zero-euro
  banknotes", filed under the country they are about. So the one request asks for that object type (found by name in
  the cached `/object_types` list), with the country as issuer when it is known, and with the landmark in the
  title, because thousands of them share one face value (`numista._zero_euro_notes`, `lookup._landmark`). When the
  list does not name the type, the exonumia are searched for "0 euro" and only titles that begin with it are kept.
  A record counts under both its country and `zero_euro` (`catalog.issuer_codes`, `ranking.Record.collection`);
- a record that contradicts a fact the customer gave (a 1 ruble coin for "1 kopeika") is never presented, linked to
  a suggestion or saved as a match (`presentation.select`), also when nothing else was found: our model's own
  suggestion keeps its place, and "show the others" lists the record with what does not fit. The one exception is
  the customer's own catalogue number: its record is shown with what does not fit, and saved only on request.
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
don't know the year" withdraws the value (unknown).

**A corrected country** ("a German 100 Mark note", then "sorry, I meant Austria") also reassesses the currency
(`dialogue.reassess_currency`): it belonged to the country that was wrong, so it stays only as an uncertain hint, apart
from the amount. The amount, the years and the design stay required, and the reply says once what became of the currency.
- The analyzer is told what is known and may repeat it, so a currency counts as stated again only when the customer's own
  words name it. Then it is required, whatever we know about the country.
- Unchanged when the country is only made more exact (Germany, then the Weimar Republic) or when both can be right
  (Russia, then Spitsbergen). An overview drops the currency: it names none of the other country's money.
- A stated currency that contradicts a record of the same amount is named as the conflict ("currency", not "face value").
  With nothing to list, the reply adds which currency our model knows for that country, marked as not verified.

Rejected items stay out of later searches; one comes back only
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

`run_search` is one search turn: plan (`planning_criteria`, `new_plans`), choose (a rule, or the search agent in
`_agent_decision`), at most one request, then remember it (`_remember_page`, `_kept_hits`). What becomes of the records
is in `app/services/search_results.py`: `rank_and_present` makes the list, `rank_with_agent` lets the model order it.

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
- **Title words for a text search**: `search_catalog` (and the review agent's `search_again`) may add
  `title_words` to the text search option only: up to 5 words, each from our hypotheses or the customer's
  description (`lookup.evidence_words`), never catalog text; refused otherwise before any request. They replace the
  face value and currency in the catalog's title search (still one request) and are part of the request's key.

An equivalent request already made in the chat (same plan, same title words, and for a text search the same
criteria) is not sent again. A catalogue number the agent adds itself is recorded like a planned one, and years do
not count for a number lookup, because they are not sent. The key (`lookup.request_key`) is taken from the request as
it is sent, so title words an agent chose are checked too, in the search step and in the review step.
A reused page is presented like a new one: whether its records answer the customer's own catalogue number
(`customer_number`, always shown) follows from what they say now (`lookup.from_customer`), never from a number our model
inferred, and holds for the records of that lookup only, not for others ranked with them. The whole page stays in
short-term memory, also records the customer rejected (they are left out of the results, not of the page).
Its page is ranked again from short-term memory while it is there. A successful empty answer is a result too: an
empty page is remembered for the whole chat (`search_flow.page_update`, `cached_page`), so neither the search,
the "Check in catalog" button nor a repeated currency overview (keyed by its countries and years) asks again. A
record the catalog answered does not exist is marked in short-term memory (`ShortTermMemory.mark_absent`): More
details and the preload do not ask for it again. Failures (no answer) are never remembered and may be retried.
`search_decision` records who decided (`model` or `deterministic`), the outcome, the code and whether a fallback
rule was used.

### AI suggestions and catalog matches: one result list (`search_results.ai_suggestions`, `verify_candidate`)

Our model's hypotheses are results in their own right. A `ResultRef` has a `source`:

| | catalog result | AI suggestion |
|---|---|---|
| id | `numista-…` (catalog key) | `ai-…`: a hash of the whole claim (country, value, unit, years, catalogue numbers, title), stable across lists |
| N#, link | yes | none until the customer's check matches a record (`catalog_item`); never invented |
| status | the ranking's coarse verification and theme status | "AI suggestion · not verified in the catalog" |
| `checked` / `conflicts` | what the record confirms / contradicts of the linked claim | after a check only |
| More details | the catalog record (one request the first time), printing figures | our model's own text, marked "(our AI)"; no request, no figures |

- **Discovery** (thematic search): the list is filled up to five cards with hypotheses no presented record covers,
  in the model's order of relevance. A suggestion must claim the theme asked for: by the words of its design, by our
  vocabulary's relations (`themes.Expansion.kinds`: a lion is an animal, an eagle a bird; never the other way round),
  or by our model's own statement of which requested and ruled-out themes the item shows (`shows_themes`,
  `shows_excluded` of `ThematicIdentification`, asked for only in a search by theme). A theme no vocabulary could
  list ("famous scientists") works through that statement. It is part of the hypothesis: the card still says that
  the theme is our AI's assumption, only a record's own words verify it, a statement our vocabulary contradicts (an
  electric train for "steam locomotive") does not count, and a ruled-out theme shown either way excludes the item.
- **Identification**: suggestions are shown only when no catalog record is presented. A list of suggestions only
  confirms nothing, so the dialogue keeps collecting facts as before a list (`graph.catalog_listed`).
- **Excluded**: a suggestion the customer's own facts contradict (`search_results.candidate_conflicts`): a ruled-out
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
  matched record's N# and link, `checked` and `conflicts`, or "not found in the catalog". A record that contradicts
  the suggestion or the customer's facts is never linked: the suggestion stays unverified and the reply says why. A
  record already listed is not added twice. The saved row is updated, not duplicated. One check per suggestion.
- **Saving**: an AI suggestion can be saved like any result. Its row keeps its status (`search_results.status`) and
  an empty N#. Found shows "Source: our AI's suggestion, not verified in the catalog", and removes it by its id.
- **Pictures**: Commons files whose names fit the suggestion's claim (value, years, currency or country), with
  author and licence. With no catalog picture to compare, they stay "unverified" and verify nothing.

### The review step after an unclear search (`app/agent/review_agent.py`, `search_flow.review`)

When the message's automatic search ends `empty`, `unconfirmed` (records, none linked), `ai_only`, `weak` or
`ambiguous` (several equally strong records for one hypothesis), the review agent (at most 2 rounds, once per message)
chooses with tools the server checks: `search_again(option, title_words)` (one untried option; the turn budget is
raised once, so a message makes at most two automatic catalog requests; not offered for `ambiguous`),
`ask_before_showing(field, question)` (one question, the results kept in `held_hits` and ranked again with the answer
or shown by the skip button, without a new request), or `show_results`. A failed or undecided review shows the
list. It sees our own data only (D27): list numbers, our names, Pick / KM, our labels, the customer's details and
goals. Never reviewed: **One more search**, the follow-up itself, a thematic search, a currency overview. How the
answer is merged into the held hypotheses (`app/agent/evidence.py`) and the question rules:
[agents.md](agents.md#clarification-questions-and-skipping-them),
[agents.md](agents.md#merging-evidence-from-several-photos-and-answers-appagentevidencepy).

### The customer's goals: history and buying (`app/agent/goal_agent.py`, `app/services/offers.py`)

Above Banknote / Coin the customer may tick **Tell me about its history** and **I want to buy one** (both off), kept
as `wants`. With a goal ticked, `pursue_goals` runs after a new list (after an overview only when an example has our
own identification) and after **Confirm match**; **History** and **Where to buy** under a result run it for that
request (`goal_request`, from `route_start`). History texts and offers are kept with the chat (a reload asks
nothing). The agent, its tools, the shop checks and limits: [agents.md](agents.md#the-customers-goals-history-and-shopping).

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
contradiction. Number words count as their language does ("10 Milliarden Mark" is 1e10, "5 crore" 5e7). "1 Billion Mark"
can be 1e9 or 1e12: unknown, except in a record of a German-speaking issuer. The comparator (linking) and the ranking use the same rule (`compare_denominations` / `same_unit`), so
a record the comparator rejects is never ranked as a match of that hypothesis.

**More details re-evaluates the record** (`search_results.recheck`). Opening an item's details fetches its full record
(one request, the first time) and ranks it again with the same ranking: the customer's criteria and themes, the
hypothesis it was linked to. The transient match in short-term memory is updated; the list, its numbers and its
revision stay as published; no search, no model call. The customer gets a short note in our words when it matters:
the full description shows the theme; it does not mention it (not proof of absence); or something contradicts (the
face value, the unit our AI expected, a ruled-out country or design). A summary-only record says that the design is
not checked.

The presentation policy then sorts the page:
- **Presented**: linked to a hypothesis, supported by a value, number, side or theme match, or the customer's own
  text search when no unverified required theme is at stake. A thematic list shows at most 5 (`THEMATIC_MAX`),
  an identification at most 8 (more: one question first while rounds are left).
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
| `describe` | send one or two photos, a description, or both; answer clarifying questions | `await_photos`, `choose_period`, `results` |
| `await_photos` | the same; a photo was asked for (the other side, or a better one) | `describe`, `results` |
| `choose_period` | click **Modern (last 25 years)**, **Historical** or **Unknown**; or type the years | `describe`, then the search |
| `results` | open **More details** on any item (one catalog request the first time, no graph run); click **Confirm match** (no LLM) or say "number 3 is mine": Found keeps only that; **Not this one** under the only result; **Check in catalog** under an AI suggestion; **One more search** while a plan is left; **History** / **Where to buy** (the goals agent); ask about the items; add details or say "none of these" (search again); stop | again `results`, or `describe` |
| `selected` | only in chats from before the list showed every item's details: treated like `results` | |
| `choose_method` | only in chats saved while the start asked photo or description first: treated like `describe` | `describe`, `await_photos`, `results` |

A **different** item (another country, a coin instead of the banknote) gets "please start a new chat".

### Rules from the brief, and where they are

| Rule | Where |
|---|---|
| Banknote or coin first, before any input | a new chat runs the graph once: `ask_item_kind` → buttons with pictures; the click goes to `POST /api/chat/<id>/kind` → `set_item_kind`. No LLM |
| Photo or description | either or both, in one step after the era buttons: photos, with or without words, go to `POST /api/chat/<id>/photo` and are read by the vision model before the run; `read_photos` applies the readings and the words together, or asks which is right when they contradict each other (`settle_photos` takes the answer) ([images.md](images.md)). The Android app still asks for the way first (`POST /api/chat/<id>/method` → `set_method`) |
| English only | local check first (mostly non-Latin letters → `reply_not_english`, no LLM call); other languages in Latin script are recognised by the analyzer (intent `not_english`). Inscriptions quoted from the item may be in any script |
| Off-topic message | intent `off_topic` → `reply_off_topic` (phase unchanged) |
| Too broad / too many results: ask more | the dialogue policy asks the most informative open field (never twice; never what the customer called unknown or "any"); more than 8 results in an identification → `ask_clarification`; at most 3 rounds, then search if searchable, else `explain_insufficient` |
| The list is the answer | identification: `present_results` saves the list to Found as possible matches; thematic: nothing until **Save to Found**; `present_overview` saves the page, visible in Found, and says when it is one page only; **Show the others** saves its items without showing them in Found until the customer chooses or saves them; every item's details are folded under **More details** |
| "This one is mine" | the **Confirm match** button (`POST /api/chat/<id>/mine`, not shown in a currency overview: the customer asked about the whole collection) or the analyzer's `select` → `mark_mine`: Found keeps only the item(s) named, the list stays. Changing it later works the same way |
| "I'm interested in the 1000 yen one" | `select` without a number: the listed items are compared locally with the country, face value, currency and years the message names (`app/services/selection.py`; no model, no request). One fits: it is chosen. Several: the question names only those numbers, and a further detail narrows them. Every fact required before stays required: when the newest detail fits only items that contradict one ("the 1000 yen one", then "the 2010 one" of a 5000 yen note), none is chosen, Found stays as it is, and the reply names both sides. The answer decides: a corrected detail replaces its earlier value, a repeated one withdraws the other, a number settles it. None fits the message at all: a new search. Design clues are not compared, since most summaries have none: the question is then about the whole list |
| A question about an item | intent `question` → `answer_question` with the items named (number, name, year) or all of them; Found is unchanged. If unclear, the agent asks which number |
| Not happy with the result | more details → search again; "not it" / "not number 2" → those items are left out of later searches |
| No misprints / printing defects | `WELCOME` text, and `defect_notice` whenever a message mentions them |

### A list is a draft until it is shown

A search writes its results to `draft`; `results` is always the list on the customer's screen. The draft replaces it when
it is published. When the review step asks a question first, or the run fails, the old list and its buttons stay valid.

Every action takes the chat's lock (`ChatService`) and checks inside it that the chat still belongs to the customer, that
the list revision the button names is the published one, and that the item, plan or held result is still there. So an
action of another browser tab, or a chat deleted meanwhile, is noticed however long the wait was: the customer reads that
the list has changed, and nothing is saved.

### Numbers always mean the same item

The result list is numbered once (at most 8 when identifying, 5 in a discovery list or an overview), and these numbers stay: "the third" means number 3 from the list, also in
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

- **Coverage:** 285 entries with 998 aliases (`app/knowledge/data/countries.json`).
  - existing countries
  - countries that no longer exist: Soviet Union, Yugoslavia, Czechoslovakia, East Germany, Russian Empire, ...
  - states that are not or only partly recognised but issue money that is really used: Transnistria, Somaliland,
    Abkhazia, Northern Cyprus, Taiwan, Kosovo, ...
  - fantasy and souvenir issuers, which are not legal tender: Sealand, zero euro souvenir notes, ...
  - a territory with issues of its own that is no country: Spitsbergen (also "Spitzbergen", "Svalbard", "Arktikugol").
    Numista files its coal company tokens under an issuer with the code `spitzbergen`; the issuer is found by its name, in
    either spelling. "Russian" or "Norwegian" for such an item is no contradiction (`countries.may_be_one_place`).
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
- **Order:** the analyzer's `place` is resolved first; only when the reading names no place, no purchase place and
  no exclusion are the customer's own words scanned. A misspelt country ("Ukrane") is corrected by a close match of
  one word (`countries.fuzzy_country`, similarity 0.85 or more, one country only), only where a place is said: the
  analyzer's `place`, a one-word message, or a word after "from". A place the finder does not know
  (a fantasy name) is kept as the customer said it (`place_text`).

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
| "before 1950" / "after 1990" | the years the analyzer gives; an end year alone is searched as the 50 years before it (`BEFORE_SPAN`) |
| "the newest one, still issued", "current", "modern" | era current: searched as the last 25 years (`CURRENT_SPAN`); our model's candidates whose issue ended more than 25 years ago are left out, even if still legal tender (a 1935 dollar) |
| "old", **Historical** | era old: searched up to this year minus 26 (`OLD_AGE`, where "Modern" starts); candidates first issued after that year plus 5 years of tolerance are left out |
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

- Pictures are searched only for a list that is shown, after the lookup and the names. In the deployed app this
  happens after the reply: the page asks for them (`ChatService.enrich_pictures`, `pictures_revision`: once per
  list); the graph node `find_pictures` runs inside the run only when lazy pictures are off (tests). The same step
  asks the Smithsonian Open Access museum source when `SMITHSONIAN_API_KEY` is set (`app/services/enrichment.py`).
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
  feature matching (25 or more matched points, `COMMONS_SAME_DESIGN`, OpenCV ORB at the pictures' own size: this
  pairing was not part of the photo-comparison measurements, whose 60 / 15 thresholds apply only to the customer's
  photo, see [tools.md](tools.md#photo-comparison-how-the-thresholds-were-chosen)).
- In a search by photo, fitting Commons pictures the catalog's picture could not confirm (none, or not
  downloadable) are compared with the customer's photos by our vision model: one call (`SameNote`), at most 6
  pictures of 640 px, never catalog data (`picture_check.PhotoCheck`); those that show the photographed item are
  shown as checked.
- At most the front and the back. Shown: Commons pictures first; otherwise Numista's while the memory has them.
  Found: Commons or the "no image" icon.
- Commons answers a busy search with HTTP 200 and `cirrussearch-too-busy-error` (often): tried twice
  more (after 1 s and 2.5 s), then the files whose names begin like the query ("10 hryvnia", "10-Hryvnia": a lookup
  by name, `list=allimages`, which does not use the search engine); else no pictures (never a failed search). The User-Agent names the app and its public contact
  (`COMMONS_USER_AGENT` in config.py).

## A currency in general (`app/agent/overview.py`)

"What banknotes did the karbovanets have?" is the search mode `currency_overview` (asking for one item, "the highest
one", stays an identification). No period question:

1. `name_currency`: our LLM names the currency (`Brain.overview`): country, name as catalog titles write it
   (singular and plural), years of issue, and its notes (our own names); the customer's own years and place win
   (an uncertain single year is searched with 5 years either side). Without any place the customer is asked for one;
2. `browse_currency`: **one** Numista request: the country's items of those years (one page of up to 50), or the
   equivalent page from short-term memory when the same overview was asked before in the chat; program logic keeps
   the items whose title names the currency (or the whole page of the customer's country when none does and they
   named no currency), narrows to a face value the customer named, and sorts by face value;
3. **5 examples** are shown (`BROAD_EXAMPLES`): first those showing a preferred theme ("preferably Berlin"), then
   examples spread over the face values; the rest of the page is under "Show the others" (no new request);
4. `name_items`, `rank_results` (skipped for an overview), `present_overview`: our own names and the list; the
   pictures follow after the reply. The list is saved to Found as the chat's outcome, without **Confirm match**
   buttons (the customer asked about the whole currency). A full or partial page says that it is one catalog page,
   not the whole collection.

**Several currencies** ("What currencies has Ukraine used since independence?", "from the karbovanets to the
hryvnia"): the model gets the customer's question and may then name the further currencies, transitional ones too, each
with its own years (`CurrencyOverview.others`, at most 5; a required answer, `[]` for a question about one currency: the
live model left the field out while it was optional). Still one catalog
request, for the years of all of them. The reply lists the currencies in the order they were used, marked as our AI's
knowledge, and the examples are shared out over them in the same order. A currency the page shows nothing of is named
as missing (`currencies_missing`), and without any items the list of currencies is still the answer.

## Lookup: our model proposes, the catalog confirms (`app/agent/lookup.py`)

`identify_item` asks the LLM which items the description most likely is (`Identification`: title, country, face
value and unit, years, Pick / KM number, description, both sides), most likely first. Only our own data goes to the
LLM: the customer's criteria, the objective and the customer's recent typed words. Then the search step plans
**single-request lookups** (`lookup.plan_searches`, no request yet), best first:

1. the customer's own catalogue number, with a country;
2. one page of a country's items in the right years for ALL hypotheses of that country (a page of up to 50,
   narrowed to the face value the customer named when the hypotheses share it: Ukraine alone has more than 50
   banknotes), matched locally; usually the most informative request;
3. the photo reader's own country, where the photo showed a more specific issuer (never the first request);
4. a catalogue number our model suggested (one request each; never first while a page of the customer's country
   covers the same hypotheses: `stronger_page`);
5. a text search of catalog titles with the customer's face value and currency, or the agent's `title_words`
   (not in a thematic search).

Hypotheses far from the customer's period (more than 5 years, `PERIOD_TOLERANCE`) or from a ruled-out country are
left out with no request; at most 5 are planned (`MAX_CANDIDATES`). **One** plan runs per message (chosen by the
search agent or a fast path); the review agent may run one more, and **One more search** runs the next one on the
customer's click. There is no automatic per-candidate lookup, second country or pagination.

Lookups return summaries (title, country, years). The one confident match about to be shown is fetched in full
(one details request) and ranked again. Other full details (1 request) are fetched only when the customer opens an
item's **More details** (`POST /api/chat/<id>/details` → `ChatService.details`, no graph run, no LLM). The yearly
printing figures are one more request, made only when the customer clicks "Show printing figures" there
(`ChatService.printing_figures`). Both stay in the short-term memory with the item.

`compare_results` (plain code: `app/agent/compare.py` links, `app/domain/ranking.py` ranks) **links** each record to
the hypothesis it agrees with:

| Evidence | Points |
|---|---|
| same Pick / KM number (only on a full record, exactly equal) | 3 |
| same country (related country) | 2 (1) |
| same face value, amount and unit (same amount, a unit unknown) | 1.5 (1) |
| same currency | 0.5 |
| years overlap | 1 |
| words in common in the side descriptions (full records only) | up to 2 |

- A different face value or an incompatible unit rules the link out (a number that points to something else: the
  LLM was wrong).
- An agreement of 3 or more (`AGREEMENT_THRESHOLD`) links the record to the hypothesis. Unlinked records are still
  ranked; the presentation policy decides what is shown (above).

## State (`app/agent/state.py`)

Saved after every step (PostgreSQL), so it holds no Numista data. The main fields (the file lists all of them):

| Field | Content |
|---|---|
| `messages` | the conversation, in our own words |
| `phase` | `choose_kind`, `choose_era`, `describe`, `await_photos`, `choose_period`, `results` (and `choose_method`, `selected` in older chats) |
| `item_kind`, `method`, `wants` | set by the buttons and the start-of-chat tick boxes (history, buy) |
| `criteria` | `SearchCriteria`: everything the customer described, over all messages (countries / related / regions / place text, face value, currency, years or era, approximate?, material, each side separately, other details) |
| `objective`, `dialogue` | the search mode and each field's status, the questions asked; this turn's changes and decision |
| `clarification_rounds`, `period_asked` | clarifying questions asked so far; the period question was asked |
| `photo_conflict`, `photo_left_out` | the photo's reading and the customer's words while it is open which is right, with the fields already decided; whether the last photos show another item than described (then they are not compared with pictures) |
| `identifications`, `photo_hypotheses` | our model's hypotheses; those read from the photos (used once by `identify_item`) |
| `search_plans`, `plans_done`, `searched_keys`, `searched_pages` | the planned single-request lookups, which ran, every request made in the chat and the ids each page returned |
| `catalog_hits`, `considered` | the last lookup's records and those ranked but not shown (ids only; data: short-term memory) |
| `search_decision`, `agent_question`, `review`, `review_next`, `follow_up_done` | the search and review agents' decisions (who decided, outcome, code) |
| `held_hits`, `held_identifications`, `clarification` | results kept while the review agent's question is open, and what the answer added or replaced |
| `results`, `result_revision`, `published_revision` | `ResultRef` per result, in the order shown; the list revision card actions must name |
| `draft` | the new list while it is ranked and reviewed; empty once published |
| `ranking`, `goals`, `history`, `shop`, `shop_searched` | the ranking and goals agents' reports; history texts and kept shop offers |
| `selected_item_ids` / `rejected_item_ids`, `rejected_under` | items marked "mine" / "not it" (left out of later searches, with the facts they were rejected under) |
| button inputs (`mine_number`, `not_mine_number`, `goal_request`, `verify_number`, `more_search`, `show_held`, `period_choice`, `method_choice`, `photo_readings`, `photo_text`) | the input of that run only, cleared by the node that handles it and at the start of every run (a failed run may leave one) |
| `analysis`, `search_failed`, `search_error` | this turn only (`analysis` is empty when the message could not be read) |

User and chat id (and the enabled tools) come as run context (`ChatContext`), not as state.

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

Chats (`/chat` opens the latest one, with the list of chats beside it):
- The chat list loads 10 chats at a time (`GET /api/chats?limit=…&before=…`, a cursor), and Found and My photos
  are paginated on the server, 20 per page. A photo is sent with the composer's Send button ("Send photo" /
  "Send 2 photos"). None of this makes a catalog, model or web request.
- **New chat** reopens a chat that has not started yet (nothing chosen), so empty chats do not pile up.
- **Delete chat** deletes its messages, its graph state (checkpoints), its results and its catalog data in the
  short-term memory. If it has items in Found, the customer chooses whether to keep them. Kept items leave a stub
  of the chat (owner, kind, title, `deleted_at`) so the Found entry keeps its name; the stub goes when its last
  item is removed from Found. LangSmith traces, if tracing is on, are not deleted.

- Locally the `db` service of `docker-compose.yml` (PostgreSQL 19) runs with no published port, and its data is
  kept in the `db-data-19` volume.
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

## Tools and agents

The tools each agent is offered, the registry and the plugin are in [tools.md](tools.md); what each agent decides
and what code decides is in [agents.md](agents.md). The graph calls its own tools directly (`app/tools/graph.py`:
`find_country`, `find_pictures`), never offered to a model.

## Question-answering agent and its middleware

`answer_question` runs a LangChain `create_agent` (`app/agent/qa_agent.py`) with the middleware in
`app/agent/middleware.py`. A general numismatic question while describing ("what does uncirculated mean?") is
routed here too, with the conversation as it is (the question is not turned into a catalog search); details it
states are kept first (`note_details`). Its context holds only our own data: list numbers, whether there is a catalog
record, our identification, the items the question is about, a kept question and, for every item, how certain it is
(`evaluation.certainty`: an unverified AI suggestion, partly checked, contradicted). The certainty is in the short index
too, so an answer without a tool call has it, and it asks the model to say so instead of stating a suggestion as a fact.

| Hook | What it does |
|---|---|
| `before_model` | no items in the chat → answers "nothing found" and ends without calling the model (`jump_to: end`); not for a general question asked before any list (`QAContext.general`) |
| `wrap_model_call` | system prompt with our instructions only; then a user message with JSON data: the titles and certainty of this chat's items, the chosen ones, the item(s) asked about and a kept question; then the last 20 messages; logs the time |
| `after_model` | an empty answer is replaced by a fallback message |
| `wrap_tool_call` | **before the tool:** refuses item numbers that are not part of this chat; **after:** a failing tool, invalid arguments or an error of LangChain's tool node become a fixed code and text, never the exception; logs the time, only with tool names we know |
| `ModelCallLimitMiddleware`, `ToolCallLimitMiddleware` | at most 5 model calls (then the graph's fixed reply) and 6 tool calls per answer |

## Model calls per message

| Situation | Model calls |
|---|---|
| buttons (kind, era, method, period, Confirm match, Not this one, Check in catalog), text in another script, fixed replies | none (Confirm match may run the goals agent when a goal is ticked) |
| **One more search**, the skip button of an open question | no message reader, no search agent (the next plan runs directly; held results are ranked again); the ranking agent may run as after any search |
| any other message | 1 (message reader) |
| a search | +1 identification (none when the photos gave hypotheses); +1 to 4 search agent (none on a fast path); +1 or 2 review agent (only after an unclear search); +1 to 4 ranking agent (two or more catalog results; usually 2, since the photo comparison and the parameter labels run in code first); +1 notes list only if a shown item has no name |
| a currency overview | +1 (the currency and its notes) |
| photos | +1 vision call per photo (at most 2), before the run |
| goals (a goal ticked, or History / Where to buy) | +1 to 5 goals agent; +1 per history writer call (at most 2); +1 offer check per shop search that returned pages (at most 3) |
| clarifying question written by the model ("too many", "not it") | +1 |
| a structured answer cut off at the output limit (2,000 tokens) | +1 shorter retry, never more |
| a question about the item(s) | +1 to 5 (question agent; its goal tools may add writer or offer-check calls) |
| **More details**, **Show printing figures** | none (the record is re-ranked by local code; 1 catalog request each, the first time) |

Catalog requests per message: 1 automatic search (+1 for the review agent's `search_again`), up to 2 metadata lists
(issuers, object types; cached for an hour) and the details of one confidently matched item. All counts are bounded
by the turn budget (8 model and 12 tool calls by default; the goals run adds 8 and 10 once): see
[agents.md](agents.md#loop-termination-and-resource-bounds).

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
(`app/agent/devlog.py`), built from its saved graph steps and results: per turn the customer's message or button,
the replies and every node that ran with allowlisted fields (the analyzer's reading, the dialogue decision, the
objective before and after, hypotheses with their source, every agent's report, each catalog query with its hit
count, presentation counts, result statuses), the results table (no account id), usage totals, sanitized failures,
the thresholds in use and the LangSmith thread. Our own data only: no Numista titles, descriptions or mintages; it
passes the central redaction. What each agent report contains: [agents.md](agents.md#developer-log-and-langsmith).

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
- Commons pictures of a suggestion are matched by file name only (with no catalog picture to compare); in a
  search by photo they may be checked against the customer's photo.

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
- Thresholds: 3 clarifying rounds, at most 8 results shown, minimum specificity 4.
