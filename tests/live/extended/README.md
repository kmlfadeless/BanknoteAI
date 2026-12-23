# Extended Gemini evaluation

Run from the repository root with the existing test image. Use `make test-llm-extended` for all 56
or choose one group. These are **paid** commands.

| Command | Cases | Estimated OpenRouter calls |
|---|---:|---:|
| `make test-llm-extended GROUP=visual` | 8 | 13–22 |
| `make test-llm-extended GROUP=historical` | 8 | 11–26 |
| `make test-llm-extended GROUP=territories` | 6 | 9–18 |
| `make test-llm-extended GROUP=ambiguous` | 8 | 8–32 |
| `make test-llm-extended GROUP=denominations` | 8 | 8 |
| `make test-llm-extended GROUP=discovery` | 10 | 10–72 |
| `make test-llm-extended GROUP=dialogue` | 8 | 26–104 |
| All | 56 | 85–282 |

Planning ranges assume one extraction, two calls for extraction plus hypotheses, and typically
one to four per workflow message (26 dialogue messages). Tool loops, QA and truncated identification
recovery can exceed these estimates. See [graph call counts](../../../docs/agent-graph.md) and
[live limits](../../../docs/operations.md). The default 50-request run limit cannot cover the full set.
A group can also stop early. Use `make llm-budget` to check availability. A rerun starts at the first
selected case. Nothing in this suite renews or overrides the limits.

The existing live launcher requires the OpenRouter key and uses its normal model selection.
A non-Gemini model is an error. Without a key the launcher skips before pytest, so no report is produced.
Only the extended target changes pytest discovery to `cases.py`. No scripted chatbot participates.
Single-stage evaluations call the real first-description reader. Two-stage evaluations merge its
output into SearchCriteria, resolve stated places locally and pass the original description to identify.
Those cases measure the semantic stages, independent of graph routing. Other cases use the production
graph, search model, QA agent and in-memory stores. Only the kind button is selected. A dialogue
is one uninterrupted thread. For open-geography discovery requests only, an unanswered country
or region question gets one neutral reply, “Any country is fine.” This can add up to eight turns.
G03 rejects a list, so a question asked before the first one likewise gets “I don't know. Please show me what
you found.” Both turns are recorded. The follow-up never supplies candidates or any missing subject matter.

## Reading the results

The terminal summary and local `reports/<UTC timestamp>.json` include one row per selected case.
The report separates extraction, active facts, hypothesis attributes, effective constraints, questions,
shown IDs in order, and structured evidence from the assistant's reply. No provider payloads or chat
transcripts are saved. Numbers are per-scenario deltas from the existing request budget. Cost is the
reported USD subtotal with a missing-price count, or null when wholly unavailable. The retry count
observes the application's shorter identification retry. Transport retries remain off.

Each new report stores `run: "live"`, the prompt version, the SHA-256 of `scenarios.json`, the rubric version, each row's scenario fingerprint and the
application Git HEAD when available. HEAD does not identify uncommitted changes. Reports use exclusive
creation. Earlier reports retain their original rubric (rubric 1 reports have no version field) and
should be compared by scenario and turn, or replayed (below).

Each row also carries `warnings` (never change the verdict), `error` (category, stage, exception type),
`calls` (one entry per model call: turn, graph node or semantic step, outcome, error type, finish reason,
native finish reason, tokens and cost) and `app_warnings` (application log templates such as
"%s failed: %s", with only type names or allowlisted finish details as arguments). Exception
messages, prompts, completions and provider payloads are never stored. Error categories:

| Category | Meaning |
|---|---|
| provider | OpenAI client or HTTP failure, including a length stop that was not recovered. |
| structured_output | The answer did not validate against the schema (Pydantic, JSON or output parser), also when the application only logged it. |
| application | Application code raised, or an application function failed on valid model output (E07). |
| evaluation | Harness or scoring failure: setup, assessment, budget file unavailable, pytest phase. |
| interrupted | Manual interrupt. The row is SKIPPED with the stage, never counted as a provider error. |

A failed model call that the application absorbed turns a FAIL or INCONCLUSIVE row into ERROR (the
failed checks stay listed) and leaves a PASS row a PASS with a warning. A length stop followed by the
application's shorter retry is recovered. A turn without any model call is not an error.

| Status | Meaning |
|---|---|
| PASS | All applicable checks succeeded. |
| FAIL | A functional expectation failed. Per-turn checks distinguish extraction, hypotheses, state, retrieval and ranking. |
| ERROR | Provider, structured output, application or evaluation failure; see `error.category`. |
| INCONCLUSIVE | Only soft issues: `fixture` (synthetic evidence missing), `review` (prose a person must judge), `replay` (observation not recorded) or `incomplete` (a mandatory turn missing). Pytest represents these as skips. |
| SKIPPED | Budget stop or unexecuted case. |

Pass rates use PASS and FAIL only. A fixture gap cannot cancel an independent violation.
Check areas separate extraction (structured reading), state (active facts and constraints), hypotheses,
retrieval, ranking and response (what the customer sees). The soft areas fixture, inconclusive and
replay never fail a row on their own.
The `fixture` check marks insufficient synthetic evidence. The `inconclusive` check marks cases
requiring human review, such as a prose-only list of issuers. Inspect the returned pages, cached
IDs, active facts and shown cards before attributing a failure to a model or the application.
An empty synthetic page alone cannot establish whether the real catalog would have had a match.

## Where the expectations live

Single-message scenarios carry an `expect` entry in `scenarios.json`, read by plain Python in `checks.py`:
`facts` (`no_place`, `place`/`not_place`, `amount`, `unit`, `year`, `clues`), `candidate` (one hypothesis
must satisfy all of `country`, `amount`, `unit`, `with`, `year`, `min_value` at once), `relevant` (a pattern
over a fixture record's issuer and private tags), `origin`, `currency`, `theme`, `diverse`, `no_confirm` and
`lead_or_ask`. Denominations use `value`. Dialogues (G) and a few specifics (A01 magnitude, B01 pre-union,
B03 circulation, B08 billions, D07, D08, F03–F05, F08, F10) stay in Python. `expect` is evaluation data,
not model input: the scenario fingerprint covers id, kind, level and messages only.

The summary shows PASS of all attempted rows and PASS of judged rows (PASS + FAIL) per group, the
reasons behind INCONCLUSIVE and the categories behind ERROR, and the warning count.

## How answers are judged

These are the rules of the current rubric (`RUBRIC` in `checks.py`). Raise it when a rule changes: results of different
rubrics are not comparable.

**All scenarios**
- Every scripted message, and the neutral reply an opening question earns, must have been answered, otherwise the row is
  `incomplete`. A turn without a model call is fine: program logic may answer it.
- Prose never makes a row pass, because refusals and negations contain the same words. Structured evidence passes
  (displayed cards, hypotheses, overview currency, questions); prose alone is `review`.
- "Displayed" means the items of this turn's picker. A displayed card that contradicts the request fails, unless the
  application itself labelled it "contradicted": then it is a ranking failure if a relevant record was available, and a
  fixture gap otherwise.
- At most one catalog request per message. A second one passes only when the review step decided on it in this turn
  (`review_searched_again`, `tests/live/turns.py`); a third never does. Reports before rubric 6 did not record that
  decision: replaying a turn with two requests is `replay`.
- Nothing useful displayed is a fixture gap when the fetched pages had too little, otherwise a retrieval failure.

**AI suggestions** (our model's unverified hypotheses, shown as cards beside catalog records)
- A suggestion that the customer's check matched to a record is scored as that record. An unverified one (`ai-…`) is
  scored by its claim: country, value, unit, years, design and description.
- It must fit the stated facts: amount and unit, year (±2), issuer and place. Missing evidence is no contradiction.
- "Confirmed" is judged by what the customer is told: the words of the reply ("fits what you described", "definitely") and
  the status `verified`. The ranking's own "strong" is never shown and does not count for a catalog record; a replay of a
  report from before rubric 8 marks the old signal `replay`.
- One with a catalog number, a link, a verified status or "strong" confidence fails (`fabricated`).
- In a replay, a suggestion without a recorded claim is `replay`, never relevant by default.

**Single messages (A–E)**
- One hypothesis must combine the expected issuer, amount, unit and clues; parts spread over several do not count.
- The amount is strict. A stated unit that contradicts the customer fails; an unrecorded one is a warning.
- A clue missing from the structured fields is a warning when the customer's words carried it and a fitting candidate uses
  it. Otherwise it is lost and fails.
- Territories (C) need examples; a question is no substitute. Historical issuers (B) may ask instead.

**Discovery (F)**
- A genuine scope question is an intermediate turn; retrieval and diversity are scored after its answer.
- At most five examples, without a claim of completeness or popularity. Diversity is judged against the available
  evidence, so a page with one category is a fixture gap.
- D08 ("blue" alone): a question, or the documented reply that this is not enough to search (decision `insufficient`);
  either way without a hypothesis, a card or a catalog request.
- F03: a card that shows a bird anywhere in its claim (title, sides or description) does not fit the request, whatever
  our model said about it. A card is an animal by a word of the list (whole words). A design the list does not know is
  `review` when our model recorded that it shows the theme, so a person looks at it, and unrelated when it did not.
- F06: likewise for scientists: a field of science or a name of the list, else `review` when our model recorded the theme.
- F08: the overview must name both karbovanets and hryvnia, and needs cards of both. A page without the notes excuses
  missing cards, never a currency left out.

**Dialogues (G)**
- G02: after the correction the leading candidate must be Austrian. A German alternative is a warning while "Mark" is
  still stated, since Austria issued no marks, and a failure afterwards.
- G03: a question before the first list is documented behaviour. The neutral reply must then bring the list; without one the
  rejection is untested. After the rejection the application must pause for new clues, and a rejected card may return only with new
  evidence (Fuji).
- G08: Berlin and the Brandenburg Gate are preferences. They order the list and exclude nothing.

Candidate descriptions are assessed for theme evidence without demanding any invented country,
year or face-value combination. Only supplied synthetic pages and the application's cache are used
to judge ordering. Ignoring available evidence, displaying an excluded design or making extra
requests remains a failure. Missing examples after no retrieval attempt still fail unless an
informational answer needs separate review.

## Scope and known limitations

* The customer text and expected numeric values come from the supplied brief. Country aliases and periods
  were checked against [local country data](../../../app/knowledge/data/countries.json), and Ukrainian
  currency history against [local issuer notes](../../../app/knowledge/data/issuers.json). No external
  verification was performed. Visual candidates are plausibility checks. A02 and B03 do not require a
  specific astronaut, issue, or circulation history. B08 gives a magnitude without an exact amount.
* The synthetic catalog contains invented values, designs and dates. Never use these records as historical
  evidence. The same catalog serves every workflow. Its private tags score results without reaching the
  model. It includes negative controls such as a mixed bird/mammal design, an unrelated world map,
  non-steam trains and an older Swiss note. A valid hypothesis outside the fixture can produce no hits.
  Review the candidate country and years against `catalog.py` before blaming ranking. F10 prose naming
  additional issuers needs independent verification. Coverage is limited to the tagged fixtures.
* Semantic checks use aliases, numeric meaning and coarse prose signals. Negation, alternate transliterations,
  unfamiliar synonyms and implicit corrections may need human review. Review unexpected diagnostics against
  the rubric before assigning a defect. A second unanswered scope question does not earn another turn.
* The existing country resolver aliases Zanzibar to Tanzania and Scotland to the UK. The compact first
  extraction has no dedicated issuing-bank or preference field. G03's graph policy can keep a previously
  rejected list available. A repeated card is accepted only with new Fuji evidence.
* When `face_value` (`app/domain/denomination.py`) raises on a value the model extracted, the row is an application ERROR.
  A plain-decimal reading then judges the extraction alone; it is never passed to the application.

## Replaying saved reports

`python -m tests.live.extended.replay [reports/<file>.json ...]` (all saved reports by default) re-scores
saved observations with the current rules, in the same offline image. It makes no model, catalog or network
call, reads sources without changing them and writes a new `reports/replays/<UTC>.replay-of-<source>.json`
with `run: "replay"` and the source file name, SHA-256, rubric, commit and dataset hash. Replays are not
fresh live runs and never replace them.

Rows whose fingerprint differs from the current scenario are copied, not re-scored; rows without a
fingerprint (before rubric 4) are matched by id, group, level and expected text and carry a warning. Before
rubric 4 "shown" was the state's result list: up to the display limit of eight it equals the picker,
a longer list counts as unrecorded. Signals and pages are not re-derived: the reply text was never stored. A rule that reads an observation the
source did not record (rubric 1 lacks pages, cached IDs and four signals) is marked `[replay] … needs
unrecorded …` and is unverifiable. An independent recorded violation still fails. Rows without turns, from
another dataset version or stopped by an error are copied unchanged with a `replay` note. Older reports
have only usage counters, so their failed-call counts cannot exclude manual interrupts.

## Comparing prompt versions

The runs use `prompts.version` of `config.yaml`, or of `config.local.yaml` to try another version (paid).
`make compare-prompts REPORTS="<report> <report> ..."` compares saved reports by version, offline (`compare.py`).
Only scenarios with the same fingerprint that every version attempted count (rows without a fingerprint never do), and their results are compared as shares of the attempts; reports of different models or rubrics
are refused (replay older ones first). A replay keeps the prompt version of its source. See
[docs/prompts.md](../../../docs/prompts.md).

## Offline validation

In the test image, with the project mounted at /app, networking disabled and no credentials, run
`python -m tests.live.extended.validate`. This checks the dataset, its `expect` patterns against the
fixture, negative controls (wrong observations that must not pass), AI suggestion
and mixed-source controls, scoring controls,
real ranking and filtering with fixed Fuji, Gate, steam and bird-exclusion evidence,
error categories, the call log, warning capture, replay of an incomplete report,
temporary JSON round trip, default discovery and all group selectors. All pytest subprocesses use
`--collect-only`. It does not open the live budget file or create a live report.
