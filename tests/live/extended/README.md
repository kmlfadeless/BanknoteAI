# Extended Gemini evaluation

Run from the repository root with the existing test image. Use `make test-llm-extended` for all 56
or choose one group. These are **paid** commands. No live evaluation was run during implementation.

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
Both turns are recorded. The follow-up never supplies candidates or any missing subject matter.

## Reading the results

The terminal summary and local `reports/<UTC timestamp>.json` include one row per selected case.
The report separates extraction, active facts, hypothesis attributes, effective constraints, questions,
shown IDs in order, and structured evidence from the assistant's reply. No provider payloads or chat
transcripts are saved. Numbers are per-scenario deltas from the existing request budget. Cost is the
reported USD subtotal with a missing-price count, or null when wholly unavailable. The retry count
observes the application's shorter identification retry. Transport retries remain off.

Each new report stores the SHA-256 of `scenarios.json`, rubric version 2 and the application Git
HEAD when available. HEAD does not identify uncommitted changes. Reports use exclusive creation.
Earlier reports retain their original rubric and should be compared by scenario and turn.

| Status | Meaning |
|---|---|
| PASS | All applicable checks succeeded. |
| FAIL | A functional expectation failed. Per-turn checks distinguish extraction, hypotheses, state, retrieval and ranking. |
| ERROR | Provider, model invocation or execution failure. |
| INCONCLUSIVE | A fixture limitation or insufficient evidence prevents judgment. Pytest represents these as skips. |
| SKIPPED | Budget stop or unexecuted case. |

Pass rates use PASS and FAIL only. A fixture gap cannot cancel an independent violation.
The `fixture` check marks insufficient synthetic evidence. The `inconclusive` check marks cases
requiring human review, such as a prose-only list of issuers. Inspect the returned pages, cached
IDs, active facts and shown cards before attributing a failure to a model or the application.
An empty synthetic page alone cannot establish whether the real catalog would have had a match.

## Changes to expectations in rubric 2

| Cases | Change and reason |
|---|---|
| A01 | Score the Zimbabwe hypothesis separately. Record whether magnitude reached identification in structured fields or in the original description. Absence of a dedicated field does not imply the clue was lost. Invented numeric facts still fail. |
| A05, A07, B01, B04, B05, B07 | Internal candidates and empty result lists could satisfy checks without useful output. Require relevant visible records or useful clarification and flag insufficient page coverage. |
| C01, C02, C04 | Recognize ruble and rouble variants. Currency and issuer accuracy matter independently of routing. An informative C01 currency answer can stand alone. An internal currency plan alone cannot. |
| D03, D06 | Normalize place whitespace and accept relevant country examples or clarification. A scoped overview need not hedge as though it identified an individual note. Wrong issuers and unsupported certainty still fail. |
| F01–F03, F05–F07, F09–F10 | A genuine scope question is an intermediate turn. Check request counts, constraints and unsupported claims immediately, then score retrieval, scope and refinement after the answer. Already answered requests and unrelated questions get no continuation. |
| F01–F10 | A mode label alone cannot establish quality. Check content, exclusions, bounded presentation and diversity. F08 requires both currency periods in the response. F10 accepts issuers beyond the synthetic set for review without treating them as false. |
| F05, F06, F10 | Compare diversity against available evidence. Different note IDs can depict the same scientist. A page with only one category cannot test the ranker's choice between categories. |
| G03–G06, G08 | Judge rejection by the pause and request for new evidence, thematic refinement by active constraints, Japanese overview by content and Hungary by issuer evidence. An absent Fuji, steam or Gate fixture cannot demonstrate bad ordering. When supplied, relevant records must still rank correctly. Corrections, uncertainty and preferences remain required. |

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
  rejected list available. A repeated card is accepted only with new Fuji evidence. These are risks from
  code inspection, not observed live results.
* Offline control E07 exposed a production defect in `app/domain/denomination.py`. The year check calls
  `int("0.25")` and raises ValueError for `0.25 dinar`. The equivalent `1/4 dinar` parses correctly.
  The scorer reports the former as an application normalization failure and never substitutes its own parser.

## Offline validation

In the test image, with the project mounted at /app, networking disabled and no credentials, run
`python -m tests.live.extended.validate`. This checks the dataset, fixture IDs, scoring controls,
real ranking and filtering with fixed Fuji, Gate, steam and bird-exclusion evidence,
temporary JSON round trip, default discovery and all group selectors. All pytest subprocesses use
`--collect-only`. It does not open the live budget file or create a live report.
