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
| `make test-llm-extended GROUP=discovery` | 10 | 10–40 |
| `make test-llm-extended GROUP=dialogue` | 8 | 26–104 |
| All | 56 | 85–250 |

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
graph, search model, QA agent and in-memory stores. Only the kind button is selected. There are no
invented scope answers, era hints or extra follow-ups. A dialogue is one uninterrupted thread.

## Reading the results

The terminal summary and local `reports/<UTC timestamp>.json` include one row per selected case.
The report separates extraction, active facts, hypothesis attributes, effective constraints, questions,
shown IDs in order, and structured evidence from the assistant's reply. No provider payloads or chat
transcripts are saved. Numbers are per-scenario deltas from the existing request budget. Cost is the
reported USD subtotal with a missing-price count, or null when wholly unavailable. The retry count
observes the application's shorter identification retry. Transport retries remain off.

PASS and FAIL are judged cases. Rates divide passes by judged cases, with ERROR and SKIPPED shown
separately. Provider failures, unsupported fixture-only judgments and execution errors do not count as
model failures. Budget-interrupted and unstarted cases are SKIPPED. The existing budget exit behavior
applies. A failed check is evidence for review, not proof of root cause. Compare extracted fields with
merged facts, then hypotheses with the displayed records to distinguish model, state and search problems.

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
  the rubric before assigning a defect. Discovery expects useful examples on the supplied turn. A scope-only
  clarification can therefore fail the discovery goal even if it is intentional dialogue policy.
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
temporary JSON round trip, default discovery and all group selectors. All pytest subprocesses use
`--collect-only`. It does not open the live budget file or create a live report.
