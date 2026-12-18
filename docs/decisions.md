# Decision records

**D1. The graph keeps control; the model chooses inside it.**
LangGraph decides the phases (clarify, search, present, questions). Within the search step, the model picks tools
dynamically through `bind_tools`. The server decides what may run: the registry permission check, the turn budget
and one catalog lookup per turn.
*Why:* catalog quota and data terms must hold whatever the model does.

**D2. One automatic catalog search per turn.**
More searches happen only by an explicit choice (**One more search**). Details and figures run on their own
buttons and are reused.
*Why:* the Numista quota is small (2000 a month). A double click or a retry must not spend it.

**D3. Evidence, not the model's order, ranks results.**
`app/domain/ranking.py` scores evidence codes: value, years, place, catalog number, description. Results get an
outcome (strong, tentative, ambiguous, weak, empty).
*Why:* the order is explainable and testable. A number the customer typed is not evidence; the record must carry
it.

**D4. Our own reference data for RAG, in JSON.**
Countries, aliases and issuer notes are validated JSON with sources, retrieved by hybrid local search.
*Why:* it is safe to send to models (unlike catalog content), multilingual, and needs no vector database or GPU.

**D5. Catalog content stays in memory.**
See [operations.md](operations.md).
*Why:* Numista's terms.

**D6. Tools are switchable per user, and plugins come from one package.**
*Why:* the course asks for a tool UI and plugins. Limiting plugins to `app.plugins.*` keeps loading safe.

**D7. Photo recognition is prepared but off.**
The interfaces and observation merging are ready. The analyzer is disabled.
*Why:* there is no budget yet for vision calls, and the consent and storage rules must be decided first.

**D8. Pictures load lazily.**
The list is published first. Commons pictures follow when the page asks, once per list, and stale requests are
refused.
*Why:* the reply comes faster, and picture lookups never block or spend the turn's catalog budget.

**D9. Models come from an allowlist with role defaults.**
Customers choose from configured models only. Roles fall back when a capability is missing.
*Why:* the course asks for model choice, but developer settings stay separate from the user experience.

**D10. The test suite runs offline by default.**
*Why:* no keys, no paid calls and no live catalog requests during development.
