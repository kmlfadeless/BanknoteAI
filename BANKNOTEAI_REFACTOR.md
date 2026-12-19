# BanknoteAI · autonomous implementation brief for Claude Code

Work in my existing BanknoteAI repository. Implement this refactor now, in reviewable stages, in one autonomous session. Read the entire brief first. This is an implementation request. A plan alone is insufficient. Preserve working functionality and improve it incrementally. Make routine decisions yourself, document assumptions, and continue through all feasible stages without waiting for me between them. I may be asleep.

## 0. Read this before running anything

**Numista is scarce. My free allowance is 2,000 requests per month. About 300 were already used when I wrote this, leaving roughly 1,700 before other activity. The remainder is for real users.**

### Development rules for this entire assignment

- Aim for **zero live Numista requests**. Use existing code, synthetic payloads, fakes, official public documentation and offline tests first. No minimum number of live calls. Zero is a fully successful outcome.
- I allow at most **5 live Numista HTTP attempts total** for the entire assignment, including investigation, implementation, manual checks, subprocesses, retries, restarts and resumed sessions combined. This limit is independent of the application's runtime budgets. It never resets on a commit, phase, day, process, context compaction or resume. Never spend the balance just because it exists.
- Only use a live call if a specific material API ambiguity cannot be resolved offline. Use a single explicitly invoked, isolated, read-only probe through a guarded transport. Never give the live key to an agent loop, test suite, app server, browser, generic CLI or CI job. No bulk queries, sweeps, crawling, image downloading, live benchmarks or background traffic. No automatic retries or redirects. Count every attempt, including metadata, failures, timeouts, redirects if followed and subrequests. Stop live probing on any error or rate-limit signal. Continue offline.
- Before any live attempt, reserve one slot in a durable local ledger outside tracked source. Record its sequence number, generic endpoint family and reason in REFACTORING_PROGRESS.md before sending, then record only a sanitized outcome. Use a single writer. Treat an interrupted or uncertain attempt as spent. Reconcile with earlier progress on resume. If prior usage is uncertain, credentials are unavailable or the guard cannot enforce the limit, use zero further live calls. Never print keys, capture real responses in fixtures or persist catalog content. Never ask me for a key to finish this work.
- Before the very first baseline run, inspect launchers and tests for live paths. The real repository has a .env. The archive used for review intentionally omitted it. Do not edit, print, commit or copy .env. The Makefile includes .env and Compose may inject it. Do not blindly run make test. Use isolated test settings, dummy credentials, no tracing, no real external API access, no production database. Guard against accidental .env loading. Block outbound HTTP in tests except explicitly isolated local test services. Keep package installation separate from test execution.
- No paid LLM calls during development. Use a scripted/fake tool-calling model. Do not upload chat data, code, images or traces to third-party services. No production deployment, push, merge, PR, destructive schema operation or alteration of real user data. Do not bypass permission controls. If a capability is unavailable, complete independent work and report the limitation.

### Worktree and continuity

1. Read repository instructions, 135.md in full, docs/agent-graph.md, current code, config examples, tests and Git status. The working tree may be newer than the review. Verify findings against the actual code. Do not change the course requirements.
2. Start from the current intended source branch and HEAD, which may already be feature/chat-agent. Do not assume main contains the current work. Record branch and baseline SHA. Create a local refactor branch, e.g. refactor/agentic-search. Resume the same branch if already working on this assignment. Preserve unrelated work, staged files and untracked files. Do not reset, clean, stash or commit my existing changes. If necessary use an isolated worktree for committed code and document any missing uncommitted inputs. Keep the brief available across context changes.
3. Create REFACTORING_PROGRESS.md with stage checklist, baseline, decisions, live-call ledger summary, offline checks, limitations and next action. Update after every stage and before context compaction. Read this brief, progress, Git log and diff after a resume. Keep personal quota data and operational notes local, outside public documentation and commits. Exclude local instructions and progress from Docker images.
4. Work in small coherent commits, explicitly staging only your own reviewed changes. Keep the application runnable at stage boundaries. If local commits are blocked, leave cleanly separated changes and continue. Do not create a commit just to tick a box. Never disable checks to obtain a green build.
5. Prioritize correctness, data separation, quota controls, a genuine search agent and usable retrieval over optional polish. If constrained, finish the highest priorities, leave a runnable branch, and report precisely what remains. Do not declare a stub complete except for the deliberately disabled photo feature.

## 1. Product and target architecture

BanknoteAI helps collectors and ordinary users identify banknotes and coins, refine a search, explore a currency and ask follow-up questions. It is also my Turing College Sprint 3 portfolio project. Keep the existing Flask UI, authentication, PostgreSQL, LangGraph checkpointing, LangChain, OpenRouter compatibility, Numista, Wikimedia Commons, in-memory demo mode and Docker workflow. Preserve current English dialogue, buttons, period choices, Found list, selection, rejection, chat ownership, developer diagnostics, attribution, details and printing figures. Support inscriptions in any script. Keep the main user experience simple.

Use a hybrid architecture. LangGraph controls dialogue state, legal transitions, permissions, hard budgets, confirmation and final presentation. A model with bound function tools chooses meaningful search actions, uses tool observations, changes strategy when justified, asks targeted clarifying questions and terminates. Typed application services execute searches and domain rules. External adapters isolate HTTP and provider-specific mappings. Keep deterministic actions such as a button click, ownership checks, validation, budget accounting, persistence, rendering and arithmetic outside model control.

A decorator plus a hard-coded Python invocation is insufficient evidence of agentic behavior. The search model must actually see a dynamically filtered tool list and select actions. Do not turn every helper into a tool. Avoid multi-agent complexity, an extra autonomous model call for every local operation or one giant all-purpose tool that hides the entire fixed workflow.

Suggested organization, adapting names to the existing repository where sensible:

- app/agent for a small graph builder, typed state, routing, focused nodes, prompts, tool registry and middleware.
- app/domain for criteria, evidence, period rules, comparison and ranking without Flask, LangChain or HTTP dependencies.
- app/services for search planning, catalog orchestration, budgets, dialogue application logic and result selection.
- app/knowledge and data/ for validated independent reference data, index building and retrieval.
- app/integrations for Numista transport, mapping and issuer resolution, Wikimedia and LLM adapters.
- Storage and web modules for repositories, short-term catalog data, rendering and routes.

Do not create empty packages, unnecessary abstractions or a second parallel application. Preserve compatibility imports where useful. Prefer a single composition root, explicit dependency injection, typed protocols and small independently usable services. Keep changes proportionate to a portfolio app running on a small VPS.

## 2. Establish the data boundary and request accounting first

Maintain the project's conservative Numista data policy. This is an engineering constraint. Do not broaden permissions based on assumptions about licensing.

- Keep raw catalog items, titles, descriptions, issuer lists, images, URLs to catalog images, issue data and other provider content in isolated short-lived process memory only. Allow only the existing public N# identifier and canonical item link as catalog references in saved user results. Persist independently authored content, user inputs and our own hypotheses separately with provenance. Do not copy catalog data into the local RAG corpus, embeddings, fixtures, logs, prompts, model messages, tool artifacts, checkpoints, analytics or LangSmith. Never send provider content to any LLM, including a local one.
- Compute comparison and validation locally. Keep catalog-derived evidence and scores internal and transient. Audit current ResultRef, additional_kwargs, last_search, picture_search, developer logs, result tables and exception paths. Avoid reconstructing catalog content through debug information. Preserve compatibility with previously stored references without rewriting the existing database destructively.
- Define a strict allowlisted agent-facing DTO. A catalog action can return an opaque, chat-scoped handle and coarse application control state such as ready, clarify, unresolved, budget_exhausted or unavailable. Prefer deterministic local routing for anything that could reveal restricted information. Do not send raw responses, candidate records, extracted catalog facts or arbitrary exception strings to the model. Bind handles to authenticated owner, chat, result revision and expiry. Reject stale or cross-chat handles. Render permitted catalog details locally with attribution only at the UI boundary.
- Keep catalog I/O outside traced content. Audit arguments as well as outputs, callbacks, exception chains, nested tool calls and telemetry. A ToolMessage, artifact or hidden state field is not a privacy boundary. Disable or redact sensitive traces before export. Verify with synthetic sentinel strings. Keep user-owned uploads and secrets out of traces too.

### Runtime Numista policy for the shipped app

The 5-attempt development rule is separate. Do not implement a five-request monthly production cap. Preserve the existing efficient strategy and improve it. Never hard-code this month's 300 used as a recurring offset.

- Centralize all API access behind a metered transport. Reserve capacity atomically **before** each outbound attempt. Count actual HTTP attempts, including /issuers, /object_types, /types, type details, /issues, variant fallbacks, failures and timeouts. Disable hidden retries and redirects or meter each separately. Track image-host calls separately and bound them. Do not equate tool calls, trace entries or successful responses with HTTP usage.
- Aim for **0 API calls** for ordinary conversation, selection, clarification, local knowledge, cached results and repeated identical actions. For an ordinary well-specified search with warm metadata, target **1 /types request**. Default to one automatic catalog search request per user turn, shared by all tools, plans, branches and fallbacks. A currency overview also gets one page. No automatic detail requests, issue requests or speculative parallel searches. At most two extra cold metadata calls, one per necessary uncached list, counted against the global allowance. Skip unnecessary metadata loads. No prewarming on startup.
- If the first query is insufficient, reuse the page, reason locally, ask a useful clarification or offer an explicit, clearly labelled action to spend one more request. No automatic second query, per-candidate lookup, base-number retry, second country, pagination or broad fallback beyond the budget. A deliberate follow-up action gets at most one new lookup. Prevent the model from manufacturing new user turns or confirmations. Give a clear partial-results message when appropriate.
- Group plausible candidates by issuer and compatible years. Choose the most informative single request. Prefer direct lookup for a user-supplied catalog number with reliable issuer context. Treat model-suggested numbers as hypotheses. Retain the grouped country/year strategy where it covers multiple candidates economically. Deduplicate equivalent calls and coalesce concurrent identical requests. Reuse permitted results within the active chat only. Do not create a persistent catalog cache. Preserve short-lived shared metadata caching within existing project policy.
- More details costs at most one on-demand detail request per uncached item. Printing figures costs at most one separate on-demand issues request. Never fetch figures just because a card opens. Handle rapid double clicks, repeated opens, unavailable data, known-empty results, and short-term memory expiry. Distinguish summary, full details and figures states explicitly. Never overwrite richer cached data with a summary or make a transient failure look like a confirmed empty result.
- Add configurable shared monthly quota, reserve, per-user limits and per-turn budgets. Use durable atomic aggregate counters for real deployments, with no catalog content. Protect against concurrency, restarts and shared keys. Support configuring an initial offset for a specific usage period, or a remaining allowance, without editing my .env. Document reset semantics, external usage reconciliation and how to initialize conservatively. Do not claim to know the provider's exact balance. Fail closed for real catalog traffic when accounting cannot safely authorize it. Keep local-only mode usable. Stop on 429, avoid retry storms and surface an actionable message.
- Add separate limits for model calls, tool calls, elapsed time and Wikimedia activity. Share a turn budget across analysis, planning, identification, QA, retries and enrichment. Make limits configurable. Avoid extra model round trips for obvious cases. Show counters and timing without exposing personal data or API secrets.

## 3. Correct the search and ranking defects

Verify these review findings against current code. Fix the underlying behavior even if paths have changed.

1. In app/agent/numista.py, find_by_number currently risks assigning the requested Pick/KM number to each hit. In compare.py a matching base number can then earn the full threshold. Separate requested number, actual query, returned number and independently verified number. Never promote a query parameter into a fact or score it as independent evidence. A lookup for P-222 cannot verify P-222a. Preserve suffixes, decimals and relevant prefixes. Display only verified catalog numbers as such. Keep unknown values unknown.
2. In graph.py compare_results sorts by model candidate index before evidence. Rank primarily by independent evidence against the user's criteria. Treat LLM order as a small prior or tie-breaker. Distinguish missing evidence from contradiction. Handle explicit exclusions, denomination conflicts, year uncertainty, country ambiguity, currencies and catalog variants. Avoid double counting correlated signals. Keep typed evidence codes separate from user-facing text. Replace string matching on comparison.reasons in lookup.py. Keep weights explainable and configurable. Do not invent calibrated probabilities.
3. In numista.py _from_search_hit uses the title for denomination and blank descriptions for sides. Model partial summaries separately from full records. Use conservative denomination parsing, including fractions, grouped numbers, multipliers and years in titles. Never claim a visual or side match without data. Re-evaluate the selected item's local evidence after an explicit detail fetch without silently reshuffling a numbered list. Do not spend extra API calls for automatic reranking.
4. In lookup.py, a weak hit must not automatically count as a successful identification. Distinguish strong, tentative, ambiguous, empty, incomplete and unavailable outcomes. Use ambiguity and contradictions to decide when to ask a question. Remove rejected candidates before judging success. Respect the shared request budget even when changing strategy.
5. Pass the actual historical search period and currency into issuer resolution. Rank multiple issuers locally, including plausible predecessors and successors. Avoid silently selecting the first code. Account for historical gaps and overlapping periods. Region-only search must acknowledge incomplete page coverage. Do not claim a full page proves there are more results. Use reliable pagination metadata when available.
6. In overview.py remove the fallback that returns every item if no currency matches. Return unresolved or partial, consult the independent knowledge base, then request clarification if necessary. Avoid prompting the model to enumerate every issue year of an entire currency merely to name a few items. Do not promise a complete collection for a single page.
7. Preserve provenance in Found and QA. A stored LLM hypothesis must not become a verified identification through naming, saving, reloading or selecting. Keep selection distinct from verification. Do not invent names to fill empty cards.

## 4. Build a small independent multilingual knowledge base

Retain the useful data already in countries.py. The reviewed snapshot had 282 entries and roughly 983 distinct raw aliases. Verify the current version and preserve coverage. Extract the inline table into validated JSON or YAML with stable internal IDs, names, aliases, regions, historical periods, relations and statuses. Separate countries, issuing authorities, currencies and historical notes. Support many-to-many relationships. Preserve fantasy and souvenir status. Never equate the existence of a country with the issuance period of every note.

- Validate schemas, unique IDs, dangling references, chronological consistency, normalization collisions and ambiguous aliases. Resolve the duplicate Manchukuo attribution in the current data. Support legitimate ambiguity explicitly. No silent first-wins mapping.
- Represent observed text, normalized values, source, certainty, polarity and role. Distinguish place of purchase from place of issue, named alternatives, excluded countries, comparisons and actual inscriptions. Keep conflicting evidence so a follow-up can correct earlier input. Replace stale time bounds on correction. Keep English replies while accepting Cyrillic, Arabic, Chinese and other inscriptions, including standalone snippets. Do not reject them through looks_english before analysis.
- Implement a layered retriever. Use normalized exact aliases first, careful fuzzy matching for typos, lexical retrieval such as BM25 and a compact multilingual local embedding backend for semantic queries. Use structured time and issuer filters plus transparent rank fusion. Avoid fuzzy matching tiny abbreviations blindly. Exact unambiguous matches should not require an embedding or LLM call just to be looked up.
- Implement real lexical and vector paths. Prefer a small multilingual model such as multilingual-e5-small with its proper query/document formatting and a compact local index. Use an existing suitable dependency where possible. No separate vector service needed. Provide an explicit offline index build command, model/version and source hash, reproducible configuration, lazy loading, memory-aware CPU defaults and graceful lexical fallback if weights are unavailable. No runtime model downloads on a web request. If weights cannot be obtained, exercise the interface with deterministic fakes, report this limitation and document how to enable the real backend.
- Seed useful, independently sourced sample content for Ukrainian currencies, Soviet and post-Soviet issuers, German historical issuers, Zimbabwe and ambiguous inscriptions such as Banco Nacional. Check provenance and reuse rights. Keep a source reference per newly researched record. Mark legacy unverified entries honestly. Do not invent facts or citations. No Numista-derived knowledge, no bulk scraping.
- Return top candidates with evidence, temporal compatibility, provenance and uncertainty. Give the agent a real retrieval tool. It may skip retrieval for obvious cases, reformulate an ambiguous query, request more evidence or answer from retrieved independent knowledge. Demonstrate a case where retrieval changes the next action. Bound repeated retrieval and stop identical loops.

## 5. Implement genuine tool use, dynamic plugins and dialogue state

Inspect app/agent/tools.py, qa_agent.py, middleware.py, graph.py and llm.py. The reviewed version exposed only get_identification to QA while injecting the same facts in the system prompt. The main search was hard-coded. Fix both.

Provide meaningful typed tools covering the following capabilities. Combine overlapping operations if it improves the design, while retaining at least five independently useful, user-configurable function tools.

| Candidate tool | Responsibility |
|---|---|
| resolve_country | Local geographic candidates, aliases and context |
| resolve_period | Normalize approximate dates and historical expressions |
| search_issuer_knowledge | Retrieve relevant independent historical evidence |
| resolve_currency | Identify currency, forms, periods and issuers |
| search_catalog | Execute one guarded search plan with a safe outcome |
| search_by_catalog_number | Direct Pick/KM lookup under the same shared budget |
| browse_currency | Bounded overview with honest coverage |
| get_identification | Load our own hypothesis for an authorized displayed item |
| compare_identifications | Compare independent hypotheses and missing evidence |
| find_pictures | Find attributed Commons images using only permitted inputs |

- Use actual LangChain model tool binding or create_agent with LangGraph orchestration. Show that tool choice depends on the conversation and the model receives observations. Preserve structured output for extraction where useful. Avoid mandatory redundant model calls. Allow deterministic fast paths for UI events and unambiguous operations. An external tool must execute a real adapter in production and a fake in offline checks.
- Define a typed registry with stable names, descriptions, input/output schemas, availability, enabled state, permitted phases, dependencies, cost class and user-configurability. Allow installing a trusted Python plugin by registration without editing graph routing. Provide a small example and instructions. No runtime upload, import or execution of arbitrary user code.
- Add a simple Search settings UI with per-user persisted toggles for at least five actual optional tools. Changes affect the next turn. Dynamically filter the bound tool list and enforce permissions again at execution. Disable dependent tools consistently. If Numista is off, all catalog routes and card requests must respect that setting. If a capability is disabled, do not call it indirectly through another service. Offer a useful clearly labelled local-only mode. Prevent disabling safety controls.
- Supply runtime owner, chat, revision and budgets from authenticated server context. Never trust model-supplied identity, arbitrary endpoints, credential values or raw SQL. Validate selected item membership. Keep the system prompt compact. QA gets a short item index, then retrieves its own permitted facts on demand. Preserve unresolved follow-up questions across turns. Distinguish model knowledge from verified information and direct exact catalog questions to the relevant UI.
- Separate current draft results from the last published numbered list. Bind card actions to result revision and item ID. A failed refinement or clarification must not make an old button target a new item. Prevent duplicate writes on retries. Keep checkpoints and chat/result projections consistent. Preserve existing chats via explicit versioning or compatible migration.
- Keep the main graph readable. Move search, ranking, issuer resolution and presentation out of the builder. Use typed state with an explicit serialization boundary. Remove obsolete paths only after checking saved-state compatibility. Add clear failure outcomes for timeouts, structured-output errors, provider unavailability, budget exhaustion and genuine no-match results. Do not silently convert failures to empty successes.

## 6. Prepare image input now, keep recognition disabled

Build the interfaces, evidence flow, dependency injection, feature switches and disabled implementation. This stage intentionally stops short of real image processing. Keep existing Wikimedia result illustrations separate from user photo identification.

- Support future description, photo and combined input, one or two images, unknown sides, front/back correction, OCR text, candidate countries, denomination, currency, dates, colors, visual features, uncertainty and provenance. Design typed ImageInput, ImageAnalysisResult, ImageAnalyzer and optional OCR interfaces. Use ephemeral opaque references. Never put bytes or base64 into graph state, PostgreSQL, telemetry or prompts by default.
- Unify text, image, OCR, local rules, knowledge and model evidence into the same search criteria. Preserve conflicting observations. A disagreement such as 1998 versus 1993 should trigger clarification where relevant.
- Provide DisabledImageAnalyzer and explicit unavailable outcomes. ENABLE_IMAGE_RECOGNITION and ENABLE_OCR default false in example configuration. Register future capabilities but exclude unavailable tools from the model. Keep the photo button disabled or labelled Coming soon. Reject direct submissions while unavailable. No real uploads, paid vision calls, fake predictions or unnecessary image-model dependencies. Document future size, type and pixel limits, temporary storage, retention, privacy and separate vision budget. Use a synthetic fake to demonstrate the evidence path offline.

## 7. Improve UI responsiveness, storage and observability

- Publish the core result list before optional Commons enrichment. Use bounded background work or lazy UI requests compatible with the current Flask deployment. Deduplicate work, bound image bytes while streaming, handle cancellation and ignore stale results. Use verified, unverified and rejected image states. If a comparison cannot run, never silently replace a catalog picture with an unverified illustration. Preserve credits and licensing. No additional Numista API calls for illustration matching.
- Keep the single-worker deployment until process-local constraints are resolved. Add reliable scheduled expiration of transient data and cleanup on chat deletion. Bound memory, locks and task queues. Avoid keeping data alive merely through background polling. Do not introduce a persistent catalog cache. Keep working with a read-only container filesystem and explicit writable temporary locations.
- Capture actual usage for every LLM role and tool, including retries, request duration, local retrieval, actual Numista calls by endpoint family, cache hits and Wikimedia requests. Provide user-facing per-turn and per-chat token and cost summaries plus restricted developer diagnostics. Use provider-reported cost or a versioned price table. Mark estimates, unknown costs and incomplete usage honestly. Keep currencies and units explicit. Do not expose keys or other users' data.
- Support at least two configurable allowlisted model choices via OpenRouter and role defaults for analysis, search and QA. Validate capability support and constraints. Add a user selector, clear active setting and safe fallback handling without bypassing budgets or data policy. Keep advanced provider and prompt controls developer-only. Add concise interactive help explaining example searches, uncertainty, source attribution and tool settings.
- Preserve authentication, user isolation, existing safeguards and appropriate per-user throttling. Do not expose developer logs to ordinary users. Treat model output and retrieved text as untrusted display data.

## 8. Execution order and acceptance checks

Use this order unless actual dependencies require a documented adjustment. Check existing behavior before moving files. Pair each implementation stage with focused offline regression checks. A later project phase will cover comprehensive AI evaluation, benchmark datasets, Ragas or DeepEval and further test design. Do not expand this assignment into that separate project.

| Stage | Deliverable and exit condition |
|---|---|
| 0 | Baseline, safe offline harness, local branch and progress file. Confirm zero network use by default. |
| 1 | Typed domain boundaries, provenance, enforceable Numista guard and safe DTOs. No unmetered API paths. |
| 2 | Correct ranking, search plans, historical resolution, cache and lazy details. One warm search budget demonstrated. |
| 3 | Validated reference data and working hybrid retriever with offline fallback. |
| 4 | Tool registry, real agent execution, revised graph, QA and persisted user controls. |
| 5 | Disabled photo pipeline, safe evidence merge and illustration improvements. |
| 6 | Usage reporting, model choices, help, memory lifecycle and resilience. |
| 7 | Offline integration checks, compatibility review, documentation and final audit. |

Use the existing test suite and extend the fakes in tests/conftest.py as needed. Run targeted checks after each stage and the complete isolated suite at the end. Use disposable storage for DB checks. Keep old assertions where behavior should survive. Explain deliberate changes. Do not weaken tests, delete meaningful coverage, skip failures silently or present mocked results as live validation.

Demonstrate the following through automated offline checks or reproducible local examples with synthetic data:

- A simple Ukrainian 100 hryvnias 2014 query uses at most one warm catalog search. Several Zimbabwe candidates share one page. Opening a card twice costs one simulated detail request. Figures require a separate explicit action and are reused.
- An empty page, weak hit, rejected item, full page, missing metadata, timeout, 429, concurrent double click and repeated tool call cannot trigger uncontrolled retries. A cold search counts metadata separately. A quota-exhausted session remains usable locally.
- A P-222 query cannot verify P-222a. A stronger independent match can outrank the first LLM suggestion. Missing side descriptions do not count as visual matches. A currency mismatch cannot produce an unrelated collection.
- “I bought it in Germany, but it is Austrian”, “not Russian, probably Ukrainian”, “Manchukuo”, “СССР”, “Національний банк України”, “Ukrane” and “German note from 1923” exercise context, aliases, exclusions, non-Latin inscriptions, typos and historical ranking. Ambiguous Banco Nacional triggers an informative clarification before a paid lookup when evidence is insufficient.
- A scripted tool-calling model chooses different sequences for simple and ambiguous cases. A follow-up retrieves permitted item data through a tool. A disabled tool is absent and cannot be invoked by name or indirectly. Verify plugin registration and user isolation. No infinite loops.
- Synthetic restricted catalog sentinel strings never reach LLM payloads, durable stores, logs, traces or tool observations. They may appear only in authorized transient memory and the intended attributed UI. Stale list actions and cross-chat references fail safely. Existing chat and Found behavior survives.
- Text-only search remains operational with photo flags off. No unavailable vision tool is offered. Mocked image evidence enters the same criteria path without persisting image content.

## 9. Documentation and final handoff

Update README, docs/agent-graph.md and any outdated diagram or link. Document architecture, setup, legal/data assumptions requiring owner verification, request accounting, settings, offline demo, knowledge source provenance, index building, disabled vision extension points and operational limitations. Keep comments accurate about execution order. Include brief decision records for hybrid orchestration, safe catalog tools, retrieval design, ranking, quota policy and process-local memory.

Map actual implementation evidence to 135.md. Cover the mandatory purpose, usefulness, target users, interactions, UI, error handling, realistic usage, setup, examples and technical decisions. Address optional Medium 1, 2, 3, 4, 6, 7, 8 and Hard 1, 2, 5 where implemented. Medium 6 requires five tools, user toggles and dynamic plugin registration. Hard 1 requires retrieval to inform agent decisions. Distinguish functioning features, offline-verified paths, unverified live integrations, intentionally disabled stubs and missing work. Never claim a grade or completion based only on architecture.

Before finishing, inspect the final diff and Git status, look for accidental secret inclusion without printing values, check for unmetered HTTP paths and compare the result against every section above. Fix issues you find within scope. Leave a concise final report in Ukrainian with:

1. Branch, baseline, local commits and changed architecture.
2. Actual agent-accessible tools, one simple and one ambiguous example sequence, and how to enable or disable plugins.
3. **Exact live Numista attempts used across the assignment out of 5**, reasons and endpoint families, separately from mocked counts. If uncertainty exists, report it honestly. No real payloads.
4. Runtime request limits, cold versus warm costs, remaining setup and how to initialize quota without double counting.
5. Offline checks and outcomes, skipped checks and reasons, compatibility or migration notes.
6. Course mapping, unresolved issues and the next step for the later evaluation phase.

Start now. Execute the work, keep progress recoverable and continue autonomously. If in doubt about external traffic, choose the offline path.
