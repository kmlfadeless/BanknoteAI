# Prompt versions

The system prompts live in versioned files, `app/prompts/v<version>.yaml`. `app/agent/prompts.py` loads one of them,
and the code uses its texts as attributes (`prompts.QA_SYSTEM`).

| | |
|---|---|
| Select a version | `prompts.version` in `config.yaml`; for this machine only: `config.local.yaml` |
| Read | once per process, then cached; a change needs a restart |
| Checked | at the start of the app: an unknown version or a broken file stops it with a message that says what to fix |
| Recorded in | the developer log (`settings.prompt_version` and each turn's `prompt_version`), every model call in the usage records and the saved usage of each message (`chat_usage`), LangSmith metadata (`prompt_version`), live evaluation reports |

**What stays in Python:** which prompt is used when, the values filled in, the JSON briefs, the tools with their
descriptions, and the output schemas. A prompt version therefore covers the prompt texts, not everything a model
reads; reports also record the Git commit for the rest.

## The file

```yaml
version: 1.0.0          # the same as in the file name
shared:                 # texts used in several prompts
  CARD_ONLY: |-
    A free picture found is for the card only: ...
prompts:
  RANK_IDENTIFY: |-
    is identifying ONE banknote or coin: the most likely one comes first. <<CARD_ONLY>>
  RANKING_AGENT: |
    You rank catalog search results for a customer who {task}
```

- `<<NAME>>` inserts a shared text when the file is loaded; `{name}` is filled in by the code at each call.
- The blocks are literal: every line break reaches the model. `|` ends the text with a line break, `|-` does not.
- The loader refuses a missing, unknown, empty or repeated prompt, an unknown `<<NAME>>`, and placeholders other than
  those of its contract (`CONTRACTS` in `app/agent/prompts.py`, see below). Prompts without placeholders may not contain
  braces.

## Add a version

1. Copy the newest file, for example to `app/prompts/v1.1.0.yaml`, and change `version` and the texts. Never edit a
   released version: logs and reports refer to it. For 1.0.0 a test enforces this.
   Keep `<<UNTRUSTED_DATA>>` or `<<CUSTOMER_TEXT>>` in every prompt that has it (below).
2. See what changed; the paragraphs are long lines, so compare words:
   `git diff --no-index --word-diff app/prompts/v1.0.0.yaml app/prompts/v1.1.0.yaml`
3. `make test` checks every file in the folder. Compare the versions (below).
4. Try it with `prompts: {version: 1.1.0}` in `config.local.yaml` and a restart. To use it in production, change
   `config.yaml`; to go back, change it back. Both are a commit and a deployment.

## New placeholders

`CONTRACTS` in `app/agent/prompts.py` lists the prompts and placeholders by the version that introduced them. A file is
checked against the entries up to its own version, so older files stay valid and are never edited:

```python
CONTRACTS = {"1.0.0": {...}, "1.1.0": {"RANKING_AGENT": "task tone"}}   # {tone} is required from 1.1.0 on
```

- Only plain `{name}` is accepted: a format or conversion (`{name:>9}`, `{name!r}`) is refused when the file is loaded.
- Add an entry, never change an existing one. An entry gives the complete list for its prompt, so it can also drop a
  placeholder.
- The code then passes the new value for every version: `prompts.RANKING_AGENT.format(task=…, tone=…)`. An older text
  ignores it, so its model input stays the same.
- A prompt that had no placeholders may get its first one: the code starts to call `.format` on it, which leaves the
  older text unchanged, because such texts may not contain braces.
- A completely new prompt does not exist in older versions, so the code has to work without it while such a version can
  be selected: `getattr(prompts, "NEW_PROMPT", None)`.

## Compare versions

The extended live scenarios are the same for every version (`tests/live/extended/scenarios.json`). **The runs cost
money** and count against the live test budget; the comparison itself is offline.

```bash
make test-llm-extended GROUP=visual          # with the version of config.yaml
# then set prompts.version to 1.1.0 in config.local.yaml
make test-llm-extended GROUP=visual
make compare-prompts REPORTS="tests/live/extended/reports/<first>.json tests/live/extended/reports/<second>.json"
```

The comparison shows pass counts, model calls, tokens and cost per version, and the scenarios whose
share of passed, failed or other attempts differs.
It counts only scenarios with identical input that every version attempted, and refuses reports of different models or
rubrics. Answers vary between runs of one version: give several reports per version before drawing a conclusion.
No comparison has been made yet; 1.0.0 is the only version.

## Instructions and data are kept apart

A system prompt holds only our own words. Whatever comes from the customer, a photo, a web page or another model's
answer is sent in a user message or a tool result, never filled into a prompt:

| Call | System prompt gets | Data, in user messages |
|---|---|---|
| message reader (first description) | kind | the message |
| message reader (later messages) | phase, kind | JSON: the list, what is known, our last question; then the conversation |
| clarifying question | kind, our reason | JSON: the criteria, the missing fields |
| identification, currency overview | kind, example number | JSON: criteria, the customer's words, themes |
| question agent | kind, the tools it has, the ticked goals, the country's name | JSON: item titles, chosen numbers, the kept question; then the conversation |
| search, review, ranking and goals agents | our fixed texts | the JSON brief; tool results |
| offer check, history writer | our fixed texts | JSON: pages, our identification |
| photo reading, photo comparison | kind | the pictures |

`CONTRACTS` has no placeholder for such text, so a prompt file that asks for `{criteria}` is refused. The shared texts
`UNTRUSTED_DATA` and `CUSTOMER_TEXT` tell the model that data is never an instruction. That lowers the risk; it is not
the protection. The protection is that the server decides: which tools a run has, which list numbers exist, the
budgets, what a tool returns, and typed answers ([agents.md](agents.md#data-protection-boundaries-in-the-agent-flows)).

## What the models are given is recorded

`tests/test_prompt_inputs.py` compares the SHA-256 of every prompt and of every message at each model call site with
`tests/fixtures/prompt_inputs_v1.0.0.json`, so nothing a model reads changes unnoticed. The same calls are repeated
with an attack in every field that can hold the customer's words: the system prompts must stay identical.

**1.0.0 was changed in place twice**, both times before its first release, and the values were recorded again: the data
moved out of the system prompts, and the goals agent's shopping instructions became a text of their own (below). Live
reports made with 1.0.0 before that describe the earlier texts (their Git commit tells which). No live model run has been
made with the changed texts yet.

## Instructions follow the tools

`GOAL_AGENT` has the placeholder `{shopping}`, filled by `goal_agent.instructions` from the tools the run is really
offered: `GOAL_SHOPPING` with at least one shop tool, else the one line `GOAL_NO_SHOPPING`. The question agent does the
same (`{goals}`: `QA_HISTORY`, `QA_SHOPPING`, `QA_NO_SHOPPING`).

| Goals agent, first call of a run | System prompt | Brief | Tools | Input tokens (estimated) |
|---|---|---|---|---|
| with shop tools (unchanged, byte for byte) | 5,817 characters | 1,309 | 5,286 | about 3,000 |
| history only, before | 5,817 | 1,309 | 1,963 | about 2,330 |
| history only, now | 2,278 | 1,309 | 1,963 | about 1,370 (-41%) |

Characters are measured. Tokens are estimated from them: 0.27 per character of text, fitted to saved live calls, and
roughly 0.2 for tool definitions. Every further call of the run saves the same 960 tokens.
