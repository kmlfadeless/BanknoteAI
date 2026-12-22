# Prompt versions

The system prompts live in versioned files, `app/prompts/v<version>.yaml`. `app/agent/prompts.py` loads one of them,
and the code uses its texts as attributes (`prompts.QA_SYSTEM`).

| | |
|---|---|
| Select a version | `prompts.version` in `config.yaml`; for this machine only: `config.local.yaml` |
| Read | once per process, then cached; a change needs a restart |
| Checked | at the start of the app: an unknown version or a broken file stops it with a message that says what to fix |
| Recorded in | the developer log (`settings.prompt_version` and each turn's `prompt_version`), LangSmith metadata (`prompt_version`), live evaluation reports |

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

## Proof that 1.0.0 changed nothing

`tests/test_prompt_inputs.py` compares the SHA-256 of every prompt and of every message at each model call site with
values recorded on the commit before the move to YAML (`tests/fixtures/prompt_inputs_v1.0.0.json`).
