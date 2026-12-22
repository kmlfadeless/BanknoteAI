# Prompt versions

The system prompts live in versioned files, `app/prompts/v<version>.yaml`. `app/agent/prompts.py` loads one of them,
and the code uses its texts as attributes (`prompts.QA_SYSTEM`).

| | |
|---|---|
| Select a version | `PROMPT_VERSION=1.0.0`; empty or unset: `DEFAULT_VERSION` in `app/agent/prompts.py` |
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
  those the code fills in (`PLACEHOLDERS` in `app/agent/prompts.py`). Prompts without placeholders may not contain
  braces.

## Add a version

1. Copy the newest file, for example to `app/prompts/v1.1.0.yaml`, and change `version` and the texts. Never edit a
   released version: logs and reports refer to it. For 1.0.0 a test enforces this.
2. See what changed; the paragraphs are long lines, so compare words:
   `git diff --no-index --word-diff app/prompts/v1.0.0.yaml app/prompts/v1.1.0.yaml`
3. `make test` checks every file in the folder. Compare the versions (below).
4. Try it with `PROMPT_VERSION=1.1.0`. To make it the default, change `DEFAULT_VERSION`; to go back, change it back or
   set `PROMPT_VERSION`.

A new prompt or placeholder needs code as well: the names in `PLACEHOLDERS` hold for all versions in the folder, so the
older files must get it too, or be removed.

**Production:** the deploy workflow does not pass `PROMPT_VERSION`, so production uses `DEFAULT_VERSION`. Setting it
there needs the name in `.github/workflows/deploy.yml` and in the server's list of accepted variables (infrastructure
repository).

## Compare versions

The extended live scenarios are the same for every version (`tests/live/extended/scenarios.json`). **The runs cost
money** and count against the live test budget; the comparison itself is offline.

```bash
PROMPT_VERSION=1.0.0 make test-llm-extended GROUP=visual
PROMPT_VERSION=1.1.0 make test-llm-extended GROUP=visual
make compare-prompts REPORTS="tests/live/extended/reports/<first>.json tests/live/extended/reports/<second>.json"
```

The comparison shows pass counts, model calls, tokens and cost per version, and the scenarios with different results.
It counts only scenarios with identical input that every version attempted, and refuses reports of different models or
rubrics. Answers vary between runs of one version: give several reports per version before drawing a conclusion.
No comparison has been made yet; 1.0.0 is the only version.

## Proof that 1.0.0 changed nothing

`tests/test_prompt_inputs.py` compares the SHA-256 of every prompt and of every message at each model call site with
values recorded on the commit before the move to YAML (`tests/fixtures/prompt_inputs_v1.0.0.json`).
