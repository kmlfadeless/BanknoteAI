"""What the models are told: the system prompts and the fixed parts of their instructions, from the versioned files
app/prompts/v<version>.yaml. `prompts.version` in config.yaml chooses the version. Callers use a prompt as an attribute
 (`prompts.QA_SYSTEM`) and fill in its {placeholders} themselves.

Small prompts built from data (a tool-calling step's JSON brief) stay next to their caller: `_brief` in
app/agent/search_agent.py, `brief` in app/agent/ranking_agent.py and of the review and goals jobs. The tool and
argument descriptions the models also read are code: app/tools/builtin.py (each @tool's docstring and argument schema)
and app/agent/schemas.py (Field descriptions). English only.

A file is read and checked once, at the start of the app: a missing, incomplete or misspelt version stops it there,
not in the middle of a chat. How to add and compare versions: docs/prompts.md."""

import re
from functools import cache
from pathlib import Path
from string import Formatter
from types import MappingProxyType

import yaml

import config

FOLDER = Path(__file__).resolve().parents[1] / "prompts"

# The prompts the code uses, each with the placeholders it must contain ("" = none, and no braces). Keyed by the
# version that introduced them; an entry holds from its version on, until a later one replaces it, so a version is
# always checked against the contract of its own time and never has to be edited. The code may give a prompt more
# values than its version uses: str.format ignores the others.
# Every value filled in is our own (a kind, a phase, a rule, tool names): what comes from the customer, a photo, the web
# or a model's reading is never a placeholder, it is sent as data in a user message.
CONTRACTS = {"1.0.0": {
    "PHOTO_SYSTEM": "kind", "SAME_NOTE_SYSTEM": "kind",
    "DENOMINATION_RULE": "", "FIRST_DESCRIPTION_SYSTEM": "kind denomination_rule",
    "ANALYZE_SYSTEM": "phase kind denomination_rule",
    "OVERVIEW_SYSTEM": "kind", "OVERVIEW_SHORTER": "",
    "CLARIFY_SYSTEM": "kind reason",
    "REASON_TOO_BROAD": "", "REASON_TOO_MANY": "", "REASON_REJECTED": "",
    "IDENTIFY_SYSTEM": "kind number example", "IDENTIFY_SHORTER": "", "IDENTIFY_THEMATIC": "kind",
    "QA_SYSTEM": "kind goals", "QA_HISTORY": "", "QA_SHOPPING": "tools again", "QA_NO_SHOPPING": "",
    "RANKING_AGENT": "task", "RANK_IDENTIFY": "", "RANK_LOOKUP": "", "RANK_THEMATIC": "",
    "SEARCH_AGENT": "", "REVIEW_AGENT": "", "GOAL_AGENT": "shopping", "GOAL_SHOPPING": "",
    "GOAL_NO_SHOPPING": "", "OFFER_CHECK": "",
    "HISTORY_SYSTEM": "length", "HISTORY_INTRO": "", "HISTORY_DETAIL": "",
}}


class PromptError(ValueError):
    """A prompt version that cannot be used; the message says what to fix."""


def version() -> str:
    """The active prompt version."""
    return config.SETTINGS.prompts.version


def available() -> list[str]:
    return sorted((p.stem[1:] for p in FOLDER.glob("v*.yaml")), key=_order)


def _order(number: str) -> tuple[int, ...]:
    return tuple(map(int, number.split(".")))


def contract(number: str) -> dict[str, str]:
    """The prompts a version must have, with their placeholders: every entry of CONTRACTS up to that version."""
    names: dict[str, str] = {}
    for since in sorted(CONTRACTS, key=_order):
        if _order(since) <= _order(number):
            names |= CONTRACTS[since]
    return names


@cache
def load(number: str) -> MappingProxyType:
    """The checked texts of one version, by name: the prompts and the shared texts."""
    path = FOLDER / f"v{number}.yaml"
    if not re.fullmatch(r"\d+\.\d+\.\d+", number) or not path.is_file():
        raise PromptError(f"unknown prompt version {number!r}; available: {', '.join(available())}")
    try:
        return MappingProxyType(_texts(config.read_yaml(path), number))
    except (PromptError, yaml.YAMLError) as error:
        raise PromptError(f"{path.name}: {error}") from None


def _texts(data, number: str) -> dict[str, str]:
    if not isinstance(data, dict) or set(data) != {"version", "shared", "prompts"}:
        raise PromptError("expected exactly version, shared and prompts")
    if data["version"] != number:
        raise PromptError(f"version is {data['version']!r}, not the file name's {number}")
    shared, found = data["shared"] or {}, data["prompts"] or {}
    expected = contract(number)
    for name, text in [*shared.items(), *found.items()]:
        if not isinstance(text, str) or not text.strip():
            raise PromptError(f"{name} has no text")
    if wrong := (set(found) ^ set(expected)) | (set(found) & set(shared)):
        raise PromptError(f"missing, unknown or also a shared text: {', '.join(sorted(wrong))}")

    def insert(match: re.Match) -> str:
        if match[1] not in shared:
            raise PromptError(f"unknown shared text {match[0]}")
        return shared[match[1]]

    prompts = {name: re.sub(r"<<(\w+)>>", insert, text) for name, text in found.items()}
    for name, text in prompts.items():
        _check_placeholders(name, text, set(expected[name].split()))
    return shared | prompts


def _check_placeholders(name: str, text: str, expected: set[str]) -> None:
    if not expected:
        if "{" in text or "}" in text:
            raise PromptError(f"{name} is used as it is: no {{placeholders}} or braces")
        return
    try:
        fields = [part[1:] for part in Formatter().parse(text) if part[1] is not None]
    except ValueError as error:
        raise PromptError(f"{name}: {error}") from None
    for field, spec, conversion in fields:
        if spec or conversion:  # {kind:>9}, {kind:{other}}, {kind!r}: may only fail when the prompt is used
            raise PromptError(f"{name}: write {{{field}}} without a format or conversion")
    used = {field for field, _, _ in fields}
    if used != expected:
        raise PromptError(f"{name} uses the placeholders {sorted(map(str, used))}, its contract is {sorted(expected)}")


def __getattr__(name: str) -> str:
    """`prompts.QA_SYSTEM`: that text in the active version."""
    if name.isupper() and name in (texts := load(version())):
        return texts[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
