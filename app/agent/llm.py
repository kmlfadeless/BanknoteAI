"""The LLM calls of the graph's own nodes, behind one small interface so tests can replace them.

Nothing from the catalog (Numista) is ever passed in here: the LLM provider only gets the customer's messages, our
own texts and the criteria collected from the customer.
"""

from __future__ import annotations

import json
import logging
from typing import Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage

from app.agent import countries, prompts
from app.agent.schemas import CurrencyOverview, Identification, Identifications, InputAnalysis, SearchCriteria

log = logging.getLogger(__name__)

HISTORY_FOR_ANALYSIS = 4  # last messages the analyzer sees (it also gets what we know so far, as data)
DESCRIPTION_CHARS = 1500  # the customer's own words given to the identification (latest kept)


class Brain(Protocol):
    def analyze(self, messages: list[AnyMessage], phase: str, kind: str | None, items: str,
                objective: dict | None = None) -> InputAnalysis:
        """objective: SearchObjective.summary() (our own data: mode, themes, statuses, the fields we asked)."""

    def clarification_question(self, kind: str, criteria: SearchCriteria, reason: str) -> str: ...

    def identify(self, kind: str, criteria: SearchCriteria, objective: dict | None = None,
                 description: str = "") -> list[Identification]:
        """The LLM's own ranked hypotheses of what the item is (no catalog data involved), from the structured
        criteria (the customer's facts) and the customer's own words (description: their messages, corrections
        included); for a thematic search, items that show the theme (objective: SearchObjective.summary())."""

    def overview(self, kind: str, criteria: SearchCriteria) -> CurrencyOverview | None:
        """The currency the customer asks about in general (no catalog data involved)."""


def describe_criteria(criteria: SearchCriteria) -> str:
    """The criteria for a prompt, with country names instead of codes."""
    data = criteria.model_dump(exclude_defaults=True)
    for name in ("countries", "related_countries", "regions"):
        if name in data:
            data[name] = [countries.name_of(code) for code in data[name]]
    return json.dumps(data, ensure_ascii=False)


class LlmBrain:
    """`model`: one chat model, or a ModelPool (app/services/models.py) that gives each role the model chosen for
    this run (the customer's allowed choice, else the role default)."""

    def __init__(self, model) -> None:
        self._source = model

    def _for(self, role: str, schema=None):
        model = self._source.for_role(role) if hasattr(self._source, "for_role") else self._source
        return model.with_structured_output(schema) if schema else model

    @property
    def _model(self):
        return self._for("clarification")

    @property
    def _analyzer(self):
        return self._for("analysis", InputAnalysis)

    @property
    def _identifier(self):
        return self._for("identification", Identifications)

    @property
    def _overview(self):
        return self._for("overview", CurrencyOverview)

    def analyze(self, messages: list[AnyMessage], phase: str, kind: str | None, items: str,
                objective: dict | None = None) -> InputAnalysis:
        objective = objective or {}
        system = SystemMessage(prompts.ANALYZE_SYSTEM.format(
            phase=phase, kind=kind or "not chosen yet", items=items or "none",
            objective=json.dumps({k: v for k, v in objective.items() if k != "asked"}, ensure_ascii=False),
            asked=", ".join(objective.get("asked") or []) or "nothing"))
        return self._analyzer.invoke([system, *messages[-HISTORY_FOR_ANALYSIS:]])

    def clarification_question(self, kind: str, criteria: SearchCriteria, reason: str) -> str:
        system = SystemMessage(prompts.CLARIFY_SYSTEM.format(
            kind=kind, reason=reason, criteria=describe_criteria(criteria),
            missing=", ".join(criteria.missing()) or "anything that makes it more specific",
        ))
        return str(self._model.invoke([system, HumanMessage("Write the question.")]).content)

    def identify(self, kind: str, criteria: SearchCriteria, objective: dict | None = None,
                 description: str = "") -> list[Identification]:
        system = prompts.IDENTIFY_SYSTEM.format(kind=kind, number="Pick" if kind == "banknote" else "KM",
                                                example="P-222" if kind == "banknote" else "KM#129")
        if objective and objective.get("mode") == "thematic_search" and objective.get("themes"):
            excluded = objective.get("excluded_themes") or []
            system += prompts.IDENTIFY_THEMATIC.format(
                kind=kind, themes=" and ".join(objective["themes"]),
                exclusions=f" (but not {', '.join(excluded)})" if excluded else "")
        try:
            result = self._identifier.invoke([
                SystemMessage(system),
                HumanMessage(f"Facts the customer gave: {describe_criteria(criteria)}\n"
                             f"The customer's own words (latest last): {description[-DESCRIPTION_CHARS:] or '-'}"),
            ])
        except Exception as error:  # the search still works without it, only the ranking is weaker
            log.warning("identification failed: %s", type(error).__name__)
            return []
        return [i.model_copy(update={"source": "model"}) for i in result.items[:6]]


    def overview(self, kind: str, criteria: SearchCriteria) -> CurrencyOverview | None:
        """The currency the customer asks about (country, name in catalog titles, years): our LLM's own knowledge."""
        try:
            return self._overview.invoke([
                SystemMessage(prompts.OVERVIEW_SYSTEM.format(kind=kind)),
                HumanMessage(f"What the customer said: {describe_criteria(criteria)}"),
            ])
        except Exception as error:
            log.warning("currency overview failed: %s", type(error).__name__)
            return None


def create_chat_model(api_key: str, model: str, base_url: str, max_retries: int = 2,
                      callbacks: list | None = None) -> BaseChatModel:
    """OpenRouter speaks the OpenAI API, so the OpenAI client works with any model it offers (here: Gemini).
    Live tests pass max_retries=0 and their request budget as a callback."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model, api_key=api_key, base_url=base_url, timeout=60, max_retries=max_retries, callbacks=callbacks,
        # OpenRouter usage accounting: the call's cost comes back with its token counts (app/services/usage.py).
        extra_body={"usage": {"include": True}},
        # Optional OpenRouter attribution headers: the app's public name and address.
        default_headers={"HTTP-Referer": "https://banknote.lozhkin.dev", "X-Title": "BanknoteAI"},
    )
