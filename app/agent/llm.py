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

HISTORY_FOR_ANALYSIS = 8  # last messages the analyzer sees


class Brain(Protocol):
    def analyze(self, messages: list[AnyMessage], phase: str, kind: str | None, items: str) -> InputAnalysis: ...

    def clarification_question(self, kind: str, criteria: SearchCriteria, reason: str) -> str: ...

    def identify(self, kind: str, criteria: SearchCriteria) -> list[Identification]:
        """The LLM's own idea of what the item is (no catalog data involved)."""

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
    def __init__(self, model: BaseChatModel) -> None:
        self._model = model
        self._analyzer = model.with_structured_output(InputAnalysis)
        self._identifier = model.with_structured_output(Identifications)
        self._overview = model.with_structured_output(CurrencyOverview)

    def analyze(self, messages: list[AnyMessage], phase: str, kind: str | None, items: str) -> InputAnalysis:
        system = SystemMessage(prompts.ANALYZE_SYSTEM.format(phase=phase, kind=kind or "not chosen yet",
                                                             items=items or "none"))
        return self._analyzer.invoke([system, *messages[-HISTORY_FOR_ANALYSIS:]])

    def clarification_question(self, kind: str, criteria: SearchCriteria, reason: str) -> str:
        system = SystemMessage(prompts.CLARIFY_SYSTEM.format(
            kind=kind, reason=reason, criteria=describe_criteria(criteria),
            missing=", ".join(criteria.missing()) or "anything that makes it more specific",
        ))
        return str(self._model.invoke([system, HumanMessage("Write the question.")]).content)

    def identify(self, kind: str, criteria: SearchCriteria) -> list[Identification]:
        try:
            result = self._identifier.invoke([
                SystemMessage(prompts.IDENTIFY_SYSTEM.format(
                    kind=kind, number="Pick" if kind == "banknote" else "KM",
                    example="P-222" if kind == "banknote" else "KM#129")),
                HumanMessage(f"The customer's description: {describe_criteria(criteria)}"),
            ])
        except Exception as error:  # the search still works without it, only the ranking is weaker
            log.warning("identification failed: %s", error)
            return []
        return result.items[:5]


    def overview(self, kind: str, criteria: SearchCriteria) -> CurrencyOverview | None:
        """The currency the customer asks about (country, name in catalog titles, years): our LLM's own knowledge."""
        try:
            return self._overview.invoke([
                SystemMessage(prompts.OVERVIEW_SYSTEM.format(kind=kind)),
                HumanMessage(f"What the customer said: {describe_criteria(criteria)}"),
            ])
        except Exception as error:
            log.warning("currency overview failed: %s", error)
            return None


def create_chat_model(api_key: str, model: str, base_url: str) -> BaseChatModel:
    """OpenRouter speaks the OpenAI API, so the OpenAI client works with any model it offers (here: Gemini)."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model, api_key=api_key, base_url=base_url, timeout=60, max_retries=2,
        # Optional OpenRouter attribution headers: the app's public name and address.
        default_headers={"HTTP-Referer": "https://banknote.lozhkin.dev", "X-Title": "BanknoteAI"},
    )
