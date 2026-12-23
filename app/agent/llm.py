"""The LLM calls of the graph's own nodes, behind one small interface so tests can replace them.

Nothing from the catalog (Numista) is ever passed in here: the LLM provider only gets the customer's messages, our
own texts and data (the criteria collected from the customer, our identification facts) and, for the offer check,
web search results as untrusted data.

Instructions and data are kept apart: the system message holds our own words only; what comes from the customer or was
derived from it is a user message (`data_message`: JSON; the conversation as it is).

Failures: a call that fails, is cut off or has no usable answer never raises out of `analyze`, `clarification_question`,
`identify` and `overview`: it is logged, recorded for the developer log (type only) and answered with None, and the
graph goes on without it. `history` and `judge_offers` raise: their callers report the failure as an outcome.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Collection, Sequence
from typing import Literal, Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda, ensure_config
from langchain_core.utils.function_calling import convert_to_openai_function
from openai import LengthFinishReasonError
from pydantic import BaseModel, Field

from app.agent import countries, prompts
from app.agent.schemas import (CurrencyOverview, FirstDescription, Identification, Identifications, InputAnalysis,
                               SearchCriteria, ThematicIdentifications)
from app.services import failures

log = logging.getLogger(__name__)

HISTORY_FOR_ANALYSIS = 4  # last messages the analyzer sees (it also gets what we know so far, as data)
HISTORY_CHARS = 200  # each earlier message is cut to this (our long replies say little the analyzer needs)
DESCRIPTION_CHARS = 1500  # the customer's own words given to the identification (latest kept)


class NoAnswer(ValueError):
    """The model answered without the structured answer or the text it was asked for."""


def data_message(**data) -> HumanMessage:
    """Data for the model, apart from the instructions: JSON, so text in it cannot end the data and start anything."""
    return HumanMessage(json.dumps(data, ensure_ascii=False, default=str))


class Brain(Protocol):
    def analyze(self, messages: Sequence[BaseMessage], phase: str, kind: str | None, items: str,
                objective: dict | None = None) -> InputAnalysis | None:
        """objective: SearchObjective.summary() (our own data: mode, themes, statuses, the fields we asked).
        None: the message could not be read (the model failed)."""

    def clarification_question(self, kind: str, criteria: SearchCriteria, reason: str,
                               settled: Collection[str] = ()) -> str | None:
        """None: the model failed (the graph asks a fixed question)."""

    def history(self, kind: str, items: list[dict], detail: bool) -> dict[int, str]: ...

    def judge_offers(self, facts: dict, candidates: list[dict]) -> dict[int, dict]: ...

    def identify(self, kind: str, criteria: SearchCriteria, objective: dict | None = None,
                 description: str = "") -> list[Identification] | None:
        """None: the model failed (an empty list: it knows nothing that fits). The LLM's own ranked hypotheses of what the item is (no catalog data involved), from the structured
        criteria (the customer's facts) and the customer's own words (description: their messages, corrections
        included); for a thematic search, items that show the theme (objective: SearchObjective.summary())."""

    def overview(self, kind: str, criteria: SearchCriteria, question: str = "") -> CurrencyOverview | None:
        """The currency the customer asks about in general (no catalog data involved). question: their message, which
        says whether they ask about one currency or about several (a history, a change of money)."""


def criteria_facts(criteria: SearchCriteria) -> dict:
    """The criteria as data for a model, with country names instead of codes."""
    data = criteria.model_dump(exclude_defaults=True)
    for name in ("countries", "related_countries", "regions"):
        if name in data:
            data[name] = [countries.name_of(code) for code in data[name]]
    return data


def finish_details(completion) -> dict:
    """Why and where a completion stopped, from the provider's answer (the `completion` an OpenAI-client
    LengthFinishReasonError carries): our numbers and the provider's codes only, never the text."""
    details: dict = {}
    try:
        choice = completion.choices[0]
        extra = getattr(choice, "model_extra", None) or {}
        details |= {"finish_reason": choice.finish_reason, "native_finish_reason": extra.get("native_finish_reason"),
                    "content_chars": len(choice.message.content or "")}
        usage = completion.usage
        if usage is not None:
            reasoning = getattr(usage.completion_tokens_details, "reasoning_tokens", None) \
                if usage.completion_tokens_details else None
            cached = getattr(usage.prompt_tokens_details, "cached_tokens", None)
            details |= {"prompt_tokens": usage.prompt_tokens, "cached_tokens": cached,
                        "completion_tokens": usage.completion_tokens,
                        "reasoning_tokens": reasoning, "cost": (usage.model_extra or {}).get("cost")}
        details["provider"] = (completion.model_extra or {}).get("provider")
    except (AttributeError, IndexError, TypeError):
        pass
    return details


def compact_schema(schema: type[BaseModel]) -> dict:
    """The JSON schema the model is sent, without what costs tokens and says nothing: no defaults, no titles, no
    class docstrings (written for developers), and an optional field is simply not required, not "anyOf null".
    A field marked ALWAYS (app/agent/schemas.py) is required: answered "" or [] when not stated.
    Field descriptions stay: they are written for the model."""
    def walk(node, top=False):
        if isinstance(node, dict):
            if "properties" in node:  # its keys are field names (a field may be called "title"): all kept
                always = [name for name, field in node["properties"].items() if field.get("x-always")]
                node = {**node, "properties": {name: walk({k: v for k, v in field.items() if k != "x-always"})
                                               for name, field in node["properties"].items()}}
                if always:
                    node["required"] = list(dict.fromkeys([*node.get("required", []), *always]))
            node = {k: v if k == "properties" else walk(v) for k, v in node.items() if k not in ("default", "title")
                    and not (k == "description" and "properties" in node and not top)}
            options = node.get("anyOf")
            if options and {"type": "null"} in options and len(options) == 2:
                [kept] = [o for o in options if o != {"type": "null"}]
                node = {**{k: v for k, v in node.items() if k != "anyOf"}, **kept}
            return node
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    function = convert_to_openai_function(schema)
    return {"name": function["name"], "description": "", "parameters": walk(function["parameters"], top=True)}


def is_first_description(phase: str, items: str, objective: dict) -> bool:
    """Deterministic: the message is a first description when nothing is listed, no question is open and nothing is
    known yet but the buttons' era. Then the compact extraction suffices; every later message gets the full one."""
    details = set((objective.get("details") or {}).keys()) - {"era"}
    return (phase in ("choose_era", "describe") and not items and not objective.get("asked")
            and not objective.get("themes") and not details)


class HistoryNote(BaseModel):
    number: int
    text: str = Field(max_length=2000)


class HistoryNotes(BaseModel):
    notes: list[HistoryNote] = Field(default_factory=list, max_length=8)


class OfferVerdict(BaseModel):
    id: int
    page: Literal["single_offer", "category_or_search", "article_or_reference", "other"]
    same_item: Literal["exact", "same_type", "other_issue", "no", "unclear"]
    status: Literal["for_sale", "sold_or_ended", "unclear"] = "unclear"
    market: Literal["seller_in_country", "ships_to_country", "not_available_to_country", "unknown"] = "unknown"


class OfferVerdicts(BaseModel):
    verdicts: list[OfferVerdict] = Field(default_factory=list, max_length=8)


class LlmBrain:
    """`model`: one chat model, or a ModelPool (app/services/models.py) that gives each role the model chosen for
    this run (the customer's allowed choice, else the role default)."""

    def __init__(self, model) -> None:
        self._source = model

    def _for(self, role: str, schema=None):
        model = self._source.for_role(role) if hasattr(self._source, "for_role") else self._source
        if schema is None:
            return model
        # The model gets the compact schema; the answer is validated by the full Pydantic model here.
        return model.with_structured_output(compact_schema(schema)) | RunnableLambda(
            lambda answer: schema.model_validate(answer) if answer is not None else None)

    @property
    def _model(self):
        return self._for("clarification")

    @property
    def _analyzer(self):
        return self._for("analysis", InputAnalysis)

    @property
    def _first_reader(self):
        return self._for("analysis", FirstDescription)

    @property
    def _identifier(self):
        return self._for("identification", Identifications)

    @property
    def _thematic_identifier(self):
        return self._for("identification", ThematicIdentifications)

    @property
    def _overview(self):
        return self._for("overview", CurrencyOverview)

    def _answer(self, role: str, model, messages: list, read: Callable = lambda answer: answer, shorter: str = ""):
        """The model's answer after `read`, or None when there is none. shorter: added to the instructions for ONE more
        attempt when an answer was cut off at the output limit (a model looping in JSON mode). Never more."""
        system, *rest = messages
        last: Exception = NoAnswer()
        for attempt, extra in enumerate(("", shorter) if shorter else ("",), 1):
            try:
                answer = model.invoke([SystemMessage(str(system.content) + extra), *rest])
                if answer is None:
                    raise NoAnswer
                return read(answer)
            except LengthFinishReasonError as error:
                log.warning("%s cut off at the output limit (attempt %d): %s", role, attempt,
                            finish_details(error.completion))
                last = error
            except Exception as error:
                log.warning("%s failed: %s", role, type(error).__name__)
                last = error
                break
        self._failed(role, last)
        return None

    def _failed(self, role: str, error: Exception) -> None:
        """For the developer log: the step and the exception's type, with the chat of the running graph."""
        failures.record((ensure_config().get("configurable") or {}).get("thread_id"), f"model: {role}", error)

    def analyze(self, messages: Sequence[BaseMessage], phase: str, kind: str | None, items: str,
                objective: dict | None = None) -> InputAnalysis | None:
        objective = objective or {}
        if is_first_description(phase, items, objective) and messages:
            # Nothing to relate the message to yet: a compact extraction of the last message only.
            system = SystemMessage(prompts.FIRST_DESCRIPTION_SYSTEM.format(kind=kind or "banknote or coin",
                                                                           denomination_rule=prompts.DENOMINATION_RULE))
            return self._answer("analysis", self._first_reader, [system, HumanMessage(str(messages[-1].content))],
                                read=lambda answer: answer.to_analysis())
        system = SystemMessage(prompts.ANALYZE_SYSTEM.format(
            phase=phase, kind=kind or "not chosen yet", denomination_rule=prompts.DENOMINATION_RULE))
        context = data_message(listed=items or "none", known={k: v for k, v in objective.items() if k != "asked"},
                               last_question_about=objective.get("asked") or "nothing")
        history = [m if len(str(m.content)) <= HISTORY_CHARS or m is messages[-1]
                   else m.model_copy(update={"content": str(m.content)[:HISTORY_CHARS] + " ..."})
                   for m in messages[-HISTORY_FOR_ANALYSIS:]]
        return self._answer("analysis", self._analyzer, [system, context, *history])

    def history(self, kind: str, items: list[dict], detail: bool) -> dict[int, str]:
        """Short introductions (several items, one request) or a fuller story (one item), from OUR OWN
        identification facts only (app/agent/goal_agent.py). Errors reach the caller (the tool reports them)."""
        system = prompts.HISTORY_SYSTEM.format(length=prompts.HISTORY_DETAIL if detail else prompts.HISTORY_INTRO)
        answer = self._for("history", HistoryNotes).invoke(
            [SystemMessage(system), data_message(kind=kind, items=items)],
            config={"metadata": {"usage_role": "history_writer"}})
        if answer is None:
            raise NoAnswer
        wanted = {item["number"] for item in items}
        return {n.number: n.text.strip() for n in answer.notes if n.number in wanted and n.text.strip()}

    def judge_offers(self, facts: dict, candidates: list[dict]) -> dict[int, dict]:
        """Which web search results are single offers of this item (app/services/offers.py). The pages' titles and
        snippets are untrusted data, sent as JSON in the user message; the answer is labels only. Errors reach the
        caller (the check counts as unavailable)."""
        answer = self._for("offers", OfferVerdicts).invoke(
            [SystemMessage(prompts.OFFER_CHECK), data_message(item=facts, pages=candidates)],
            config={"metadata": {"usage_role": "offer_check"}})
        if answer is None:
            raise NoAnswer
        wanted = {c["id"] for c in candidates}
        return {v.id: v.model_dump() for v in answer.verdicts if v.id in wanted}

    def clarification_question(self, kind: str, criteria: SearchCriteria, reason: str,
                               settled: Collection[str] = ()) -> str | None:
        """settled: fields the customer cannot answer or does not care about (never asked again)."""
        def text(answer) -> str:
            if not (question := str(answer.text).strip()):
                raise NoAnswer
            return question
        system = SystemMessage(prompts.CLARIFY_SYSTEM.format(kind=kind, reason=reason))
        facts = data_message(known=criteria_facts(criteria), missing_details=criteria.missing(settled))
        return self._answer("clarification", self._model, [system, facts], read=text)

    def identify(self, kind: str, criteria: SearchCriteria, objective: dict | None = None,
                 description: str = "") -> list[Identification] | None:
        system = prompts.IDENTIFY_SYSTEM.format(kind=kind, number="Pick" if kind == "banknote" else "KM",
                                                example="P-222" if kind == "banknote" else "KM#129")
        facts = {"customer_facts": criteria_facts(criteria), "customer_words": description[-DESCRIPTION_CHARS:]}
        if objective and objective.get("mode") == "thematic_search" and objective.get("themes"):
            system += prompts.IDENTIFY_THEMATIC.format(kind=kind)
            themes, excluded = objective["themes"], objective.get("excluded_themes") or []
            facts |= {"themes": themes, "excluded_themes": excluded}
            return self._answer(
                "identification", self._thematic_identifier, [SystemMessage(system), data_message(**facts)],
                read=lambda answer: [i.claims([*themes, *excluded]) for i in answer.items[:5]],
                shorter=prompts.IDENTIFY_SHORTER)
        return self._answer(
            "identification", self._identifier, [SystemMessage(system), data_message(**facts)],
            read=lambda answer: [i.model_copy(update={"source": "model"}) for i in answer.items[:5]],
            shorter=prompts.IDENTIFY_SHORTER)

    def overview(self, kind: str, criteria: SearchCriteria, question: str = "") -> CurrencyOverview | None:
        """The currency the customer asks about (country, name in catalog titles, years): our LLM's own knowledge."""
        asked = {"question": question[-DESCRIPTION_CHARS:]} if question else {}
        return self._answer("overview", self._overview, [SystemMessage(prompts.OVERVIEW_SYSTEM.format(kind=kind)),
                                                         data_message(customer_facts=criteria_facts(criteria), **asked)],
                            shorter=prompts.OVERVIEW_SHORTER)


# The most output tokens one call may produce (hidden reasoning included). Without a limit a runaway answer can run to
# the provider's own maximum (65,521 tokens, about $0.25 for one call). In the extended live test reports the longest
# normal answer was 961 tokens (50-950 typical); every answer near a higher limit (8,000) was a model looping in JSON
# mode, which a lower limit only cuts off sooner (then one shorter retry, LlmBrain).
MAX_OUTPUT_TOKENS = 2000


def create_chat_model(api_key: str, model: str, base_url: str, max_retries: int = 2,
                      callbacks: list | None = None, reasoning_effort: str = "low") -> BaseChatModel:
    """OpenRouter speaks the OpenAI API, so the OpenAI client works with any model it offers (by default Gemini).
    reasoning_effort: OpenRouter's hidden reasoning budget (measured: most output tokens of the structured calls
    were reasoning); empty = the provider's default. Live tests pass max_retries=0 and their request budget."""
    from app.agent.openrouter import ChatOpenRouter

    return ChatOpenRouter(
        model=model, api_key=api_key, base_url=base_url, timeout=60, max_retries=max_retries, callbacks=callbacks,
        max_tokens=MAX_OUTPUT_TOKENS,
        # OpenRouter usage accounting: the call's cost comes back with its token counts (app/services/usage.py).
        extra_body={"usage": {"include": True}}
        | ({"reasoning": {"effort": reasoning_effort}} if reasoning_effort else {}),
        # Optional OpenRouter attribution headers: the app's public name and address.
        default_headers={"HTTP-Referer": "https://banknote.lozhkin.dev", "X-Title": "BanknoteAI"},
    )
