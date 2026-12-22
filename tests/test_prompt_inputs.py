"""Regression: prompt version 1.0.0 gives the models exactly what the Python constants gave them before the move to
YAML. tests/fixtures/prompt_inputs_v1.0.0.json was written by this module running on the commit before the move: the
SHA-256 of every prompt text and of every message at each model call site.

After a deliberate change of what the code adds to a prompt (a brief, the facts), write "inputs" again:
    python -m tests.test_prompt_inputs > tests/fixtures/prompt_inputs_v1.0.0.json
"texts" must stay as they are: a released version is not edited, a new wording is a new version (docs/prompts.md)."""

import contextlib
import hashlib
import json
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from openai import LengthFinishReasonError
from openai.types.chat import ChatCompletion

import config
from app.agent import goal_agent, prompts, ranking_agent, review_agent, search_agent, vision
from app.agent.llm import LlmBrain
from app.agent.middleware import QAContext
from app.agent.qa_agent import build_qa_agent
from app.agent.schemas import Identification, ItemDetails, ResultRef, SearchCriteria, SideDescription
from app.domain.objective import SearchObjective
from app.services import offers
from app.tools import build_registry
from app.tools.registry import ToolContext

GOLDEN = Path(__file__).parent / "fixtures" / "prompt_inputs_v1.0.0.json"
VERSION_1 = config.SETTINGS.model_copy(update={"prompts": config.PromptSettings(version="1.0.0")})
NAMES = (
    "CUSTOMER_LANGUAGE", "PHOTO_SYSTEM", "SAME_NOTE_SYSTEM", "DENOMINATION_RULE", "FIRST_DESCRIPTION_SYSTEM",
    "ANALYZE_SYSTEM", "OVERVIEW_SYSTEM", "CLARIFY_SYSTEM", "IDENTIFY_SYSTEM", "IDENTIFY_SHORTER", "OVERVIEW_SHORTER",
    "IDENTIFY_THEMATIC", "REASON_TOO_BROAD", "REASON_TOO_MANY", "REASON_REJECTED", "QA_SYSTEM", "QA_HISTORY",
    "QA_SHOPPING", "QA_NO_SHOPPING", "RANKING_AGENT", "RANK_IDENTIFY", "RANK_LOOKUP", "RANK_THEMATIC", "SEARCH_AGENT",
    "REVIEW_AGENT", "GOAL_AGENT", "OFFER_CHECK", "HISTORY_SYSTEM", "HISTORY_INTRO", "HISTORY_DETAIL",
)
CRITERIA = SearchCriteria(countries=["ua"], denomination="10 hryven", currency="hryvnia", year_from=2004,
                          sides=[SideDescription(claimed_side="obverse", features=["a portrait"], colors=["red"])])
NOTE = Identification(title="10 Hryven 2004", country="Ukraine", denomination="10 hryven", currency="hryvnia",
                      unit="hryvnia", year_from=2004, year_to=2015, description="Fixed test data.")


class Stop(Exception):
    """The input is recorded; no answer is needed."""


class Recorder:
    """A model that keeps what it is given, for structured answers and for tool-calling steps."""

    def __init__(self, error=None):
        self.error, self.inputs = error or Stop(), []

    def invoke(self, messages, config=None):
        self.inputs.append(list(messages))
        raise self.error

    def with_structured_output(self, schema):
        return RunnableLambda(self.invoke)

    def bind_tools(self, tools):
        return self


class RecordingChatModel(GenericFakeChatModel):
    inputs: list = []

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, *args, **kwargs):
        self.inputs.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def cut_off():
    return LengthFinishReasonError(completion=ChatCompletion.model_validate(
        {"id": "x", "object": "chat.completion", "created": 0, "model": "m",
         "choices": [{"index": 0, "finish_reason": "length", "message": {"role": "assistant", "content": ""}}]}))


def brain_inputs():
    def ask(call, error=None):
        model = Recorder(error)
        with contextlib.suppress(Stop):
            call(LlmBrain(model))
        return model.inputs

    said = [HumanMessage("a red note"), AIMessage("Which country?"), HumanMessage("Ukraine, I think")]
    known = {"mode": "identification", "details": {"denomination": "10"}, "asked": ["country", "period"]}
    themes = {"mode": "thematic_search", "themes": ["ships", "birds"]}
    yield "first_description", ask(lambda b: b.analyze(said[:1], "describe", "banknote", ""))
    yield "first_description_no_kind", ask(lambda b: b.analyze(said[:1], "describe", None, ""))
    yield "analyze", ask(lambda b: b.analyze(said, "results", "coin", "1. 10 Hryven", known))
    yield "analyze_nothing_known", ask(lambda b: b.analyze(said, "clarify", None, ""))
    for reason in ("REASON_TOO_BROAD", "REASON_TOO_MANY", "REASON_REJECTED"):
        yield "clarify_" + reason, ask(lambda b, reason=reason: b.clarification_question(
            "banknote", CRITERIA, getattr(prompts, reason), ("period",)))
    for kind in ("banknote", "coin"):
        yield "identify_" + kind, ask(lambda b, kind=kind: b.identify(kind, CRITERIA, known, "a red note"), cut_off())
        yield "overview_" + kind, ask(lambda b, kind=kind: b.overview(kind, CRITERIA), cut_off())
    yield "identify_thematic", ask(lambda b: b.identify("coin", CRITERIA, themes, "ships"))
    yield "identify_thematic_excluding", ask(
        lambda b: b.identify("coin", CRITERIA, themes | {"excluded_themes": ["war", "trains"]}, "ships"))
    facts = {"number": 1, "name": "10 Hryven 2004"}
    yield "history_intro", ask(lambda b: b.history("banknote", [facts], detail=False))
    yield "history_detail", ask(lambda b: b.history("banknote", [facts], detail=True))
    yield "offer_check", ask(lambda b: b.judge_offers(facts, [{"id": 1, "title": "10 гривень"}]))


def vision_inputs():
    for kind in ("banknote", "coin"):
        for name, call in (("read_photo", lambda a, kind=kind: a.read("cGhvdG8=", kind)),
                           ("same_note", lambda a, kind=kind: a.same_note(["cGhvdG8="], ["cmVm", "cmVmMg=="], kind))):
            model = Recorder()
            with pytest.raises(Stop):
                call(vision.VisionAnalyzer(model))
            yield f"{name}_{kind}", model.inputs


def step_inputs():
    """The first model call of every tool-calling step."""
    registry = build_registry()

    def ask(agent, job):
        model = Recorder()
        agent.run(model, registry, ToolContext("u", "c", "results", frozenset(registry.names())), job)
        return model.inputs

    yield "search_agent", ask(search_agent, search_agent.SearchJob(None, None, "banknote", [NOTE], CRITERIA, [], []))
    yield "review_agent", ask(review_agent, review_agent.ReviewJob("banknote", "weak", {}, {}, ["front"], [], []))
    item = goal_agent.GoalItem(1, "r1", "likely", None)
    yield "goal_agent", ask(goal_agent, goal_agent.GoalJob(
        kind="banknote", items={1: item}, country="DE", wants={"history": True}, event={"type": "new_list"},
        user_id="u", history_writer=None, offer_search=None, allowance=None))
    details = ItemDetails(id="n1", kind="banknote", title="10 Hryven", country="Ukraine", years="2004",
                          denomination="10", currency="", short_description="", obverse="", reverse="",
                          record="summary")
    for mode in ("identification", "catalog_lookup", "thematic_search", "currency_overview"):
        yield "ranking_agent_" + mode, ask(ranking_agent, ranking_agent.RankJob(
            kind="banknote", chat_id="c", refs=[ResultRef(id="n1", number=1, kind="banknote", numista_id="N#1")],
            items={1: details}, criteria=CRITERIA, candidates=[NOTE], objective=SearchObjective(mode=mode)))


def qa_inputs():
    facts = {1: {"catalog_record": True, "our_identification": {"title": NOTE.title}}}
    for name, keys in (("no_list", None), ("no_shops", ("", "")), ("one_shop", ("t", "")), ("two_shops", ("t", "o"))):
        goals = None if keys is None else goal_agent.GoalJob(
            kind="banknote", items={}, country="DE", wants={}, event={"type": "conversation"}, user_id="u",
            history_writer=None, offer_search=offers.OfferSearch(*keys, "https://or.example", "m"), allowance=None)
        context = QAContext(kind="banknote", numbers=() if keys is None else (1,), facts=facts, goals=goals,
                            general=keys is None, selected_numbers=(1,) if name == "two_shops" else ())
        model = RecordingChatModel(messages=iter([AIMessage("ok")]), inputs=[])
        build_qa_agent(model, build_registry()).invoke({"messages": [HumanMessage("Where can I buy it?")]},
                                                       context=context)
        yield "qa_" + name, model.inputs


def digest(content) -> str:
    text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def collect() -> dict:
    """What the models are given now: the texts, and per call site every call's messages."""
    inputs = {name: [[f"{m.type} {digest(m.content)}" for m in call] for call in calls]
              for source in (brain_inputs, vision_inputs, step_inputs, qa_inputs) for name, calls in source()}
    return {"texts": {name: digest(getattr(prompts, name)) for name in NAMES}, "inputs": inputs}


def test_version_1_0_0_gives_the_models_what_the_python_constants_gave(monkeypatch):
    monkeypatch.setattr(config, "SETTINGS", VERSION_1)
    golden, now = json.loads(GOLDEN.read_text(encoding="utf-8")), collect()
    assert now["texts"] == golden["texts"]
    assert now["inputs"] == golden["inputs"]
    assert all(calls for calls in now["inputs"].values())  # every call site was reached


if __name__ == "__main__":
    config.SETTINGS = VERSION_1
    print(json.dumps(collect(), indent=1))
