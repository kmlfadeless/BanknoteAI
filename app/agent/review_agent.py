"""The review step: after a search whose answer is not clear, our model chooses the next step; the server decides
what it may do.

It runs once per customer message, only after the message's automatic search (never after "One more search", which
the customer asked for), when the identification is not clear: nothing found or nothing confirmed (`empty`,
`unconfirmed`), only our model's suggestions (`ai_only`), near misses (`weak`), or several records that fit
equally (`ambiguous`). A currency overview and a discovery (thematic) search are never reviewed.

The model sees our own data only: the objective, what the customer said and which sides they described or
photographed, our coarse outcome, and per listed result its list number, our own name for it, its Pick or KM number
and our labels of what fits and what does not (the site owner's decision, D27: no Numista text, N# or link). Tools:
- `search_again(option)`: ONE more catalog search with a plan not tried yet (another issuer, a catalogue number, a
  text search), offered only after a result that is not ambiguous and while a plan is left. The turn's budget gets
  one extra catalog search for it (`budget.TurnBudget.grant`): at most two automatic requests per message;
- `ask_before_showing(field, question)`: ONE question to the customer instead of showing the list now, when their
  answer would tell the results apart (typically the other side of the item, when only one side was described or
  photographed). The results are kept; the answer ranks them again without a new request, and the customer can
  also show them at once (the skip button);
- `show_results`: present them as they are (also the choice when nothing better can be done).

The server checks the answer: an option must be one offered; a question needs a field it may ask about and is
never asked twice; a failure, a refused call or no decision shows the results as they are. The model's calls are
charged to the turn's budget (model and tool calls); the developer log gets the decision, never the question's
reasoning.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.agent import countries, lookup, prompts
from app.services import budget
from app.tools.builtin import REVIEW_AGENT_TOOLS
from app.tools.registry import ToolContext, ToolRefused, ToolRegistry, known_tool

log = logging.getLogger(__name__)

REVIEWED_OUTCOMES = ("empty", "unconfirmed", "ai_only", "weak", "ambiguous")
QUESTION_FIELDS = ("other_side", "years", "value", "country", "colours", "inscription", "catalogue_number")
MAX_ROUNDS = 2


@dataclass
class ReviewJob:
    """What the model may choose from, and its decision. Our own data only."""

    kind: str
    outcome: str
    objective: dict
    customer_said: dict
    sides_known: list[str]  # "front" / "back": what the customer described or photographed
    results: list[dict]  # number, our name, catalogue number, our labels
    options: list[dict]  # plans not tried yet, in our words (search_agent.SearchJob.options)
    asked_fields: set = field(default_factory=set)  # asked before in this chat: never again
    photos: bool = False  # the customer may send a photo of the other side
    goals: dict = field(default_factory=dict)  # the customer's goals (history, buy): how precise it must be
    evidence: set = field(default_factory=set)  # words a text search may use (lookup.evidence_words)
    decision: dict | None = None

    def search_allowed(self) -> bool:
        return bool(self.options) and self.outcome != "ambiguous"

    def search_again(self, option: int, title_words: str = "") -> dict:
        self._open("search_again")
        if not self.search_allowed():
            raise ToolRefused("search_again", "no other search fits now: several results fit equally, or no plan "
                                              "is left")
        offered = [o["option"] for o in self.options if "not_now" not in o]
        if option not in offered:
            raise ToolRefused("search_again", f"option {option} is not offered now; offered: {offered}")
        words = ""
        if title_words:
            text_search = next((o for o in self.options if o["option"] == option), {}).get("text_search")
            words = lookup.title_words(title_words, self.evidence)
            if not text_search or not words:
                raise ToolRefused("search_again", "title_words: only with the text search option, up to 5 words of "
                                                  "our hypotheses or the customer's description", "invalid_arguments")
        self.decision = {"action": "search", "option": option, **({"words": words} if words else {})}
        return {"outcome": "the search runs after this step; stop here"}

    def ask(self, field_name: str, question: str) -> dict:
        self._open("ask_before_showing")
        if field_name not in QUESTION_FIELDS:
            raise ToolRefused("ask_before_showing", f"field must be one of {list(QUESTION_FIELDS)}")
        if field_name in self.asked_fields:
            raise ToolRefused("ask_before_showing", "this was already asked in this chat")
        if field_name == "other_side" and len(self.sides_known) > 1:
            raise ToolRefused("ask_before_showing", "the customer already described or showed both sides")
        if not self.results and field_name == "other_side":
            raise ToolRefused("ask_before_showing", "nothing was found to tell apart")
        text = " ".join(question.split())[:300]
        if len(text) < 10 or not text.endswith("?"):
            raise ToolRefused("ask_before_showing", "write one short question to the customer, ending with '?'")
        self.decision = {"action": "ask", "field": field_name, "question": text}
        return {"outcome": "the question will be sent and the results kept; stop here"}

    def show(self) -> dict:
        self._open("show_results")
        self.decision = {"action": "show"}
        return {"outcome": "the results will be shown; stop here"}

    def _open(self, tool: str) -> None:
        if self.decision is not None:
            raise ToolRefused(tool, "a decision was already made in this step")

    def brief(self) -> str:
        return json.dumps({"item": self.kind, "objective": self.objective, "customer_said": self.customer_said,
                           "sides_described_or_photographed": self.sides_known or ["unknown"],
                           "first_search_outcome": self.outcome, "results": self.results,
                           "search_options_not_tried": self.options if self.search_allowed() else [],
                           "questions_already_asked": sorted(self.asked_fields),
                           "customer_can_send_a_photo": self.photos,
                           "customer_goals": {g: bool(self.goals.get(g)) for g in ("history", "buy")}},
                          ensure_ascii=False, default=str)


@dataclass
class ReviewRun:
    steps: list[dict] = field(default_factory=list)
    model_calls: int = 0
    outcome: str = ""  # search | ask | show | no_decision | provider_error | budget_exhausted | round_limit

    def to_dict(self) -> dict:
        return {"outcome": self.outcome, "model_calls": self.model_calls, "steps": self.steps,
                "selected_by": "model"}


def run(model, registry: ToolRegistry, context: ToolContext, job: ReviewJob) -> ReviewRun:
    """The loop: model -> tool call -> observation, until a decision or a limit. A failure is an outcome: the
    caller shows the results as they are."""
    context.services["review"] = job
    tools = registry.offered(context, REVIEW_AGENT_TOOLS)
    if not job.search_allowed():
        tools = [t for t in tools if t.name != "search_again"]
    names = [t.name for t in tools]
    review = ReviewRun()
    bound = model.bind_tools(tools)
    messages = [SystemMessage(prompts.REVIEW_AGENT), HumanMessage(job.brief())]
    turn = budget.current()
    for _ in range(MAX_ROUNDS):
        if turn is not None:
            try:
                turn.charge("model_calls")
            except budget.BudgetExhausted:
                review.outcome = "budget_exhausted"
                return review
        try:
            reply: AIMessage = bound.invoke(messages)
        except Exception as error:  # the provider failed: the results are shown as they are
            log.warning("review model failed: %s", type(error).__name__)
            review.outcome = "provider_error"
            return review
        review.model_calls += 1
        messages.append(reply)
        if not reply.tool_calls:
            review.outcome = "no_decision"
            return review
        for call in reply.tool_calls:
            try:
                if call["name"] not in names:
                    raise ToolRefused(call["name"], "not a tool of the review step")
                observation = registry.call(call["name"], call.get("args") or {}, context)
                status = "ok"
            except ToolRefused as error:
                observation, status = {"refused": error.reason}, "refused"
            except Exception as error:
                log.warning("review tool %s failed: %s", known_tool(call["name"], registry.names()),
                            type(error).__name__)
                observation, status = {"error": type(error).__name__}, "error"
            review.steps.append({"tool": known_tool(call["name"], registry.names()), "outcome": status,
                                 **({"option": call.get("args", {}).get("option")}
                                    if call["name"] == "search_again" else {}),
                                 **({"field": str(call.get("args", {}).get("field"))[:20]}
                                    if call["name"] == "ask_before_showing" else {})})
            messages.append(ToolMessage(json.dumps(observation, ensure_ascii=False, default=str),
                                        tool_call_id=call["id"], name=call["name"],
                                        status="success" if status == "ok" else "error"))
        if job.decision is not None:
            review.outcome = job.decision["action"]
            return review
    review.outcome = "round_limit"
    return review


def sides_known(criteria) -> list[str]:
    """Which sides the customer described or photographed (our own reading of their words and photos)."""
    sides = {"obverse": "front", "reverse": "back"}
    return sorted({sides[s.claimed_side] for s in criteria.sides if getattr(s, "claimed_side", None) in sides})


def customer_said(criteria) -> dict:
    return {k: v for k, v in {
        "place": criteria.place_text, "countries": [countries.name_of(c) for c in criteria.countries],
        "value": criteria.denomination, "currency": criteria.currency, "years": [criteria.year_from, criteria.year_to],
        "era": criteria.era, "catalogue_number": criteria.catalog_number,
        "sides": [s.model_dump(exclude_defaults=True) for s in criteria.sides],
    }.items() if v and v != [None, None]}
