"""The ranking step: after the catalog search, our model orders the shown results with tools; the server decides
what the tools may do and what the reasons may say.

The model gets the customer's description and photo readings (our own data) and, for each shown catalog result, its
list number, name, years and catalogue number (the site owner's decision, 20 Dec 2026: these may go to the model;
nothing else of the catalog record does). Tools:
- `compare_with_photo`: our local feature matching of the customer's photo with each result's catalog picture
  (app/agent/picture_check.py): matched points, a score 0..1 and "same design" (the catalog picture is downloaded
  into memory and dropped; only the numbers go to the model);
- `score_parameters`: how each result fits what the customer said and the photo showed (country, face value,
  currency, years, design words, colours): our own labels and numbers, never the catalog text;
- `search_free_pictures`: the model writes Wikimedia Commons searches for one result (its name, years, catalogue
  number); files that fit the result by name are checked against the catalog picture (locally) or the customer's
  photo (our vision model) and shown with their licence;
- `finish_ranking`: the order, with reasons from a fixed list.

The server checks the answer: every shown result keeps its place in the list (the model only orders them), and a
reason stays only when a tool's result supports it ("closest to your photo" needs a photo score). The model and
tool calls run with LangSmith tracing off (the results' names and years are in them); LangSmith gets one
metadata-only run, `ranking_agent` (counts, tool names, list numbers, outcomes, time), and the developer log the
tools, their outcomes and the order only. Model calls, tool calls, picture searches and downloads count against the turn's
budget; a failure keeps the list in its earlier order.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

from app.agent import countries, picture_check, pictures, prompts
from app.agent.catalog import words, years_overlap
from app.agent.schemas import Identification, ItemDetails, Picture, ResultRef, SearchCriteria
from app.domain.denomination import compare_denominations, same_unit, unit_of, unit_of_record
from app.services import budget
from app.tools.builtin import RANKING_AGENT_TOOLS
from app.tools.registry import ToolContext, ToolRefused, ToolRegistry

log = logging.getLogger(__name__)

MAX_ROUNDS = 4
MAX_QUERIES = 3  # Commons searches per `search_free_pictures` call
PHOTO_CHECKED_PICTURES = 3  # Commons pictures per result compared with the customer's photo

# The reasons the model may give, and what the customer reads. Each needs a tool result that supports it.
REASONS = {
    "closest_to_photo": "closest to your photo",
    "looks_like_photo": "looks like your photo",
    "differs_from_photo": "looks different from your photo",
    "no_picture_to_compare": "no catalog picture to compare with your photo",
    "face_value_fits": "face value fits",
    "currency_fits": "currency fits",
    "currency_differs": "another currency",
    "years_fit": "years fit",
    "years_differ": "other years",
    "country_fits": "country fits",
    "design_fits": "design fits your description",
    "design_differs": "design differs from your description",
    "colours_fit": "colours fit",
    "free_picture_found": "free picture found",
}
CLOSEST_MARGIN = 0.02


@dataclass
class RankJob:
    """One ranking run: the shown catalog results and what the tools found about them (our own data)."""

    kind: str
    chat_id: str
    refs: list[ResultRef]  # shown catalog results, in the order presented
    items: dict[int, ItemDetails]  # by list number (short-term memory; never given to the model)
    criteria: SearchCriteria
    readings: list[dict] = field(default_factory=list)  # the customer's photo readings (ours)
    candidates: list[Identification] = field(default_factory=list)
    photos: Callable[[], list] | None = None  # the customer's photos as keypoints (lazy; None: no photo)
    picture_score: Callable[[list, list[str]], dict] | None = None  # (photo keypoints, catalog links) -> score
    find_pictures: Callable[[list[str], list[str]], list[Picture]] | None = None  # Commons: searches, prefixes
    pictures_check: Callable[[list[Picture], list[str]], tuple[list[Picture], str]] | None = None
    photo_check: Callable[[str, list[Picture], str], tuple[list[Picture], str]] | None = None
    photo_identification: bool = False  # one item identified by its photo: the photo's design guards the order
    photo_scores: dict[int, dict] = field(default_factory=dict)
    parameters: dict[int, dict] = field(default_factory=dict)
    found_pictures: dict[int, list[Picture]] = field(default_factory=dict)
    order: list[int] | None = None
    reasons: dict[int, list[str]] = field(default_factory=dict)
    _signatures: list | None = None

    # --- Tools ---------------------------------------------------------------------------------------------------
    def _numbers(self, tool: str, numbers: list[int]) -> list[int]:
        unknown = [n for n in numbers if n not in self.items]
        if unknown:
            raise ToolRefused(tool, f"not in the list: {unknown}; the list has {sorted(self.items)}")
        return list(dict.fromkeys(numbers)) or sorted(self.items)

    def compare_with_photo(self, numbers: list[int]) -> dict:
        numbers = self._numbers("compare_with_photo", numbers)
        if self.photos is None or self.picture_score is None:
            raise ToolRefused("compare_with_photo", "this search has no customer photo")
        if self._signatures is None:
            self._signatures = self.photos()
        if not self._signatures:
            raise ToolRefused("compare_with_photo", "the customer's photo is no longer available")
        turn = budget.current()
        new, refused = [], set()
        for number in numbers:
            if number in self.photo_scores:
                continue
            try:
                if turn is not None:
                    turn.charge("image_downloads", min(2, len(self.items[number].image_urls)))
                new.append(number)
            except budget.BudgetExhausted:
                refused.add(number)
        if new:  # the results' catalog pictures at the same time (a few connections)
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=min(4, len(new))) as pool:
                scores = list(pool.map(lambda n: self.picture_score(self._signatures, self.items[n].image_urls), new))
            self.photo_scores.update(zip(new, scores))
        out = []
        for number in numbers:
            if number in refused:
                out.append({"number": number, "photo_similarity": None, "why": "download budget used up"})
                continue
            result = self.photo_scores[number]
            out.append({"number": number, "photo_similarity": result.get("score"),
                        **({k: result[k] for k in ("points", "same_design") if k in result}),
                        **({"why": result["why"]} if result.get("why") else {})})
        return {"results": out, "scale": f"matched points of the printed design: {picture_check.SAME_DESIGN} or "
                f"more = the same design (another issue of one design matches too); under "
                f"{picture_check.OTHER_DESIGN} = another design. photo_similarity = points / {picture_check.FULL_SCORE},"
                " at most 1. Strong evidence: put results of another design after those of the same design."}

    def score_parameters(self, numbers: list[int]) -> dict:
        numbers = self._numbers("score_parameters", numbers)
        for number in numbers:
            self.parameters.setdefault(number, self._fit(self.items[number], self._claim(number)))
        return {"results": [{"number": n, **self.parameters[n]} for n in numbers],
                "note": "unknown: nothing to compare (the customer did not say, or the catalog summary lacks it)"}

    def search_free_pictures(self, number: int, queries: list[str], prefixes: list[str] | None = None) -> dict:
        [number] = self._numbers("search_free_pictures", [number])
        if self.find_pictures is None:
            raise ToolRefused("search_free_pictures", "picture search is off")
        clean = lambda texts: [" ".join(t.split())[:80] for t in texts or [] if t and t.strip()][:MAX_QUERIES]  # noqa: E731
        asked, starts = clean(queries), clean(prefixes)
        turn = budget.current()
        if turn is not None:  # searches and prefix lookups count alike
            room = max(0, turn.remaining("picture_queries"))
            asked = asked[:room]
            starts = starts[:max(0, room - len(asked))]
            if not (asked or starts):
                raise ToolRefused("search_free_pictures", "picture search budget of this message used up")
            turn.charge("picture_queries", len(asked) + len(starts))
        found = self.find_pictures(asked, starts)
        item = self.items[number]
        fitting = pictures.fitting(item, found)
        kept, verdict = (self.pictures_check(fitting, item.image_urls) if fitting and self.pictures_check
                         else (fitting, ""))
        checked = "against the catalog picture" if verdict and not verdict.startswith("not checked") else ""
        if kept and not checked and self.photo_check is not None:
            confirmed, photo_verdict = self.photo_check(self.chat_id, kept[:PHOTO_CHECKED_PICTURES], self.kind)
            if photo_verdict and not photo_verdict.startswith("not checked"):
                kept, checked = confirmed, "against the customer's photo"
        state = "verified" if checked else "unverified"
        shown = [p.model_copy(update={"check": state}) for p in pictures.front_and_back(kept)]
        if shown:
            self.found_pictures[number] = shown
        return {"number": number, "queries": asked, "prefixes": starts, "files_found": len(found), "fit_this_result_by_name": len(fitting),
                "kept": len(shown), "checked": checked or "not checked",
                "files": [p.file for p in shown], "licences": sorted({p.licence for p in shown if p.licence})}

    def finish(self, ranking: list[dict]) -> dict:
        if self.order is not None:
            raise ToolRefused("finish_ranking", "the ranking is already finished")
        order, reasons = [], {}
        for entry in ranking:
            number = entry.get("number")
            if number in self.items and number not in order:
                order.append(number)
                reasons[number] = [r for r in entry.get("reasons") or [] if self._supported(number, r)]
        order += [n for n in (r.number for r in self.refs) if n not in order]  # nobody is dropped
        if self.photo_identification:
            order = self._photo_guarded(order)
        self.order, self.reasons = order, reasons
        dropped = {n: [r for r in e.get("reasons") or [] if r not in reasons.get(n, [])]
                   for e in ranking for n in [e.get("number")] if n in self.items}
        return {"outcome": "ranked; stop here", "order": order,
                **({"reasons_not_supported_by_a_tool": {n: r for n, r in dropped.items() if r}}
                   if any(dropped.values()) else {})}

    # --- Our own evidence ----------------------------------------------------------------------------------------
    def _photo_guarded(self, order: list[int]) -> list[int]:
        """One item identified by its photo: a result of another design (few matched points) never stays before one
        of the photo's design, unless that one breaks more of the customer's facts (country, face value, currency,
        years). A result not compared is unknown and stays where the model put it; results of the photo's design keep
        the model's order among themselves (one design is printed in several years). No comparison at all: the
        earlier (local) order, since the photo supports no reorder."""
        if not self.photo_scores:
            return [r.number for r in self.refs]

        def design(number: int) -> str | None:
            found = self.photo_scores.get(number, {})
            if found.get("same_design"):
                return "same"
            points = found.get("points")
            return "other" if points is not None and points < picture_check.OTHER_DESIGN else None

        def conflicts(number: int) -> int:  # our own labels (no request): the tool's, or computed the same way
            fit = self.parameters.get(number) or self._fit(self.items[number], self._claim(number))
            return sum((fit["country"] == "conflict", fit["face_value"] == "conflict",
                        fit["currency"] == "different", fit["years"] == "outside"))

        order = list(order)
        for same in [n for n in order if design(n) == "same"]:
            at = order.index(same)
            other = next((i for i, n in enumerate(order[:at]) if design(n) == "other"
                          and conflicts(n) >= conflicts(same)), None)
            if other is not None:
                order.insert(other, order.pop(at))
        return order

    def _claim(self, number: int) -> Identification | None:
        ref = next((r for r in self.refs if r.number == number), None)
        if ref is not None and ref.identification is not None:
            return ref.identification
        return self.candidates[0] if self.candidates else None

    def _fit(self, item: ItemDetails, claim: Identification | None) -> dict:
        c = self.criteria
        code = countries.identify_issuer(item.country)
        if code and code in c.countries:
            country = "match"
        elif code and code in c.related_countries:
            country = "related"
        elif code and c.countries:
            country = "conflict"
        else:
            country = "unknown"
        denomination = c.denomination or (claim.denomination if claim else None)
        aliases = claim.unit_aliases if claim else ()
        theirs = unit_of_record(item.denomination, item.title)
        value = compare_denominations(denomination, item.denomination or item.title, aliases,
                                      our_unit=claim.unit if claim else None, their_unit=theirs)
        unit = same_unit(unit_of(denomination) or (claim.unit if claim else None) or c.currency, theirs, aliases,
                         record=True)
        year_from = c.year_from or (claim.year_from if claim else None)
        year_to = c.year_to or (claim.year_to if claim else None) or year_from
        overlap = years_overlap(item.years, year_from, year_to)
        described = [s for side in c.sides for s in (*side.features, *side.inscriptions)]
        colours = {w for side in c.sides for colour in side.colors for w in words(colour)}
        catalog_words = words(f"{item.obverse} {item.reverse} {item.short_description}") \
            if item.record == "full" else set()
        design = None
        wanted = words(" ".join(described))
        if wanted and catalog_words:
            design = round(len(wanted & catalog_words) / len(wanted), 2)
        colour = round(len(colours & catalog_words) / len(colours), 2) if colours and catalog_words else None
        return {"country": country,
                "face_value": value or "unknown",
                "currency": {True: "same", False: "different", None: "unknown"}[unit],
                "years": {True: "fit", False: "outside", None: "unknown"}[overlap],
                "design_words_found": design, "colours_found": colour,
                "catalog_check_score": item.match.score, "catalog_evidence": item.match.evidence[:8]}

    def _supported(self, number: int, reason: str) -> bool:
        if reason not in REASONS:
            return False
        photo = self.photo_scores.get(number, {})
        score, points = photo.get("score"), photo.get("points")
        fit = self.parameters.get(number, {})
        scores = [s.get("score") for s in self.photo_scores.values() if s.get("score") is not None]
        same = bool(photo.get("same_design"))
        return {
            # Only a result of the photo's design can be the closest, and only among others compared.
            "closest_to_photo": same and len(scores) > 1 and score >= max(scores) - CLOSEST_MARGIN,
            "looks_like_photo": same,
            "differs_from_photo": points is not None and points < picture_check.OTHER_DESIGN,
            "no_picture_to_compare": number in self.photo_scores and score is None,
            "face_value_fits": fit.get("face_value") == "match",
            "currency_fits": fit.get("currency") == "same",
            "currency_differs": fit.get("currency") == "different",
            "years_fit": fit.get("years") == "fit",
            "years_differ": fit.get("years") == "outside",
            "country_fits": fit.get("country") in ("match", "related"),
            "design_fits": (fit.get("design_words_found") or 0) >= 0.3,
            "design_differs": fit.get("design_words_found") == 0,
            "colours_fit": (fit.get("colours_found") or 0) >= 0.5,
            "free_picture_found": bool(self.found_pictures.get(number)),
        }[reason]


@dataclass
class RankRun:
    steps: list[dict] = field(default_factory=list)  # tool, numbers, outcome (no catalog data)
    model_calls: int = 0
    outcome: str = ""  # ranked | no_decision | provider_error | budget_exhausted | round_limit | skipped
    tools_offered: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"outcome": self.outcome, "model_calls": self.model_calls, "tools_offered": self.tools_offered,
                "steps": self.steps}


def _traced_inputs(inputs: dict) -> dict:
    """What LangSmith gets as the ranking run's inputs: counts only (never the job, the context or the model)."""
    job = inputs.get("job")
    return {"results": len(getattr(job, "refs", None) or []), "with_photo": getattr(job, "photos", None) is not None,
            "max_rounds": inputs.get("max_rounds", MAX_ROUNDS)}


def _traced_outputs(rank_run: RankRun) -> dict:
    """...and as its outputs: tool names, list numbers and outcomes (the developer log's view, no catalog data)."""
    return rank_run.to_dict()


@traceable(name="ranking_agent", run_type="chain", tags=["metadata_only"], process_inputs=_traced_inputs,
           process_outputs=_traced_outputs)
def run(model, registry: ToolRegistry, context: ToolContext, job: RankJob, max_rounds: int = MAX_ROUNDS) -> RankRun:
    """model -> tool calls -> observations -> model ..., until `finish_ranking` or a limit. Tracing is off for the
    model and tool calls (the results' names and years are in them); the run itself is traced with metadata only."""
    from langsmith import tracing_context

    context.services["ranking"] = job
    offered = [n for n in RANKING_AGENT_TOOLS
               if not (n == "compare_with_photo" and job.photos is None)
               and not (n == "search_free_pictures" and job.find_pictures is None)]
    tools = registry.offered(context, offered)
    rank_run = RankRun(tools_offered=[t.name for t in tools])
    if "finish_ranking" not in rank_run.tools_offered:
        rank_run.outcome = "skipped"
        return rank_run
    bound = model.bind_tools(tools)
    messages = [SystemMessage(prompts.RANKING_AGENT), HumanMessage(brief(job, "compare_with_photo" in offered))]
    turn = budget.current()
    with tracing_context(enabled=False):
        for _ in range(max_rounds):
            if turn is not None:
                try:
                    turn.charge("model_calls")
                except budget.BudgetExhausted:
                    rank_run.outcome = "budget_exhausted"
                    return rank_run
            try:
                reply: AIMessage = bound.invoke(messages)
            except Exception as error:
                log.warning("ranking model failed: %s", type(error).__name__)
                rank_run.outcome = "provider_error"
                return rank_run
            rank_run.model_calls += 1
            messages.append(reply)
            if not reply.tool_calls:
                rank_run.outcome = "no_decision"
                return rank_run
            for call in reply.tool_calls:
                try:
                    if call["name"] not in rank_run.tools_offered:  # only the tools of this step
                        raise ToolRefused(call["name"], "not a tool of the ranking step")
                    if job.order is not None:
                        raise ToolRefused(call["name"], "the ranking is finished")
                    observation, status = registry.call(call["name"], call.get("args") or {}, context), "ok"
                except ToolRefused as error:
                    observation, status = {"refused": error.reason}, "refused"
                except Exception as error:
                    log.warning("ranking tool %s failed: %s", call["name"], type(error).__name__)
                    observation, status = {"error": type(error).__name__}, "error"
                rank_run.steps.append({"tool": call["name"], "numbers": _numbers_of(call.get("args")),
                                       "outcome": status})
                messages.append(ToolMessage(json.dumps(observation, ensure_ascii=False, default=str),
                                            tool_call_id=call["id"], name=call["name"],
                                            status="success" if status == "ok" else "error"))
            if job.order is not None:
                rank_run.outcome = "ranked"
                return rank_run
    rank_run.outcome = "round_limit"
    return rank_run


def brief(job: RankJob, photo: bool) -> str:
    """What the model ranks: the customer's words and photo readings (ours), and per result its number, name,
    years and catalogue number (allowed for the model; nothing else of the record)."""
    c = job.criteria
    said = {k: v for k, v in {
        "countries": [countries.name_of(code) for code in c.countries], "value": c.denomination,
        "currency": c.currency, "years": [c.year_from, c.year_to], "era": c.era,
        "sides": [s.model_dump(exclude_defaults=True) for s in c.sides]}.items() if v and v != [None, None]}
    readings = [{k: r.get(k) for k in ("side", "country", "denomination", "year_from", "year_to", "features",
                                        "colors", "inscriptions") if r.get(k)} for r in job.readings]
    results = []
    for ref in job.refs:
        item = job.items[ref.number]
        number = item.catalog_ids.pick if job.kind == "banknote" else item.catalog_ids.krause
        results.append({"number": ref.number, "name": item.title, "years": item.years,
                        **({"catalogue_number": number} if number else {}), "numista": ref.numista_id})
    return json.dumps({"item": job.kind, "customer_said": said, "photo_readings": readings,
                       "customer_photo_available": photo, "results_in_current_order": results,
                       "reasons_you_may_give": list(REASONS)}, ensure_ascii=False, default=str)


def _numbers_of(args: dict | None) -> list[int]:
    args = args or {}
    if "ranking" in args:
        return [e.get("number") for e in args["ranking"] if isinstance(e, dict)][:12]
    if "number" in args:
        return [args["number"]]
    return [n for n in args.get("numbers") or [] if isinstance(n, int)][:12]
