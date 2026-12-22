"""The ranking step: after the catalog search, our model orders the shown results with tools; the server decides
what the tools may do and what the reasons may say.

The model gets the customer's objective (`SearchObjective`: identify one item, a theme, a catalogue number; themes
and how firm each fact is), their description (with what the photos showed, already applied to it: our own data) and,
for each shown catalog result, its list number, name, years and Pick or KM number (the site owner's decision, D27:
these may go to the model; nothing else of the catalog record does, not even the Numista N# or link). Tools
(`compare_with_photo` and `score_parameters` are first run by the program for all results, and their labels are
part of the model's brief; the model may call them again):
- `compare_with_photo`: our local feature matching of the customer's photo with each result's catalog picture
  (app/agent/picture_check.py): a verdict per result, the same design, another design, inconclusive or not compared
  (the catalog picture is downloaded into memory and dropped). Matched points go to the model only with a
  same-design verdict: below it they are noise, and an inconclusive result is no evidence either way;
- `score_parameters`: how each result fits what the customer said and the photo showed (country, face value,
  currency, years, design words, colours): our own labels and numbers, never the catalog text;
- `search_free_pictures`: the model writes Wikimedia Commons searches for one result (its name, years, catalogue
  number); files that fit the result by name are checked against the catalog picture (locally) or the customer's
  photo (our vision model) and shown with their licence;
- `finish_ranking`: the order, with reasons from a fixed list.

The server checks the answer: every shown result keeps its place in the list (the model only orders them), and a
reason stays only when a tool's result supports it ("closest to your photo" needs a same-design verdict; when
identifying one item, a free picture found is no evidence that a result is the customer's). The model and
tool calls run with LangSmith tracing off (the results' names and years are in them); LangSmith gets one
metadata-only run, `ranking_agent` (counts, tool names, list numbers, outcomes, time), and the developer log the
tools, their outcomes and the order only. Model calls, tool calls, picture searches and downloads count against the turn's
budget; a failure keeps the list in its earlier order.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from collections.abc import Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

from app.agent import countries, picture_check, pictures, prompts
from app.agent.catalog import words, years_overlap
from app.agent.schemas import Identification, ItemDetails, Picture, ResultRef, SearchCriteria
from app.domain.denomination import compare_denominations, face_value, same_unit, unit_of, unit_of_record
from app.domain.objective import SearchMode, SearchObjective
from app.domain.ranking import Code
from app.services import budget
from app.tools.builtin import RANKING_AGENT_TOOLS
from app.tools.registry import ToolContext, ToolRefused, ToolRegistry, known_tool, listed_numbers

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
PHOTO_REASONS = ("closest_to_photo", "looks_like_photo", "differs_from_photo", "no_picture_to_compare")
CLOSEST_MARGIN = 0.02
# Our labels of the required themes (ResultRef.theme_status), as RANK_THEMATIC explains them; else "unverified".
THEME_LABELS = {label: label for label in ("verified", "not_found", "hypothesis", "reference")}
# What the customer wants, for the prompt; any other mode is ranked as an identification.
TASKS = {SearchMode.THEMATIC_SEARCH: "RANK_THEMATIC", SearchMode.CATALOG_LOOKUP: "RANK_LOOKUP"}  # names in prompts.py


@dataclass
class RankJob:
    """One ranking run: the shown catalog results and what the tools found about them (our own data)."""

    kind: str
    chat_id: str
    refs: list[ResultRef]  # shown catalog results, in the order presented
    items: dict[int, ItemDetails]  # by list number (short-term memory; never given to the model)
    criteria: SearchCriteria
    candidates: list[Identification] = field(default_factory=list)
    objective: SearchObjective = field(default_factory=SearchObjective)  # the search mode, themes, field statuses
    photos: Callable[[], list] | None = None  # the customer's photos as keypoints (lazy; None: nothing to compare)
    photo_kept: bool = False  # a customer photo exists, also when it cannot be compared here (photos None)
    picture_score: Callable[[list, list[str]], dict] | None = None  # (photo keypoints, catalog links) -> score
    find_pictures: Callable[[list[str], list[str]], list[Picture]] | None = None  # Commons: searches, prefixes
    pictures_check: Callable[[list[Picture], list[str]], tuple[list[Picture], str]] | None = None
    photo_check: Callable[[str, list[Picture], str], tuple[list[Picture], str]] | None = None
    photo_identification: bool = False  # one item identified by its photo: the photo's design guards the order
    identifying: bool = False  # one item identified (not a thematic list): a free picture found is no evidence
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
            raise ToolRefused(tool, f"not in the list: {unknown}; the list has {sorted(self.items)}", "not_in_list")
        return list(dict.fromkeys(numbers)) or sorted(self.items)

    def compare_with_photo(self, numbers: list[int]) -> dict:
        numbers = self._numbers("compare_with_photo", numbers)
        if self.photos is None or self.picture_score is None:
            raise ToolRefused("compare_with_photo", "this search has no customer photo", "no_customer_photo")
        if not picture_check.available():
            raise ToolRefused("compare_with_photo", "the photo comparison is not available on this server",
                              "photo_comparison_unavailable")
        if self._signatures is None:
            self._signatures = self.photos()
        if not self._signatures:  # kept, but no usable keypoints (too plain, too small or not readable)
            raise ToolRefused("compare_with_photo", "the customer's photos have too little detail to compare",
                              "photo_unreadable")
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
                out.append({"number": number, "photo": picture_check.NOT_COMPARED, "why": "download budget used up"})
                continue
            result = self.photo_scores[number]
            verdict = _verdict(result)
            out.append({"number": number, "photo": verdict,
                        **({"matched_points": result["points"]} if verdict == picture_check.SAME else {}),
                        **({"why": result["why"]} if result.get("why") else {})})
        return {"results": out, "scale": f"{picture_check.SAME}: the photo shows this result's printed design (another "
                f"issue of one design matches too; more matched points = closer); {picture_check.DIFFERENT}: another "
                f"design; {picture_check.INCONCLUSIVE}: no evidence either way (the catalog picture is too small or "
                f"too few points agree), never a reason to move a result; {picture_check.NOT_COMPARED}: nothing to "
                "compare. Strong evidence: put results of another design after those of the same design."}

    def score_parameters(self, numbers: list[int]) -> dict:
        numbers = self._numbers("score_parameters", numbers)
        for number in numbers:
            self.parameters.setdefault(number, self._fit(self.items[number], self._claim(number)))
        return {"results": [{"number": n, **self.parameters[n]} for n in numbers],
                "note": "unknown: nothing to compare (the customer did not say, or the catalog summary lacks it)"}

    def search_free_pictures(self, number: int, queries: list[str], prefixes: list[str] | None = None) -> dict:
        [number] = self._numbers("search_free_pictures", [number])
        if self.find_pictures is None:
            raise ToolRefused("search_free_pictures", "picture search is off", "picture_search_off")
        clean = lambda texts: [" ".join(t.split())[:80] for t in texts or [] if t and t.strip()][:MAX_QUERIES]  # noqa: E731
        asked, starts = clean(queries), clean(prefixes)
        turn = budget.current()
        if turn is not None:  # searches and prefix lookups count alike
            room = max(0, turn.remaining("picture_queries"))
            asked = asked[:room]
            starts = starts[:max(0, room - len(asked))]
            if not (asked or starts):
                raise ToolRefused("search_free_pictures", "picture search budget of this message used up",
                                  "picture_budget")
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
            raise ToolRefused("finish_ranking", "the ranking is already finished", "already_finished")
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
        """One item identified by its photo: the model's order stands, within two guards from our own evidence.
        Facts: a result that breaks more of the customer's facts (country, face value, currency, years) never stays
        before one that breaks fewer (a stable sort: among equals the model's order is kept); a fact the customer is
        unsure of or only prefers cannot be broken (`_conflicts`). Design: a result of
        another design (few matched points) never stays before one of the photo's design that breaks no more facts;
        a result not compared is unknown and keeps its place; results of the photo's design keep the model's order
        among themselves (one design is printed in several years). Without a comparison only the facts guard
        applies: the model's order (built, for example, on the years the other side showed) is never replaced by a
        local order just because no photo comparison ran."""
        order = sorted(order, key=self._conflicts)
        if not self.photo_scores:
            return order

        def design(number: int) -> str | None:
            verdict = _verdict(self.photo_scores.get(number, {}))
            return {picture_check.SAME: "same", picture_check.DIFFERENT: "other"}.get(verdict)

        conflicts = self._conflicts
        # Only results with a design verdict move, and only within their own places: the others keep theirs.
        slots = [i for i, n in enumerate(order) if design(n) is not None]
        judged = [order[i] for i in slots]
        for same in [n for n in judged if design(n) == "same"]:
            at = judged.index(same)
            other = next((i for i, n in enumerate(judged[:at]) if design(n) == "other"
                          and conflicts(n) >= conflicts(same)), None)
            if other is not None:
                judged.insert(other, judged.pop(at))
        for slot, number in zip(slots, judged):
            order[slot] = number
        return order

    def _conflicts(self, number: int) -> int:
        """How many of the customer's facts a result breaks: our own labels (no request), the tool's or computed the
        same way. A field they are unsure of or only prefer (`SearchObjective.soft_fields`) is a hint, never broken.
        The unit of a stated face value ("10 hryven") is in both the face value's and the currency's label, so with
        one of the two soft the other is judged by its own words only."""
        c, item, soft = self.criteria, self.items[number], self.objective.soft_fields()
        claim = self._claim(number)
        fit = self.parameters.get(number) or self._fit(item, claim)
        value, currency = fit["face_value"] == "conflict", fit["currency"] == "different"
        if "currency" in soft:  # the amount alone
            value = value and face_value(c.denomination) != face_value(item.denomination or item.title)
            currency = False
        elif "denomination" in soft:  # the currency they named apart from the face value
            currency = same_unit(c.currency, unit_of_record(item.denomination, item.title),
                                 claim.unit_aliases if claim else (), record=True) is False
        return sum((fit["country"] == "conflict" and "country" not in soft, value and "denomination" not in soft,
                    currency, fit["years"] == "outside" and "period" not in soft))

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
        # The customer's facts only: our model's hypothesis is linked to this very record, so comparing the record
        # with it would confirm the hypothesis by itself (e.g. "face_value_fits" for notes of four different values
        # when the customer gave none). The hypothesis only helps to read the record's unit.
        aliases = claim.unit_aliases if claim else ()
        theirs = unit_of_record(item.denomination, item.title)
        value = compare_denominations(c.denomination, item.denomination or item.title, aliases,
                                      our_unit=unit_of(c.denomination), their_unit=theirs) if c.denomination else None
        unit = same_unit(unit_of(c.denomination) or c.currency, theirs, aliases, record=True) \
            if (c.denomination or c.currency) else None
        overlap = years_overlap(item.years, c.year_from, c.year_to or c.year_from) \
            if (c.year_from or c.year_to) else None
        described = [s for side in c.sides for s in (*side.features, *side.inscriptions)]
        colours = {w for side in c.sides for colour in side.colors for w in words(colour)}
        catalog_words = words(f"{item.obverse} {item.reverse} {item.short_description}") \
            if item.record == "full" else set()
        design = None
        wanted = words(" ".join(described))
        if wanted and catalog_words:
            design = round(len(wanted & catalog_words) / len(wanted), 2)
        # What the customer described (an inscription, a motif) cannot be checked in a catalog summary: say so.
        details = None if not wanted else "checked" if catalog_words else "not_checkable_in_summary"
        colour = round(len(colours & catalog_words) / len(colours), 2) if colours and catalog_words else None
        return {"country": country,
                "face_value": value or "unknown",
                "currency": {True: "same", False: "different", None: "unknown"}[unit],
                "years": {True: "fit", False: "outside", None: "unknown"}[overlap],
                "design_words_found": design, "described_details": details, "colours_found": colour,
                "catalog_check_score": item.match.score, "catalog_evidence": item.match.evidence[:8]}

    def _supported(self, number: int, reason: str) -> bool:
        if reason not in REASONS:
            return False
        photo = self.photo_scores.get(number, {})
        verdict = _verdict(photo) if number in self.photo_scores else None
        fit = self.parameters.get(number, {})
        compared = [s for s in self.photo_scores.values() if _verdict(s) != picture_check.NOT_COMPARED]
        same_points = [s.get("points") or 0 for s in compared if _verdict(s) == picture_check.SAME]
        same = verdict == picture_check.SAME
        return {
            # Only a result of the photo's design can be the closest (by points among those of the same design), and
            # only among others compared.
            "closest_to_photo": same and len(compared) > 1
            and (photo.get("points") or 0) >= max(same_points) - CLOSEST_MARGIN * picture_check.FULL_SCORE,
            "looks_like_photo": same,
            # Only a comparison that could show another design (a large enough catalog picture), not few points.
            "differs_from_photo": verdict == picture_check.DIFFERENT,
            "no_picture_to_compare": verdict == picture_check.NOT_COMPARED,
            "face_value_fits": fit.get("face_value") == "match",
            "currency_fits": fit.get("currency") == "same",
            "currency_differs": fit.get("currency") == "different",
            "years_fit": fit.get("years") == "fit",
            "years_differ": fit.get("years") == "outside",
            "country_fits": fit.get("country") in ("match", "related"),
            "design_fits": (fit.get("design_words_found") or 0) >= 0.3,
            "design_differs": fit.get("design_words_found") == 0,
            "colours_fit": (fit.get("colours_found") or 0) >= 0.5,
            # A picture for the card: when identifying one item it says nothing about which result is the customer's.
            "free_picture_found": bool(self.found_pictures.get(number)) and not self.identifying,
        }[reason]


def _verdict(result: dict) -> str:
    """A comparison's verdict (app/agent/picture_check.py); a result without one was not compared."""
    return result.get("verdict") or picture_check.NOT_COMPARED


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
def run(model, registry: ToolRegistry, context: ToolContext, job: RankJob, max_rounds: int = MAX_ROUNDS) -> RankRun:  # noqa: C901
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
    # Our own local checks are run by the program for all results before the first model round (the model would
    # otherwise spend a round on each); the brief carries their labels and the model decides with them.
    checks = {}
    comparison = "not_available"
    for name in ("compare_with_photo", "score_parameters"):
        if name in rank_run.tools_offered:
            try:
                checks[name] = registry.call(name, {"numbers": []}, context).get("results")
                rank_run.steps.append({"tool": name, "numbers": [], "outcome": "ok", "by": "program"})
            except ToolRefused as error:
                rank_run.steps.append({"tool": name, "numbers": [], "outcome": "refused", "reason": error.code,
                                       "by": "program"})
                if name == "compare_with_photo":  # it stays refused for this run (an unreadable photo, no OpenCV)
                    comparison = "failed"
                    tools = [t for t in tools if t.name != name]
                    rank_run.tools_offered.remove(name)
    if "compare_with_photo" in checks:
        comparison = "done"
    bound = model.bind_tools(tools)
    reasons = applicable_reasons(job, photo=comparison == "done",
                                 free_pictures="search_free_pictures" in rank_run.tools_offered)
    task = getattr(prompts, TASKS.get(job.objective.mode, "RANK_IDENTIFY"))
    messages = [SystemMessage(prompts.RANKING_AGENT.format(task=task)),
                HumanMessage(brief(job, comparison, reasons, checks))]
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
                        raise ToolRefused(call["name"], "not a tool of the ranking step", "not_offered")
                    if job.order is not None:
                        raise ToolRefused(call["name"], "the ranking is finished", "already_finished")
                    code = None
                    observation, status = registry.call(call["name"], call.get("args") or {}, context), "ok"
                except ToolRefused as error:
                    observation, status, code = {"refused": error.reason}, "refused", error.code
                except Exception as error:
                    log.warning("ranking tool %s failed: %s", known_tool(call["name"], registry.names()),
                                type(error).__name__)
                    observation, status, code = {"error": type(error).__name__}, "error", None
                rank_run.steps.append({"tool": known_tool(call["name"], registry.names()),
                                       "numbers": listed_numbers(call.get("args")),
                                       "outcome": status, **({"reason": code} if code else {})})
                messages.append(ToolMessage(json.dumps(observation, ensure_ascii=False, default=str),
                                            tool_call_id=call["id"], name=call["name"],
                                            status="success" if status == "ok" else "error"))
            if job.order is not None:
                rank_run.outcome = "ranked"
                return rank_run
    rank_run.outcome = "round_limit"
    return rank_run


def applicable_reasons(job: RankJob, photo: bool, free_pictures: bool) -> list[str]:
    """The reason codes the model is offered: without those no tool call of this run could support (photo reasons
    without a photo comparison; a free picture when picture search is off or one item is identified). Whether a
    reason holds for a result is decided at the end only (`RankJob._supported`)."""
    return [r for r in REASONS if (photo or r not in PHOTO_REASONS)
            and (r != "free_picture_found" or (free_pictures and not job.identifying))]


def brief(job: RankJob, comparison: str, reasons: list[str], checks: dict | None = None) -> str:
    """What the model ranks: the customer's objective and description (ours; photo readings are already applied to
    it), and per result its list number, name, years and Pick or KM number (allowed for the model; nothing else of
    the record, no N#), with our own label of the required themes. comparison: of the customer's photo, if there is
    one: done, failed (cannot succeed in this run) or not_available (not offered here)."""
    photo = job.photo_kept or job.photos is not None
    c = job.criteria
    objective = {k: v for k, v in job.objective.summary().items() if v and k not in ("asked", "asked_before")}
    said = {k: v for k, v in {
        "place": c.place_text, "countries": [countries.name_of(code) for code in c.countries],
        "regions": [countries.name_of(code) for code in c.regions],
        "excluded_countries": [countries.name_of(code) for code in c.excluded_countries],
        "value": c.denomination, "currency": c.currency, "years": [c.year_from, c.year_to],
        "approximate_years": c.approximate_years, "era": c.era, "catalogue_number": c.catalog_number,
        "material": c.material, "category": c.category, "other": c.other,
        "sides": [s.model_dump(exclude_defaults=True) for s in c.sides]}.items() if v and v != [None, None]}
    themed = job.objective.mode == SearchMode.THEMATIC_SEARCH and bool(job.objective.required_themes())
    results = []
    for ref in job.refs:
        item = job.items[ref.number]
        number = item.catalog_ids.pick if job.kind == "banknote" else item.catalog_ids.krause
        results.append({"number": ref.number, "name": item.title, "years": item.years,
                        **({"catalogue_number": number} if number else {}),
                        **({"theme": THEME_LABELS.get(ref.theme_status, "unverified")} if themed else {}),
                        **({"shows_excluded_theme": True} if Code.THEME_EXCLUDED in item.match.evidence else {})})
    return json.dumps({"item": job.kind, "objective": objective, "customer_said": said,
                       "customer_photo_available": photo, **({"photo_comparison": comparison} if photo else {}),
                       "results_in_current_order": results,
                       **({"local_checks": checks} if checks else {}),
                       "reasons_you_may_give": reasons}, ensure_ascii=False, default=str)
