"""What the customer reads: the fixed replies, questions, labels and the small builders of a result list's
intro and footer. No model sees these as instructions (the prompts are in app/agent/prompts.py). English only.
"""

from app.agent.state import ReadState

WELCOME = (
    "Hi! I help you find a banknote or a coin. What are you looking for?\n\n"
    "Please note: I only search for items as they were officially issued, not for misprints or other printing defects."
)

ASK_ERA = "A {kind}. Is it modern (issued in the last 25 years) or historical? Choose below, or choose Unknown."

ASK_PHOTOS = (
    "Please add one or two photos of the {kind} below: ideally the front and the back. Then press **Send photo**."
)

ASK_PHOTOS_OR_DESCRIPTION = (
    "Please show me the {kind}, describe it, or do both. Add one or two photos below (ideally the front and the back), "
    "and write anything you know: the country, face value, year, colors, words printed on it and what is shown. Leave "
    "out what you are not sure of."
)

PHOTOS_UNREADABLE = (
    "I could not use these photos: {reasons}. Please try again with a sharp, well-lit photo of the whole {kind}, or "
    "describe it in words instead."
)

# Photos and words sent together, when one of them could not be used or they disagree.
PHOTOS_LEFT_OUT = "I could not use the photos ({reasons}), so I go by your description."
TEXT_LEFT_OUT = (
    "I could not use your text as a description, so I go by the photos only. You can add details at any time, in English."
)
PHOTO_LEFT_OUT = "I go by your description, not by the photo that looks like **{seen}**."
PHOTO_YEARS_LEFT_OUT = "The photo looks like {seen}. I go by your years."
_DISPUTED = {"country": "Country", "denomination": "Face value", "currency": "Currency", "period": "Year"}


def photo_conflict(disputed: list[tuple[str, str, str]]) -> str:
    """Which is right? disputed: (field, what the photo shows, what the customer wrote)."""
    lines = [f"**{_DISPUTED[field]}:** {shown} in the photo, {wrote} in your description" for field, shown, wrote in disputed]
    return "\n".join(["The photo and your description do not agree:", *lines,
                      "Which is right, the photo or your description? You can also write the correct details."])


ASK_DESCRIPTION = (
    "Please describe the {kind} in your own words. Anything you know helps: the country, face value, year, colors, "
    "words printed on it and what is shown. You can describe one side or both; leave out what you are not sure of."
)

ASK_PERIOD = (
    "Do you know roughly when this {kind} is from? Choose below, or type the years. An approximate period is fine, "
    "for example \"the 1970s\" or \"around 1900\"."
)

ASK_YEARS = (
    "Roughly when is it from? An approximate period is fine, for example \"the 1970s\", \"around 1900\" or "
    "\"early 20th century\". If you don't know, just say so."
)

OFF_TOPIC = "I can only help with finding a banknote or a coin. Please describe the {target} you are looking for."

# A model call failed or gave no usable answer: nothing the customer said or found is lost.
ANALYSIS_FAILED = (
    "Sorry, I couldn't read your message just now. Everything so far is kept: please send it again in a moment."
)

QA_FAILED = "Sorry, I couldn't answer that just now. Everything so far is kept: please ask again in a moment."

NOT_ENGLISH = "Sorry, I work in English only. Please write your message in English."

DEFECT_NOTICE = (
    "Just so you know: I only search for banknotes and coins as they were officially issued. Misprints and other "
    "printing defects are not covered, so I'll look for the regular version."
)

NEW_CHAT = "This chat is about the {kind} you are looking for. To search for a different one, please start a **new chat**."

SEARCH_FAILED = (
    "Sorry, the catalog is not available right now, so I couldn't search. Please send your message again in a "
    "moment."
)

NO_RESULTS = (
    "I couldn't find a {kind} that matches this description. Could you check the details or add something "
    "different, for example another year or what is shown on the other side?"
)

RESULTS_INTRO = ("I found {count} {kind}s that fit what you described. Open **More details** on any of them to read "
                 "more:")

RESULTS_INTRO_ONE = "I found one {kind} that fits what you described. Open **More details** to read more:"

RESULTS_FOOTER = (
    "The whole list is saved in your **Found** list. If you know which one is yours, press **Confirm match** under "
    "it (or tell me), and only that one stays there. Ask me anything about them, or tell me what is different and "
    "I'll search again."
)

# The two answers to a result (identification): it is the customer's item, or it is not.
MINE_LABEL = "Confirm match"
NOT_MINE_LABEL = "Not this one"

RESULTS_FOOTER_ONE = (
    "It is saved in your **Found** list. If it is not yours, press **Not this one** (or tell me what is "
    "different), and I'll help you search again."
)

NOT_MINE = (
    "Noted: it is not yours, so I have removed it from your **Found** list and won't suggest it again in this chat. "
    "To search again, tell me what is different or what I may have missed, for example:\n"
    "- the country or the issuing bank, as written on it;\n"
    "- the value and the year;\n"
    "- the colours, and what is shown on the front and on the back;\n"
    "- a catalogue number (Pick or KM), if you know it."
)

NOT_MINE_MORE = (
    "Or press **One more search** under the list: I'll try another country or catalogue number I considered."
)

MINE_SAVED = (
    "Confirmed: {names}. Your **Found** list now keeps just that. Ask me anything about it, press **History** for "
    "its story, or tell me if it is not right after all."
)

MINE_SAVED_GOALS = "Confirmed: {names}. Your **Found** list now keeps just that."

WHICH_IS_YOURS = "Which one is yours? Press **Confirm match** under it, or tell me its number ({numbers})."

WHICH_OF_THESE = ("{count} items on the list fit **{what}**: {numbers}. Which one do you mean? Tell me its number, or "
                  "a detail that sets it apart, such as the year.")

MAY_BE_THIS = ("Number {number} may be the one, but I can't check that it fits **{what}**, so I haven't chosen it. "
               "If it is yours, tell me its number.")


def listed_numbers(numbers: list[int]) -> str:
    """"number 3", "numbers 1, 2 and 4"."""
    if len(numbers) == 1:
        return f"number {numbers[0]}"
    return f"numbers {', '.join(map(str, numbers[:-1]))} and {numbers[-1]}"


def pick_conflict(latest: list[int], now: str, before: str, earlier: list[int]) -> str:
    """A detail that picks an item which contradicts what the customer said before."""
    one = len(latest) == 1
    text = (f"{listed_numbers(latest).capitalize()} {'fits' if one else 'fit'} **{now}**, but "
            f"{'contradicts' if one else 'contradict'} what you told me before: **{before}**.")
    if earlier:
        text += f" {listed_numbers(earlier).capitalize()} {'fits' if len(earlier) == 1 else 'fit'} that."
    return text + " I haven't chosen any. Which one do you mean? Tell me its number, or which of these details is right."

EXPIRED = ("(The catalog details are only kept while the chat is active. Without them, names and years shown are our "
           "AI's estimate. Open **More details** to see an item's catalog details again.)")

FINISH = "Glad I could help! The result is saved in your **Found** list. Start a new chat to search for another one."

OVERVIEW_INTRO = (
    "{kinds} of the **{currency}** ({country}, {years}): {shown} examples from the lowest to the highest value. Open "
    "**More details** on any of them to read more:"
)


# A question about several currencies ("what has Ukraine used since independence?").
HISTORY_LIST = "The currencies in the order they were used (our AI's knowledge, not checked in the catalog):"

HISTORY_INTRO = ("Here are {shown} {kinds} of them from the catalog, in the same order. Open **More details** on any of "
                 "them to read more:")

HISTORY_MISSING = ("The catalog page I looked at shows no {kinds} of the {currencies}. Ask for that currency by name and "
                   "I'll look for them.")

HISTORY_NOTHING = ("I found no {kinds} of them on the catalog page I looked at. Ask for one of these currencies by name "
                   "and I'll look for it.")


def these_currencies(footer: str) -> str:
    """An overview's footer for several currencies."""
    return footer.replace("for this currency and period", "for these currencies and years")


# Scope in counts we actually have (the items on the catalog page we got), never a collection size.
OVERVIEW_FOOTER = (
    "These are {shown} of the {count} {kinds_lower} the catalog listed for this currency and period; they are saved "
    "in your **Found** list. Ask for the others, tell me a period, a face value or what is shown to narrow it down, "
    "or describe your {kind} and I'll look for it."
)

OVERVIEW_FOOTER_PAGE = (
    "These are {shown} of the {count} {kinds_lower} on one catalog page; the catalog has more for these years, so "
    "this is not the whole collection. They are saved in your **Found** list. Ask for the others, or tell me a "
    "narrower period, a face value or what is shown."
)

CATALOG_PAUSED = (
    "Catalog lookups are paused right now (our request allowance is used up or the catalog asked us to slow down). "
    "I can still help with what I know: ask about the currency or the item, and try a catalog search later."
)

CATALOG_BUDGET = (
    "I have used this message's catalog lookup. Press **One more search** to look once more, or tell me more details."
)

MORE_SEARCH_OFFER = (
    "Not there? I can do **one more catalog search** with another country or catalogue number I considered: press "
    "**One more search**."
)

NO_MORE_SEARCHES = (
    "I have no other catalog search to try for this description. Tell me more details (country, value, years or "
    "what is shown) and I'll search again."
)

RESULTS_WEAK = "None of these fits everything you described: check the details, or tell me what is different."

OVERVIEW_NEED_PLACE = "Which country's currency would you like to see? For example \"the Ukrainian karbovanets\"."

OVERVIEW_NOTHING = (
    "I couldn't find {kinds_lower} of that currency in the catalog. Could you tell me the country and roughly the "
    "years it was used?"
)

AMBIGUOUS_ISSUER = (
    "**{title}**: {text}\n\n(Source: {source})\n\nWhich country is your note from, or what else is printed on it "
    "(the currency, a year, a city)? Then I'll look it up."
)

LOCAL_ONLY = (
    "**Local-only mode:** catalog lookups are switched off in Settings, so I haven't searched Numista."
)

LOCAL_ONLY_NOTES = "From our reference notes:"

LOCAL_ONLY_NOTHING = "Switch the Numista catalog on in Settings to look it up there."


# --- Dialogue policy: fixed, field-specific questions (no LLM call) -----------------------------------------------
QUESTIONS = {
    ("country", "identification"): "Which country is the {kind} from? If you're not sure, the script or a word "
                                   "printed on it helps too.",
    ("country", "thematic_search"): "Are you interested in {kind}s from a particular country or region, or "
                                    "worldwide?",
    ("country", "currency_overview"): "Which country's currency would you like to see? For example \"the "
                                      "Ukrainian karbovanets\".",
    ("country", "catalog_lookup"): "Which country is that catalogue number from? A number alone is not unique.",
    ("denomination", "identification"): "What is the face value (the number) on it? If you don't know, just say so.",
    ("theme", "identification"): "What is shown on it, for example a portrait, a building or an animal?",
    ("theme", "thematic_search"): "What should the {kind}s show, for example an animal, a vehicle, a building or a "
                                  "person?",
    ("colors", "identification"): "What are its main colours?",
}


def question_for(field: str, mode, kind: str) -> str:
    text = QUESTIONS.get((field, str(mode))) or QUESTIONS.get((field, "identification")) or \
        "What else can you tell me about it?"
    return text.format(kind=kind)


def more_details(kind: str, missing: list[str]) -> str:
    """The question for more details when our model could not write one. missing: SearchCriteria.missing()."""
    if not missing:
        return f"What else do you remember about the {kind}? Any detail helps."
    return f"What else can you tell me about the {kind}? Most useful now: {' or '.join(missing[:2])}."


ACKNOWLEDGE = ("Noted. I'm keeping your search as it is: {objective}. Nothing new to look up, so I haven't used "
               "another catalog search. Tell me something more specific (a country, a period, a value or what it "
               "shows) to narrow it down, or ask me about the list.")

INSUFFICIENT = ("I don't have enough to search the catalog usefully yet: a search needs at least a country, something "
                "printed on the {kind} (a word, a number, a name) or what it shows. If you can read any text on it, "
                "even in another script, tell me exactly what it says.")

UNCONFIRMED = ("I looked in the catalog, but {returned} be linked to what you are looking for ({what}), so I'm "
               "not listing {them} as {matches}. Say **show the others** to see {them} anyway (no extra lookup), or "
               "tell me more.")


NEAR_MISSES = ("I looked in the catalog, but the closest {items} not fit what you told me ({conflicts}), so I'm not "
               "listing {them} as {matches}. Say **show the others** to see {them} anyway (no extra lookup), or tell "
               "me more.")


CURRENCY_ONLY_A_HINT = (
    "You corrected the country, so I no longer require **{currency}** from your earlier description: it is only a hint now. "
    "If it is printed on yours, tell me."
)

OTHER_CURRENCY = ("Our AI knows this {kind} only in **{known}**, not in **{stated}** (its own knowledge, not verified). Please "
                  "check the currency or the country.")


def currency_hint(state: ReadState) -> str:
    """After a corrected country: what became of the currency named before. Empty in every other turn."""
    from app.services.dialogue import CURRENCY_ONLY_A_HINT as CODE

    currency = (state.get("criteria") or {}).get("currency")
    codes = ((state.get("dialogue") or {}).get("turn") or {}).get("codes") or []
    return CURRENCY_ONLY_A_HINT.format(currency=currency) if currency and CODE in codes else ""


def unconfirmed(count: int, what: str, conflicts: list[str] | None = None) -> str:
    """UNCONFIRMED for one or several returned items. conflicts: what does not fit, when every one of them contradicts
    the customer."""
    if conflicts:
        one = count == 1
        return NEAR_MISSES.format(items="record does" if one else "records do", them="it" if one else "them",
                                  matches="a match" if one else "matches", conflicts=", ".join(conflicts))
    if count == 1:
        return UNCONFIRMED.format(returned="the one item it returned could not", them="it", matches="a match",
                                  what=what)
    return UNCONFIRMED.format(returned=f"none of the {count} items it returned could", them="them",
                              matches="matches", what=what)

NOTHING_ELSE_ON_PAGE = "There are no other items from the last catalog lookup to show."

CONSIDERED_INTRO = ("The other items from the same catalog lookup. None of them is a confirmed match: they could not be "
                    "linked to your description, or something you told me does not fit:")

MORE_FITTING = ("{count} more from the same search fit{s} your description too: say **show the others** to see {them} (no "
                "extra lookup).")

MORE_FITTING_INTRO = "More from the same catalog lookup that fit your description:"

CONSIDERED_FOOTER = "Press **Save to Found** on any you want to keep, or tell me more to search again."

SAVE_LABEL = "Save to Found"

SAVED_TO_FOUND = "Saved to your **Found** list: {names}. Ask me about {them}, or save others too."

WITHOUT_CATALOG = {
    "insufficient_information": "I haven't searched the catalog: there isn't enough yet to make a lookup useful.",
    "answered_from_knowledge": "I haven't needed a catalog lookup for this.",
    "no_plausible_candidates": ("I don't know of specific {kind}s showing {themes}{place} that I could check in the "
                                "catalog, and its summaries cannot show what is depicted, so a lookup would only "
                                "list unrelated {kind}s. I haven't used a catalog search."),
    "catalog_cannot_verify_theme": ("A catalog lookup cannot verify what is shown on the {kind}s (its summaries "
                                    "have no design descriptions), so I haven't used one."),
    "no_safe_fallback": ("I couldn't decide on a useful catalog search this time, so I haven't used one. Tell me a "
                         "bit more (a country, a value or a word printed on it)."),
    "catalog_off": "Catalog lookups are switched off in Settings.",
}


def describe_objective(objective, criteria, kind: str, name_of) -> str:
    """The search in our own words: '{kind}s showing a cow, from India, any denomination'."""
    parts = []
    themes = objective.required_themes()
    if str(objective.mode) == "thematic_search":
        parts.append(f"{kind}s showing {' and '.join(themes) or 'your theme'}")
    elif str(objective.mode) == "currency_overview":
        parts.append(f"{kind}s of a currency in general")
    else:
        parts.append(f"one {kind}" + (f" showing {' and '.join(themes)}" if themes else ""))
    if criteria.countries:
        parts.append("from " + ", ".join(name_of(c) for c in criteria.countries))
    elif objective.statuses.get("country") in ("unrestricted", "unknown"):
        parts.append("any country")
    if objective.excluded_themes():
        parts.append("not " + ", ".join(objective.excluded_themes()))
    if criteria.denomination:
        parts.append(f"value {criteria.denomination}")
    elif objective.statuses.get("denomination") == "unrestricted":
        parts.append("any value")
    if criteria.year_from or criteria.year_to:
        parts.append(f"{criteria.year_from or '?'}–{criteria.year_to or '?'}")
    elif objective.statuses.get("period") == "unrestricted":
        parts.append("any period")
    return ", ".join(parts)


def without_catalog(reason: str | None, objective, kind: str) -> str:
    themes = " and ".join(objective.required_themes()) or "your theme"
    text = WITHOUT_CATALOG.get(reason or "", WITHOUT_CATALOG["insufficient_information"])
    return text.format(kind=kind, themes=themes, place="")


def results_texts(refs, state: ReadState, objective, name_of, unchecked, more: bool, no_room: int = 0) -> dict:
    """Intro and footer of a result list, with what was and was not verified (our own words only). no_room: how many
    more fit, beyond the list's size."""
    if str(objective.mode) == "thematic_search":
        intro, lines = _thematic_texts(refs, state, objective, name_of, unchecked)
    else:
        intro, lines = _identification_texts(refs, state, objective.required_themes())
    lines = [_suggestions_line(refs), *lines, currency_hint(state), _reconsidered_line(refs),
             MORE_FITTING.format(count=no_room, s="s" if no_room == 1 else "", them="it" if no_room == 1 else "them")
             if no_room else "", MORE_SEARCH_OFFER if more else ""]
    return {"intro": intro, "footer": "\n\n".join(line for line in lines if line)}


def _thematic_texts(refs, state: ReadState, objective, name_of, unchecked) -> tuple[str, list[str]]:
    """(intro, footer lines) of a list of examples showing a theme."""
    from app.services.presentation import theme_line

    kind, themes = state["item_kind"], objective.required_themes()
    criteria = state.get("criteria", {})
    place = " from " + ", ".join(name_of(c) for c in criteria["countries"]) if criteria.get("countries") else ""
    on = "on any of them" if len(refs) > 1 else "on it"
    intro = (f"Possible {kind}s showing {' and '.join(themes)}{place} ({len(refs)}). "
             + (f"Open **More details** {on} to read more:" if any(r.ai_only for r in refs) else
                f"Open **More details** {on} to read the catalog's own description:"))
    lines = [theme_line([r.theme_status for r in refs], themes), _checked_page_line(state, themes, name_of)]
    if not criteria.get("countries"):
        lines.append("This is not a complete worldwide list: one catalog lookup covers one country.")
        if not criteria.get("regions") and objective.statuses.get("country") not in ("unrestricted", "unknown"):
            lines.append(PLACE_OFFER)
    if unchecked:
        titles = "; ".join(f"{u.title}" + (" (from our sourced notes)" if u.source == "reference" else "")
                           for u in unchecked[:5])
        lines.append(f"Other suggestions, not checked in the catalog (our AI's knowledge, unverified): {titles}.")
    lines.append(f"Nothing is saved yet: press **{SAVE_LABEL}** on the ones you want to keep. Tell me a country, "
                 f"a period or another detail to refine the search.")
    return intro, lines


def _checked_page_line(state: ReadState, themes: list[str], name_of) -> str:
    """Which catalog page was checked for a theme, and how many of its items are not shown."""
    last = state.get("last_search", {})
    considered = len(state.get("considered") or [])
    if not (last.get("countries") or considered):
        return ""
    searched = ", ".join(name_of(c) for c in (last.get("queries") or [{}])[0].get("countries", []) or [])
    note = f"I checked one catalog page{f' ({searched})' if searched else ''}."
    if considered:
        note += (f" {considered} other items on it could not be linked to {' and '.join(themes)} and are not "
                 f"shown (say **show the others** to see them; no extra lookup).")
    return note


def _identification_texts(refs, state: ReadState, themes: list[str]) -> tuple[str, list[str]]:
    """(intro, footer lines) of the possible matches for one item."""
    from app.services.presentation import theme_line

    outcome, one = state.get("search_outcome", ""), len(refs) == 1
    verified = outcome == "strong" and all(r.verification == "verified" for r in refs)
    lines = [theme_line([r.theme_status for r in refs], themes)] if themes else []
    typed = [t for side in (state.get("criteria") or {}).get("sides") or [] for t in side.get("inscriptions") or []]
    if typed and state.get("method") != "photo" and not verified:
        lines.append(INSCRIPTION_NOT_CHECKED.format(text=" / ".join(f'"{t}"' for t in typed[:3])))
    shared = _shared_hypothesis_lines(refs)
    lines += shared
    if outcome == "ambiguous" and not shared:
        lines.append("Several of them fit equally well, so I can't tell yet which one is yours.")
    if outcome == "weak":
        lines.append(RESULTS_WEAK)
    lines.append(RESULTS_FOOTER_ONE if one else RESULTS_FOOTER if verified else RESULTS_FOOTER_POSSIBLE)
    return _identification_intro(refs, state["item_kind"], verified), lines


def _identification_intro(refs, kind: str, verified: bool) -> str:
    one = len(refs) == 1
    if verified:
        return (RESULTS_INTRO_ONE if one else RESULTS_INTRO).format(count=len(refs), kind=kind)
    if all(r.ai_only for r in refs):
        return AI_ONLY_INTRO.format(count=len(refs), kind=kind, s="" if one else "s", them="it" if one else "them")
    if one:
        return f"I found one possible {kind}. Open **More details** to compare it with yours:"
    return f"I found {len(refs)} possible {kind}s. Open **More details** to compare them with yours:"


def _shared_hypothesis_lines(refs) -> list[str]:
    """The catalog entries that all fit one hypothesis: the summaries do not tell them apart."""
    groups: dict[str, list[int]] = {}
    for r in refs:
        if r.shared_hypothesis > 1 and r.identification:
            groups.setdefault(r.identification.title, []).append(r.number)
    return [f"Numbers {', '.join(map(str, numbers[:-1]))} and {numbers[-1]} are separate catalog entries that all fit "
            f"one hypothesis, **{title}** (not verified). The catalog summaries don't tell them apart: compare them "
            f"with **More details**." for title, numbers in groups.items()]


def _suggestions_line(refs) -> str:
    """Which results are our AI's suggestions only."""
    numbers = [str(r.number) for r in refs if r.ai_only]
    if not numbers:
        return ""
    many = len(numbers) > 1
    return AI_SUGGESTIONS.format(numbers=", ".join(numbers), s="s" if many else "", are="are" if many else "is",
                                 on_one=" on one" if many else "")


def _reconsidered_line(refs) -> str:
    """Which results the customer had ruled out, and what they have corrected since."""
    again = [r for r in refs if r.reconsidered]
    if not again:
        return ""
    many = len(again) > 1
    fields = sorted({FIELD_NAMES.get(f, f) for r in again for f in r.reconsidered})
    return RECONSIDERED.format(numbers=", ".join(str(r.number) for r in again), s="s" if many else "",
                               it="them" if many else "it", they="they" if many else "it",
                               be="are" if many else "is", fields=" and ".join(fields))


PLACE_OFFER = "Interested in one country or region? Tell me which, and I'll look there (optional)."

AI_ONLY_INTRO = ("The catalog did not confirm a match, but our AI suggests {count} possible {kind}{s} (not verified). "
                 "Open **More details** to read about {them}:")

AI_SUGGESTIONS = ("Number{s} {numbers} {are} our AI's suggestion{s}, **not verified** in the catalog (no catalog "
                  "number or link yet). Press **Check in catalog**{on_one} to look it up there (one catalog request).")

VERIFY_NOT_AI = "That item is not an unchecked AI suggestion; open its **More details** instead."

VERIFY_NOTHING = ("I can't look up number {number} in the catalog: our AI gave no country or catalogue number for it "
                  "that fits your description. It stays an unverified suggestion.")

VERIFY_NOT_FOUND = ("I looked up number {number} in the catalog (one request) and found no record that agrees with it. "
                    "It stays an unverified suggestion: it may still exist, or our AI may be wrong.")

VERIFY_CONTRADICTED = ("I looked up number {number} in the catalog (one request). The closest record does **not** fit "
                       "what you told me ({conflicts}), so I haven't linked it. The suggestion stays unverified.")

VERIFY_ALREADY_LISTED = ("Number {number} matches the catalog record already listed as number {other}, so I haven't "
                         "added it twice. See number {other} for its catalog details.")

VERIFY_MATCHED = ("I looked up number {number} in the catalog: it agrees with **Numista · {numista_id}**. A catalog "
                  "match does not confirm everything our AI said about it.")

FIELD_NAMES = {"country": "the country", "denomination": "the face value", "period": "the years",
               "currency": "the currency", "catalog_number": "the catalogue number", "material": "the material",
               "colors": "the colours", "design": "what it shows"}

RECONSIDERED = ("Number{s} {numbers}: you ruled {it} out earlier. I'm showing {it} again only because you have since "
                "corrected or added {fields}; tell me if {they} still {be} not yours.")

RESULTS_FOOTER_POSSIBLE = (
    "They are saved in your **Found** list as possible matches. If you know which one is yours, press **Confirm "
    "match** (or tell me), and only that one stays there. Tell me what is different and I'll search again."
)

# The goals agent did nothing the customer can see after they pressed History or Where to buy.
# Shop offers and history the customer asked for (app/agent/goal_agent.py): always these fixed English texts, never a
# model's words. The search query may be in the shop country's language; what the customer reads is English.
# The customer's own words about an inscription (typed, not read from a photo) that no catalog summary shows.
INSCRIPTION_NOT_CHECKED = ("I could not check the inscription {text} you mentioned: the catalog summaries do not "
                           "show inscriptions. Open **More details** on each result to see which ones carry it.")
OFFERS_FOUND = "{count} offer{s} from a web search for sellers in or shipping to {country}:"
OFFERS_MARKET_UNKNOWN = ("Offers marked \"location not confirmed\" may come from outside {country}: check the "
                         "seller's location and shipping terms.")
OFFERS_NONE = ("I found no suitable offer from sellers serving {country}. You can try **Where to buy** again later, "
               "or look at coin and banknote dealers in {country} yourself.")
OFFERS_FAILED = "The shop search did not work just now. You can try **Where to buy** again later."
OFFERS_LEFT_OUT = "I left out {count} listing(s) whose seller does not sell or ship to {country}."
OFFERS_SAME_SEARCH = ("The search for number {other} already covered this item (the same details), so I checked its "
                      "offers again for this one instead of searching again.")
OFFERS_ALREADY = "These are the offers found earlier in this chat; the same search was not repeated."
OFFERS_KEPT_AFTER = {  # the new search's outcome: why older offers are shown
    "quota_exhausted": "The shop search service has used up its own allowance for now, so these are the offers found "
                       "earlier in this chat.",
    "no_relevant_results": "The new search found nothing more suitable, so these are the offers found earlier in this chat.",
    "failed": "The new shop search did not work just now, so these are the offers found earlier in this chat."}
OFFERS_NOT_TOLD_APART = ("Numbers {numbers} are separate catalog entries, and the details a shop search can use do "
                         "not tell them apart: check the exact variant (year, signature) on each listing before you "
                         "buy.")
OFFERS_SAME_TYPE = ("Offers marked \"variant not confirmed\" show this face value, issuer and design, but the listing "
                    "does not confirm the year or variant: check it on the listing before you buy.")
SHOP_DAILY_LIMIT = ("You have used today's shop searches ({limit} a day). The limit resets at midnight UTC, in about "
                    "{hours} hour{s}: you can press **Where to buy** again then.")
SHOP_PROVIDER_QUOTA = ("The shop search service has used up its own allowance for now, so I could not search. "
                       "Please try **Where to buy** again later.")
SHOP_NEEDS_MORE = ("To search shops for number {number} I need to know more about it: {missing}. Tell me, then press "
                   "**Where to buy** again.")
OFFERS_NOT_CHECKED = ("Our check of the listings was not available this time: availability, design and the seller's "
                      "location are not confirmed for every offer. Check them on the shop's page.")
SHOP_DEFERRED_ALIKE = ("I have not searched shops yet: numbers {numbers} are separate catalog entries that fit your "
                       "{kind}, and a shop search could not tell them apart. Open **More details** to find yours, then "
                       "press **Where to buy** under it.")
SHOP_DEFERRED_UNSURE = ("I have not searched shops yet: the identification is not certain enough to look for this "
                        "exact {kind}. Press **Where to buy** under a result to search anyway.")
GOAL_NOT_DONE = ("I could not do that for this item right now: I may not know it precisely enough. Ask me about it, "
                 "or tell me more about it.")
