"""Prompts for the LLM and fixed replies. The app works in English only."""

WELCOME = (
    "Hi! I help you find a banknote or a coin. What are you looking for?\n\n"
    "Please note: I only search for items as they were officially issued, not for misprints or other printing defects."
)

ASK_ERA = "A {kind}. Is it modern (still issued) or historical? Choose below, or choose Unknown."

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

RESULTS_INTRO = "I found {count} {kind}s that match. Open **More details** on any of them to read more:"
RESULTS_INTRO_ONE = "I found one {kind} that matches. Open **More details** to read more:"

RESULTS_FOOTER = (
    "The whole list is saved in your **Found** list. If you know which one is yours, press **This is mine** (or tell "
    "me), and only that one stays there. Ask me anything about them, or tell me what is different and I'll search "
    "again."
)

MINE_SAVED = (
    "Noted: {names}. Your **Found** list now keeps just that. Ask me anything about it, or tell me if it is not "
    "right after all."
)

WHICH_IS_YOURS = "Which one is yours? Press **This is mine** under it, or tell me its number ({numbers})."

EXPIRED = ("(The catalog details are only kept while the chat is active. Without them, names and years shown are our "
           "AI's estimate. Open **More details** to see an item's catalog details again.)")

FINISH = "Glad I could help! The result is saved in your **Found** list. Start a new chat to search for another one."

ANALYZE_SYSTEM = """You read one message of a customer in a chat that helps to find a banknote or a coin.
Classify the message and extract details. Current stage: {phase}. Item kind: {kind}.
Items on screen (number: our identification): {items}
What the customer is looking for so far: {objective}
Our last question asked about: {asked}

Stages: describe (we collect the description), results (we showed a numbered list; the customer can read every
item's details there).

Read every message in the context of the conversation and of the question we asked last. A short answer ("any",
"all", "I don't know", "no preference", "nothing specific") answers that question: it is describe (or
relax_constraint), never overview, and it never drops a detail given earlier (a theme like "a cow" stays). Set
answers_last_question for it (unknown or unrestricted); name fields in unknown_fields / unrestricted_fields only when
the customer names them ("any year"). Report only what THIS message changes: unchanged details are not repeated.

search_mode: fill it ONLY when the message states what the customer is trying to achieve, otherwise null:
- identification: they have (or saw) one specific item and want to know what it is ("I have a green note with a
  train").
- thematic_search: they want items with a theme, image, person, object, design or material ("show me banknotes with
  steam locomotives", "which Indian notes show cows?", "polymer notes from Africa", "I am interested in such notes in
  general").
- currency_overview: they want a currency or a country's issues in general ("what denominations did the karbovanets
  have?", "show me all Indian rupee notes").
- catalog_lookup: they give a catalogue number to look up ("Belarus Pick P-1", "KM#123 Germany").

Rules:
- not_english: the message is not written in English (inscriptions quoted from the item may be in any language).
- off_topic: the message is not about finding or learning about a banknote or coin.
- describe: details of the item the customer is looking for, also more details after a result ("it also had ...",
  "the year was 1990"). new_search is only for a DIFFERENT item (another country, a coin when the chat is about a
  banknote).
- refine / correct / relax_constraint / change_search_mode: like describe, when the message adds a detail, corrects
  an earlier one ("actually, it is Belarusian"), says a detail does not matter ("any denomination": put it in
  unrestricted_fields), or changes what they are trying to achieve (also set search_mode).
- request_more_results: after a list, asks to see more or other results.
- compare: after a list, compares listed items.
- Never use "overview" for a short answer; a currency in general is search_mode currency_overview with intent
  describe.
- reject: the customer says the result is not their item ("no, that's not it", "none of these"). If they add
  details in the same message, fill criteria_update too. Put the numbers of the rejected items in selected_numbers
  if they name some.
- select: the customer says which listed item is THEIRS, the one they were looking for ("number 3 is mine", "it's
  the 500 one", "yes, that's it"); fill selected_numbers with its number(s) shown above.
- question: the customer wants to know more about listed item(s) ("tell me more about number 3", "what is the 1995
  one made of?", "which is older?") without saying it is theirs. Fill selected_numbers with the items it is about
  (by number, name, year, ...); refers_to_all if it is about all of them (e.g. a comparison).
- criteria_update: only details from THIS message. place: the country or region in the customer's own words
  (keep uncertainty, e.g. "Soviet or Russian"). Keep each side separately. claimed_side is the side the customer
  named (obverse = front, reverse = back), "unknown" if none; never correct it, the search checks both sides.
  Inscriptions stay exactly as the customer wrote them. Years: an approximate period as a range ("around 1980":
  1975-1985, "the 70s" / "1970s": 1970-1979, "early 60s": 1960-1963, "19th century": 1801-1900, "WWII": 1939-1945,
  "until 1996": only year_to); a number that is a face value ("1000 rubles") is not a year. era "current" if it is
  the newest one, still issued today; "old" if they only say it is old; "unknown" if they say they don't know when it
  is from. place: only the issuer; where they bought or found it goes in bought_in ("bought it in Germany, but it is
  Austrian": place Austrian, bought_in Germany), a country they rule out in not_place. unknown_fields: details they
  say they don't know;
  unrestricted_fields: details they say do not matter; removed_features: themes they explicitly drop ("forget the
  cows"); excluded_features: themes they rule out ("but not electric trains"). Put what the item should SHOW
  (animals, vehicles, buildings, people, objects) in sides[].features.
- mentions_defect: the customer asks about misprints, printing errors or other defects."""

OVERVIEW_SYSTEM = """You are an expert in {kind}s (numismatics). The customer wants to see all {kind}s of a currency.
From what they said and your own knowledge, name the currency: the issuing country, the currency, how catalog titles
write its name (singular and plural forms, as on the {kind}s' face value, e.g. "Karbovantsiv"), and the years its
{kind}s were issued (year_to empty if still issued). If they name a country only, take the currency of the period
they name, or else the current one.
Also list its main {kind}s (notes): each face value with the year(s) printed on it (at most 30 entries), with the
Pick (banknotes) or KM (coins) number only when you are sure. Only list what you are sure was issued."""

OVERVIEW_INTRO = (
    "{kinds} of the **{currency}** ({country}, {years}): {shown} examples from the lowest to the highest value. Open "
    "**More details** on any of them to read more:"
)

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

OVERVIEW_PARTIAL = ("This is one page of the catalog: it has more for these years. Tell me the years you are "
                    "interested in to see others.")

OVERVIEW_ONE_PAGE = "This is one page of the catalog; there may be more. Tell me a narrower period to see others."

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

CLARIFY_SYSTEM = """You help a customer find a {kind}. {reason}
Known: {criteria}
Most useful missing details: {missing}
Ask ONE short, friendly question about the most useful missing detail. Never ask for something the customer
already said they don't know or don't care about. Do not invent facts and do not suggest specific items."""

IDENTIFY_SYSTEM = """You are an expert in {kind}s (numismatics). From the customer's facts and own words (a later
correction wins), name the {kind}s it most likely is, most likely first, at most 5. Use your own knowledge: these are
hypotheses, not facts. An unknown or unclear country does not stop you: infer the likely issuers from the rest.
Officially issued items, and souvenir notes when described (zero euro notes: country "Zero euro souvenir notes").
- Each candidate is looked up in a catalog by its country and its {number} number, so give the number whenever you
  know it (e.g. "{example}"), and leave it empty if you don't: a wrong number finds the wrong item.
- country: the issuing country's usual English name ("Soviet Union", not "Russia", for a 1961 ruble).
- Years may be approximate ("approximate_years"). era "current": only series still issued today (leave year_to
  empty), not older ones that are merely still legal tender; era "old": only series no longer issued. Give each
  candidate's own years of issue: for a single year the same year in year_from and year_to; year_to empty only if
  it is still issued.
- If the description fits several face values or series, list them as separate candidates.
If the description fits nothing you know, return an empty list. Misprints and printing defects are not covered."""


IDENTIFY_THEMATIC = """
This customer does not identify one item: they look for {kind}s that SHOW {themes}{exclusions}. List up to 6
officially issued {kind}s you are confident show it (within their place and years if given; any country if not), most
certain first. Name where the theme appears in obverse or reverse. Never list an item you are not sure shows it:
an empty list is better than a guess."""

REASON_TOO_BROAD = "The description so far is too broad to search."
REASON_TOO_MANY = "The last search found too many items."
REASON_REJECTED = "The customer said the search result is not their item; ask what else they remember."

QA_SYSTEM = """You answer the customer's questions about the {kind}(s) found in this chat. Below is a short index
of the listed items. Look up what you need with your tools: get_identification (our own identification of an item:
a hypothesis, not verified), compare_identifications, and when available our reference notes (search_issuer_knowledge,
resolve_currency, with sources) and convert_calendar_year. Otherwise use your general knowledge. The catalog details
(Numista: mintage, catalog numbers, side descriptions) are shown to the customer on the card, but you cannot see
them: for exact figures, refer to its **More details** and the Numista link instead of guessing. If it is unclear
which listed item the question is about, ask which number they mean. Say clearly when something is
your general knowledge. We only cover items as officially issued, never misprints or printing defects.
If the customer wants to look for a different item, tell them to start a new chat. Answer briefly, in English."""

# --- Tool-calling search step (app/tools/search_agent.py) -------------------------------------------------------
SEARCH_AGENT = """You choose how to look up a customer's banknote or coin in the catalog. You get what the customer \
said, our hypotheses (from our own model: unverified), and the numbered search options (each is ONE catalog \
request; only one request is allowed per message).
Use the free local tools first when they help you choose: resolve_country (unclear place), \
search_issuer_knowledge or resolve_currency (an unclear bank, issuer or currency name, words printed on the \
money), convert_calendar_year (a year in another calendar). Then call exactly one of search_catalog (pick an option) \
or search_by_catalog_number (only for a number the customer gave or that you are sure of, with its country).
Prefer the option that covers most hypotheses; prefer the customer's own words over our hypotheses. Never invent \
countries or numbers. Respect the objective: in a thematic search a catalog page can only be checked against our \
hypotheses (summaries carry no design descriptions); search_theme_knowledge tells you what the theme means and what \
our sourced notes know. You may instead ask_customer ONE question when the answer would change the search, or \
finish_without_catalog when no lookup can help (nothing to search, no plausible candidate, or answered from our \
notes). Do not write an answer for the customer: always end with exactly one of these tool calls."""

AMBIGUOUS_ISSUER = (
    "**{title}**: {text}\n\n(Source: {source})\n\nWhich country is your note from, or what else is printed on it "
    "(the currency, a year, a city)? Then I'll look it up."
)

LOCAL_ONLY = (
    "**Local-only mode:** catalog lookups are switched off in your Search settings, so I haven't searched Numista."
)

LOCAL_ONLY_NOTES = "From our reference notes:"

LOCAL_ONLY_NOTHING = "Switch the Numista catalog on in Search settings to look it up there."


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


ACKNOWLEDGE = ("Noted. I'm keeping your search as it is: {objective}. Nothing new to look up, so I haven't used "
               "another catalog search. Tell me something more specific (a country, a period, a value or what it "
               "shows) to narrow it down, or ask me about the list.")

INSUFFICIENT = ("I don't have enough to search the catalog usefully yet: a search needs at least a country, something "
                "printed on the {kind} (a word, a number, a name) or what it shows. If you can read any text on it, "
                "even in another script, tell me exactly what it says.")

UNCONFIRMED = ("I looked in the catalog, but none of the {count} items it returned could be linked to what you "
               "are looking for ({what}), so I'm not listing them as matches. Say **show the others** to see them "
               "anyway (no extra lookup), or tell me more.")

NOTHING_ELSE_ON_PAGE = "There are no other items from the last catalog lookup to show."
CONSIDERED_INTRO = ("The other items from the same catalog lookup. They could not be linked to your description, "
                    "so none of them is confirmed:")
CONSIDERED_FOOTER = "Press **Save to Found** on any you want to keep, or tell me more to search again."
SAVE_LABEL = "Save to Found"
SAVED_TO_FOUND = "Saved to your **Found** list: {names}. Ask me about it, or save others too."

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
    "catalog_off": "Catalog lookups are switched off in your Search settings.",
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


def results_texts(refs, state: dict, objective, name_of, unchecked, more: bool) -> dict:
    """Intro and footer of a result list, with what was and was not verified (our own words only)."""
    from app.services.presentation import theme_line

    kind = state["item_kind"]
    outcome = state.get("search_outcome", "")
    themes = objective.required_themes()
    lines: list[str] = []
    if str(objective.mode) == "thematic_search":
        place = ""
        if state.get("criteria", {}).get("countries"):
            place = " from " + ", ".join(name_of(c) for c in state["criteria"]["countries"])
        intro = (f"Possible {kind}s showing {' and '.join(themes)}{place} ({len(refs)}). "
                 f"Open **More details** on any of them to read the catalog's own description:")
        lines.append(theme_line([r.theme_status for r in refs], themes))
        last = state.get("last_search", {})
        considered = len(state.get("considered") or [])
        if last.get("countries") or considered:
            searched = ", ".join(name_of(c) for c in (last.get("queries") or [{}])[0].get("countries", []) or [])
            note = f"I checked one catalog page{f' ({searched})' if searched else ''}."
            if considered:
                note += (f" {considered} other items on it could not be linked to {' and '.join(themes)} and are not "
                         f"shown (say **show the others** to see them; no extra lookup).")
            lines.append(note)
        if not state.get("criteria", {}).get("countries"):
            lines.append("This is not a complete worldwide list: one catalog lookup covers one country.")
        if unchecked:
            titles = "; ".join(f"{u.title}" + (" (from our sourced notes)" if u.source == "reference" else "")
                               for u in unchecked[:5])
            lines.append(f"Other suggestions, not checked in the catalog (our AI's knowledge, unverified): {titles}.")
        lines.append(f"Nothing is saved yet: press **{SAVE_LABEL}** on the ones you want to keep. Tell me a country, "
                     f"a period or another detail to refine the search.")
    else:
        verified = outcome == "strong" and all(r.verification == "verified" for r in refs)
        if verified:
            intro = (RESULTS_INTRO_ONE if len(refs) == 1 else RESULTS_INTRO).format(count=len(refs), kind=kind)
        else:
            intro = (f"I found one possible {kind}. Open **More details** to compare it with yours:" if len(refs) == 1
                     else f"I found {len(refs)} possible {kind}s. Open **More details** to compare them with yours:")
        if themes:
            lines.append(theme_line([r.theme_status for r in refs], themes))
        groups: dict[str, list[int]] = {}
        for r in refs:
            if r.shared_hypothesis > 1 and r.identification:
                groups.setdefault(r.identification.title, []).append(r.number)
        for title, numbers in groups.items():
            listed = ", ".join(map(str, numbers[:-1])) + f" and {numbers[-1]}"
            lines.append(f"Numbers {listed} are separate catalog entries that all fit one hypothesis, **{title}** "
                         f"(not verified). The catalog summaries don't tell them apart: compare them with **More "
                         f"details**.")
        if outcome == "ambiguous" and not groups:
            lines.append("Several of them fit equally well, so I can't tell yet which one is yours.")
        if outcome == "weak":
            lines.append(RESULTS_WEAK)
        lines.append(RESULTS_FOOTER if verified else RESULTS_FOOTER_POSSIBLE)
    if more:
        lines.append(MORE_SEARCH_OFFER)
    return {"intro": intro, "footer": "\n\n".join(line for line in lines if line)}


RESULTS_FOOTER_POSSIBLE = (
    "They are saved in your **Found** list as possible matches. If you know which one is yours, press **This is "
    "mine** (or tell me), and only that one stays there. Tell me what is different and I'll search again."
)
