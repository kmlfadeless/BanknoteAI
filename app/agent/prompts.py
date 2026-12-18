"""Prompts for the LLM and fixed replies. The app works in English only."""

WELCOME = (
    "Hi! I help you find a banknote or a coin. What are you looking for?\n\n"
    "Please note: I only search for items as they were officially issued, not for misprints or other printing defects."
)

ASK_METHOD = "A {kind}. How would you like to identify it?"

ASK_DESCRIPTION = (
    "Please describe the {kind}: country, face value, year, colors, and what is shown on it. You can describe one "
    "side or both; it's fine if you are not sure which side is the front."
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

Stages: describe (we collect the description), results (we showed a numbered list; the customer can read every
item's details there).

Rules:
- not_english: the message is not written in English (inscriptions quoted from the item may be in any language).
- off_topic: the message is not about finding or learning about a banknote or coin.
- describe: details of the item the customer is looking for, also more details after a result ("it also had ...",
  "the year was 1990"). new_search is only for a DIFFERENT item (another country, a coin when the chat is about a
  banknote).
- overview: the customer asks about a currency or a country's {kind}s in general, to see all its values, not to
  identify one item they have ("what banknotes did the karbovanets have?", "show me all Zimbabwe dollar notes").
  Fill criteria_update with the place, currency and years they name. Asking for one specific item ("the highest
  one", "the 100 note") is describe.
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
  1975-1985, "the 70s": 1970-1979); era "current" if it is the newest one, still issued today; "old" if they only say it
  is old; "unknown" if they say they don't know when it is from.
- mentions_defect: the customer asks about misprints, printing errors or other defects."""

OVERVIEW_SYSTEM = """You are an expert in {kind}s (numismatics). The customer wants to see all {kind}s of a currency.
From what they said and your own knowledge, name the currency: the issuing country, the currency, how catalog titles
write its name (singular and plural forms, as on the {kind}s' face value, e.g. "Karbovantsiv"), and the years its
{kind}s were issued (year_to empty if still issued). If they name a country only, take the currency of the period
they name, or else the current one.
Also list its main {kind}s (notes): each face value with the year(s) printed on it (at most 30 entries), with the
Pick (banknotes) or KM (coins) number only when you are sure. Only list what you are sure was issued."""

OVERVIEW_INTRO = (
    "{kinds} of the **{currency}** ({country}, {years}), from the lowest value. Open **More details** on any of them "
    "to read more:"
)

OVERVIEW_FOOTER = (
    "The whole collection is saved in your **Found** list. Ask me anything about these {kinds_lower}, or describe "
    "one and I'll look for it."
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
Ask ONE short, friendly message with at most two questions about the most useful missing details. Mention that
describing just one side is fine. Do not invent facts and do not suggest specific items."""

IDENTIFY_SYSTEM = """You are an expert in {kind}s (numismatics). From the customer's description only, name the
officially issued {kind}s it most likely is, most likely first, at most 5. Use your own knowledge.
- Each candidate is looked up in a catalog by its country and its {number} number, so give the number whenever you
  know it (e.g. "{example}"), and leave it empty if you don't: a wrong number finds the wrong item.
- country: the issuing country's usual English name ("Soviet Union", not "Russia", for a 1961 ruble).
- Years may be approximate ("approximate_years"). era "current": only series still issued today (leave year_to
  empty), not older ones that are merely still legal tender; era "old": only series no longer issued. Give each
  candidate's own years of issue: for a single year the same year in year_from and year_to; year_to empty only if
  it is still issued.
- If the description fits several face values or series, list them as separate candidates.
If the description fits nothing you know, return an empty list. Misprints and printing defects are not covered."""

REASON_TOO_BROAD = "The description so far is too broad to search."
REASON_TOO_MANY = "The last search found too many items."
REASON_REJECTED = "The customer said the search result is not their item; ask what else they remember."

QA_SYSTEM = """You answer the customer's questions about the {kind}(s) found in this chat. Below is a short index
of the listed items. Look up what you need with your tools: get_identification (our own identification of an item:
a hypothesis, not verified), compare_identifications, and when available our reference notes (search_issuer_knowledge,
resolve_currency, with sources), resolve_period and convert_calendar_year. Otherwise use your general knowledge. The catalog details
(Numista: mintage, catalog numbers, side descriptions) are shown to the customer on the card, but you cannot see
them: for exact figures, refer to its **More details** and the Numista link instead of guessing. If it is unclear
which listed item the question is about, ask which number they mean. Say clearly when something is
your general knowledge. We only cover items as officially issued, never misprints or printing defects.
If the customer wants to look for a different item, tell them to start a new chat. Answer briefly, in English."""

# --- Tool-calling search step (app/tools/search_agent.py) -------------------------------------------------------
SEARCH_AGENT = """You choose how to look up a customer's banknote or coin in the catalog. You get what the customer \
said, our hypotheses (from our own model: unverified), and the numbered search options (each is ONE catalog \
request; only one request is allowed per message).
Use the free local tools first when they help you choose: resolve_country (unclear place), resolve_period (vague \
dates), search_issuer_knowledge or resolve_currency (an unclear bank, issuer or currency name, words printed on the \
money), convert_calendar_year (a year in another calendar). Then call exactly one of search_catalog (pick an option) \
or search_by_catalog_number (only for a number the customer gave or that you are sure of, with its country).
Prefer the option that covers most hypotheses; prefer the customer's own words over our hypotheses. Never invent \
countries or numbers. Do not write an answer for the customer."""

AMBIGUOUS_ISSUER = (
    "**{title}**: {text}\n\n(Source: {source})\n\nWhich country is your note from, or what else is printed on it "
    "(the currency, a year, a city)? Then I'll look it up."
)

LOCAL_ONLY = (
    "**Local-only mode:** catalog lookups are switched off in your Search settings, so I haven't searched Numista."
)

LOCAL_ONLY_NOTES = "From our reference notes:"

LOCAL_ONLY_NOTHING = "Switch the Numista catalog on in Search settings to look it up there."
