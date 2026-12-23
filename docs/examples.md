# Common use cases

| The customer writes | What happens |
|---|---|
| "Ukrainian 100 hryvnias 2014" | The analyzer reads Ukraine, value 100 and year 2014; local code resolves the country and checks the year. The search step chooses a country search, which is **one** catalog request. Results are ranked by evidence (value, years, place) and the 100 comes first. |
| "Zimbabwe trillion dollars 2008" | The model proposes several notes. They share one page of Zimbabwe's notes (one request), and each is confirmed or not by evidence. |
| "P-222" or "KM# 123" | A catalog-number search. The number the customer typed is never counted as evidence on its own. The record must carry it. |
| "I bought it in Germany, but it is Austrian" | Austria is the issuer. Germany is kept as "bought in" and is not searched. |
| "not Russian, probably Ukrainian" | Russia is excluded and Ukraine is searched. |
| "a note with СССР on it", "it says Національний банк України" | Inscriptions in other scripts resolve to the Soviet Union and Ukraine through our alias index. The message is still English. |
| "from Ukrane" | A close misspelling is matched when it points to one country only. |
| "German note from 1923" | Germany plus the historical issuers of that time (Weimar Republic). |
| "it says Banco Nacional" | Several issuers printed these words. Our reference notes give an informative question ("Which country …?") **before** any catalog request. |
| "which one is older?" | The question agent answers from our own data about the listed items, with tools (identification, comparison, reference notes). |
| A deployment without a catalog | Country, period and notes are still answered. No catalog request is made. |
| "Indian banknote with a cow", then "any" | "any" answers the question asked (for example the value). It stays a search for a note with a cow, never a list of every Indian note. A page where nothing can be linked to a cow is reported honestly and nothing is saved to Found. |
| "a note with a squirrel, probably Russian", then "Actually Belarusian" | The correction replaces Russia. Two records that fit the one hypothesis (50 kapeek 1992) are shown as "possible catalog entries for" it, not as two identical matches. The rest of the page stays available ("show the others") at no extra cost. |
| "show me banknotes with steam locomotives" | At most one question: "a particular country, or worldwide?" (none when the message already reads as worldwide). With "worldwide" and no specific hypothesis, no catalog request is made, because a page cannot show what is depicted. With hypotheses, at most one page is checked, and the answer says it is not a complete worldwide list. |
| "What currencies has Ukraine used since independence?" | A currency overview of several currencies: they are listed in the order they were used (our AI's knowledge, said so), with examples of each from one catalog page. A currency that page does not show is named as missing. |
| "show me all Indian banknotes" | A currency overview: one page. It says when that is one page, not the whole collection. |
| "German banknotes with trains, but not electric trains" | Trains are required and electric trains excluded (directional: "electric trains" is not "trains"). |
| "I don't know the country, denomination or year" | Those fields are marked unknown and never asked again. The question goes to what it shows, or the answer says there is not enough to search. |
| Photos of the front and the back of one note | One vision call per photo reads country, value, years and inscriptions (the photos are reduced and sent without EXIF); the readings become the description and the search runs as above. The ranking agent compares the photo with the catalog pictures locally. See [images.md](images.md). |
| A photo with the words "it has a watermark, issued in 1961" | One search from both: the photo gives country and value, the words add the rest. If they contradict the photo (another country, face value, currency or year), the assistant asks which is right before it searches. |
| A search whose result is unclear (nothing confirmed, or two variants fit equally) | The review step decides once: one more search with an untried plan (at most two automatic catalog requests for the message), one question that tells the results apart (often "the other side?"), or show the results as they are. |
| **I want to buy one** ticked at the start, or **Where to buy** under a result | The goals agent picks Tavily or OpenRouter's web search and a strategy; the server builds the search words from our identification and the profile country (Germany by default), checks every page, and shows only offers of the item that are for sale. "No suitable offer found" is an honest answer. At most 3 provider requests per run and `limits.shop_searches.customer_daily` (default 100) per customer and day. |
| **History** under a result, or "tell me its story" | The goals or QA agent asks the history writer for a short text from our own identification (never catalog text); no catalog request. |
