# Common use cases

| The customer writes | What happens |
|---|---|
| "Ukrainian 100 hryvnias 2014" | Ukraine, value 100 and year 2014 are read locally. The search step chooses a country search, which is **one** catalog request. Results are ranked by evidence (value, years, place) and the 100 comes first. |
| "Zimbabwe trillion dollars 2008" | The model proposes several notes. They share one page of Zimbabwe's notes (one request), and each is confirmed or not by evidence. |
| "P-222" or "KM# 123" | A catalog-number search. The number the customer typed is never counted as evidence on its own. The record must carry it. |
| "I bought it in Germany, but it is Austrian" | Austria is the issuer. Germany is kept as "bought in" and is not searched. |
| "not Russian, probably Ukrainian" | Russia is excluded and Ukraine is searched. |
| "a note with СССР on it", "it says Національний банк України" | Inscriptions in other scripts resolve to the Soviet Union and Ukraine through our alias index. The message is still English. |
| "from Ukrane" | A close misspelling is matched when it points to one country only. |
| "German note from 1923" | Germany plus the historical issuers of that time (Weimar Republic). |
| "it says Banco Nacional" | Several issuers printed these words. Our reference notes give an informative question ("Which country …?") **before** any catalog request. |
| "which one is older?" | The question agent answers from our own data about the listed items, with tools (identification, comparison, reference notes). |
| Local-only mode on | Country, period and notes are still answered. No catalog request is made. |
