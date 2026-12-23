# Identification by photo

Each customer photo is read by one vision call of the
LLM (role `vision`: the default model, or the customer's chosen model if `LLM_MODEL_CHOICES` lists it with the
`vision` capability). No separate OCR engine: the model reads the printed text.

## Flow

1. Banknote / Coin, then Modern / Historical / Unknown. Then the assistant asks for photos, a description, or both;
   there is no choice of a way first.
2. The page shows a panel above the text box with three ways to add one or two photos: **Choose photos**, **Drag &
   drop** (anywhere on the page) and **Paste image** (Ctrl+V, or ⌘+V on Apple devices, shown as keycaps); a touch
   device shows only the ways that work there. Previews can be removed. Beside a later question the panel is one line;
   it is large again when a photo is asked for (phase `await_photos`: the other side, or a better photo). Photos are
   taken until a list is shown (`state_view.BEFORE_RESULTS`), words always.
3. **Send** (one button; "Send photo" or "Send 2 photos" when there are no words; `POST /api/chat/<id>/photo`,
   multipart field `photos`, one or two files, and the optional field `text`; words alone go to
   `POST /api/chat/<id>/messages`): `ChatService.submit_photos`:
   - `vision.prepare`: JPEG, PNG or WebP by content, at most 8 MB and 24 megapixels (WebP and CMYK 12); shrunk to at
     most 1280 px, turned upright and re-encoded as JPEG (EXIF with location, comments and all other metadata removed).
     It runs inside the chat's action, after the limit of parallel actions, the check of the step and the daily
     allowance; a refused photo ends the action and costs nothing. Photos of all customers are decoded one at a time
     (`app/domain/images.py` `decode`; why: [operations.md](operations.md), "Memory").
   - One structured call per photo (`VisionAnalyzer.read`, in parallel, within the turn's `photo_reads` budget of
     2, counted in the usage as role "vision"). A failed call is an unread photo, not a failed chat.
   - The customer's turn is saved as what was read ("Photo 1 (front): 20 dollars, Demo Republic, 2003. …"), and the
     words as a second message.
4. Graph node `read_photos`: the readings become a description.
   - Front and back of one item (`vision.groups`: same country and face value, or not contradicting): one set of
     facts (`CriteriaUpdate`, with both sides) and one hypothesis.
   - Two different items: their countries as the place, and one hypothesis each: ONE search, ONE combined list
     (an item the lookup did not cover is shown as our AI suggestion with "Check in catalog").
   - The country (`vision.issuer`): the reading's, unless what the photo shows or prints (features, inscriptions)
     names exactly one predecessor or successor of that country that existed in the item's years, and not the
     country itself: then that issuer is the place and the hypothesis's country ("Soviet Union" with the RSFSR's
     arms in 1923: the RSFSR, with the Soviet Union still among the related countries). Never without a year. The
     one automatic catalog request then asks that issuer; Numista takes one issuer per request (the code's reading
     of its API, not re-checked by a request). The reader's own country is kept on the hypothesis
     (`country_read`) as ONE further page plan: refused for the automatic request, searched on "One more search".
     The catalog names some issuers with a state's dates ("Russian Socialist Federative Soviet Republic
     (1917-1922)"), not its notes': within our country data's years the country's own issuer is still asked, not a
     related one (`NumistaCatalog._issuer_of`).
   - Nothing usable (blurred, not a banknote, a coin in a banknote chat) and no usable words: the reasons, and the
     chat waits for other photos or words (`await_photos`).
   - `identify_item` uses the photo hypotheses instead of the identification call; then the usual search,
     ranking, pictures and result cards.

### Photos and words together

One message, one search. `analyze_input` reads the words first, without seeing the photos' reading (else the model
would take it for something the customer said); `read_photos` then makes one set of facts of both
(`evidence.with_photo`), in plain code. A photo that follows a description in a later message is compared with that
description in the same way.

| Words and photo | What happens |
|---|---|
| Only one of them says something | it is used |
| Both say the same, one more exactly ("1" / "1 ruble", "the 1960s" / 1961, "Russian" / Soviet Union) | the more exact one |
| **They contradict each other** on country, face value, currency or year (`evidence.disputes`) | the customer is asked which is right, before any search |
| The customer is unsure ("maybe Ukrainian") | the photo settles it. The amount and the currency are two facts: "maybe 50, but hryvnia for sure" is still asked about when the photo shows dollars |
| The photo was read with low confidence | no difference: a contradiction is asked about. The model gives one confidence for the whole photo, and a clear front without a year is often "low" |
| Two photos of two items, one fits the words | that one; the reply says that the other was left out |
| The words cannot be used (another language, off topic, not read) | the photos alone, and the reply says so |
| No photo can be read | the words alone, and the reply says why |

Currencies are compared by their names (`denomination.currency_names`, `other_currency`), so uncommon and historical ones
need no list: two names that are not spelled alike are two currencies. Only irregular forms are listed ("yuan" and
"renminbi", "leu" and "lei"). No difference is seen between a currency and a part of it (ruble and kopeks) when only one
side states an amount, and nothing is compared for words that are no name ("old money"), another script or an unknown code.
A name we get wrong costs one question. `tests/test_currency_names.py` measures both kinds of mistakes on
`tests/fixtures/currency_names.json`, a set written without knowledge of this code.

It costs one model call more than photos alone.

**The question** names every contradiction ("Face value: 20 dollars in the photo, 50 dollars in your description").
Until it is answered nothing of the message is applied: the reading and the words wait in the state
(`photo_conflict`), and `photo_question` is true in the API's answers. The graph node `settle_photos` takes the answer:

| Answer | What counts |
|---|---|
| **The photo is right** (button, or typed in short), or "I don't know" | the photo, with the words that do not contradict it. No model call to read it |
| **My description is right** (the same) | the words. A photo of another country or face value shows another item: nothing of it is used, also not to compare pictures. With another year only, the rest of the photo stays |
| The details ("it is 20 dollars") | the details, and whatever agrees with them. What they leave open is asked again, and only that: a field the customer has decided stays decided (`settled` in `photo_conflict`) |
| Another detail ("it is green"), or a question | kept or answered; the contradiction stays open |
| Another photo | takes the place of the first |

### After the search

5. Pictures of the results (`app/services/enrichment.py`): Commons pictures that fit a catalog result by their
   names but that Numista's picture could not confirm (not downloadable, no picture; or, for a strong match without
   conflicts, the local comparison failed) are compared with the customer's photos by ONE vision call
   (`VisionAnalyzer.same_note`, `picture_check.PhotoCheck`: at most 6 pictures, 3 a result, sent as 640 px JPEGs).
   Those that show the photographed item are shown as checked; the verdict is `photo_check` in the developer log.
   The call is within the turn's model calls, counted in the chat's usage (not as a message) and in the daily AI
   limit. Only the photos and those open-licence pictures are sent: never catalog data.
   Not for our AI suggestions: their Commons pictures fit by name only and stay "unverified". The local feature
   comparison could check them against the photos, but the server holds no bytes of those files (the page loads
   them), so it would need a download per file; it is not done.

## Privacy

Saved photos: only with **Save my photos** on (Settings, off by default), the reduced JPEG (≤1280 px, no EXIF) is
stored with the chat (`chat_photos`, `app/services/photos.py`), shown only to its owner and deleted with the chat,
on **My photos** or with the account. **My photos** is paged (20 per page) and shows 320 px thumbnails made on
request (`GET /api/chat/<id>/photos/<photo_id>?size=thumb`, never stored). Without that setting:

The reduced photos also stay in the server's memory for at most an hour (`vision.RecentPhotos`, purged by the janitor
every 5 minutes, also when the chat is not used again, and forgotten when the chat is deleted) for the picture check
of step 5: never on disk.
The bytes live only in memory during the request. They go to the LLM provider (OpenRouter) only: never to the
catalog or the picture sources, never to the database (unless saved, above), the checkpoints, the logs, the
developer log or LangSmith (the vision call runs with tracing off). The page says: "Your photos are analyzed by our AI provider and are not
stored." What is kept is the typed reading (`photo_readings` in the developer log): our model's words.

## Pieces

- `app/agent/vision.py`: `prepare`, `PhotoReading`, `VisionAnalyzer`, `groups`, `criteria_update`,
  `identification`, `summary`.
- `app/domain/images.py`: the upload limits and `DisabledImageAnalyzer` (the stand-in when there is no vision
  model, e.g. in tests: then the page takes words only).
- `analyze_photo`: a capability flag in the tool registry (on when the deployment has image recognition). Program
  logic only: never offered to a model.
