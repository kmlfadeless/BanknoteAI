# The Android app

The app (Kivy, repository `BanknoteAI-mobile`) uses this website's `/api/` calls. This page describes what the
website does for it.

## Download page

`/mobile-app` (open to everyone; linked in the menu, the footer and on the home page) offers the APK. The APK is not
part of this app: the mobile repository's release workflow uploads it to the server, and nginx serves
`/download/banknoteai.apk`, `banknoteai.apk.sha256` and `version.txt` itself (infrastructure repository,
`docs/banknote-app.md`, "Android app"). The page's script (`static/mobile.js`) reads the version and the size from
there; without a release it disables the button and says the app is not available yet.

## Sign-in

Two ways, both ending with the same app token:

- **One tap** (phones with Google Play services): the phone's own Google account sheet (Android Credential
  Manager). See "One-tap sign-in" below.
- **In the browser** (the fallback, e.g. GrapheneOS without Google Play, Huawei): below.

Google allows its sign-in only in the phone's browser, never in an app's own web view. The browser sign-in is
therefore the standard way for native apps (RFC 8252 with PKCE; `app/services/app_tokens.py`, `app/auth.py`):

1. The app makes a random *verifier* and opens `/app/login?challenge=<SHA-256 of it, base64url>` in the browser.
2. The customer signs in with Google as on the website. The page after Google links to
   `banknoteai://signed-in?code=<one-time code>`, which opens the app. The code is valid for 2 minutes and the sign-in
   must finish within 10 minutes of step 1.
3. The app sends `{"code", "verifier"}` to `POST /api/app/token` and gets `{"token", "user": {"name", "email"}}`.
   Only the app that started the sign-in knows the verifier, so a code seen by anyone else is useless.
4. Every later call sends `Authorization: Bearer <token>`.

| Call | What it does |
|---|---|
| `GET /app/login?challenge=…` | starts the sign-in in the browser |
| `POST /api/app/token` | code and verifier → app token |
| `GET /api/app/me` | who the token signs in as (the app checks a saved token) |
| `POST /api/app/logout` | revokes this token |
| `POST /api/app/google/nonce` | a single-use nonce for the one-tap sign-in (10 minutes) |
| `POST /api/app/google` | `{"id_token"}` from the account sheet → app token, as `/api/app/token` |

### One-tap sign-in

`app/services/google_id.py`. The app asks for a nonce, then shows the account sheet with the website's **Web** client
ID as `serverClientId` and that nonce. Google returns an ID token, which the app sends to `POST /api/app/google`.
The website accepts it only if:

- it is signed with one of Google's current keys (fetched from Google and cached as long as Google allows; fetched
  again when a token names a key that is not in the cache, since Google rotates its keys);
- the issuer is Google, the audience is `GOOGLE_CLIENT_ID`, it has not expired (a minute's leeway for the phone's
  clock), and the email is verified;
- its nonce was issued here and not used before (nonces live in memory, at most 10,000).

The account is Google's `sub`, the same as after the website's own Google sign-in. The ID token is checked and
dropped, never stored or logged. Google needs an **Android** OAuth client in the same Google Cloud project, with the
app's package name `dev.lozhkin.banknoteai` and the SHA-1 fingerprint of the key that signs the APK; that client has
no secret, and the app does not use its ID.

## The API the app uses

The app's screens read what the website's pages show, as JSON (`app/chat.py`). The buttons use the same `/api/`
calls as the website's pages. Every call below needs `Authorization: Bearer <token>`.

### Lists (paged; older clients get everything)

| Call | What it returns |
|---|---|
| `GET /api/chats?limit=10&before=<cursor>` | `{"chats": [...], "next": cursor or null}`: the next `limit` chats (1 to 50), last active first. Pass the response's `next` as `before` for the following page; `null` means no more. |
| `GET /api/chats` (no `limit`) | `{"chats": [...], "next": null}`: all chats, as app versions without paging expect |
| `GET /api/found?page=N` | `{"entries", "page", "pages", "per_page": 20, "total"}`: page N (from 1) of Found, 20 items a page; each entry carries only that page's items and `total_items` (all its items). A page past the end returns the last page (`page` says which). |
| `GET /api/found` (no `page`) | everything, in the same shape |
| `GET /api/photos?page=N` | `{"photos", "page", "pages", "per_page": 20, "total"}`: the saved photos ("My photos"), newest first; each photo has `url` and `thumb_url` |
| `GET /api/photos` (no `page`) | every saved photo, in the same shape |
| `GET /api/chat/<id>/photos/<photo_id>` | the saved JPEG (owner only); `?size=thumb`: at most 320 px on its longest side, made on request and not stored |

Compatibility: new fields are only added; a client that ignores `next`, `page`, `pages`, `per_page`, `total`,
`total_items` or `thumb_url` keeps working, and a call without `limit` or `page` answers as before. Paging reads
the database only: it never makes a Numista, OpenRouter, Tavily or Wikimedia Commons request. The website uses the
same paging: the chat sidebar shows 10 chats and loads 10 more when scrolled near the end (with a **Load more**
button as a fallback); `/found?page=N` and `/photos?page=N` have Previous / Next and page numbers.

### A chat

| Call | Body (JSON unless noted) | What it does |
|---|---|---|
| `POST /api/chats/new` | | `{"id"}` of a new chat |
| `GET /api/chat/<id>` | | the chat page's view (messages, phase, goals, …), its title, whether "By photo" is offered and whether photos are saved |
| `POST /api/chat/<id>/kind` | `{"kind", "wants": {"history", "buy"}}` | Banknote or Coin, with the start choices |
| `POST /api/chat/<id>/method` | `{"method"}` | By photo / By description. Optional: photos and words are taken without it. The website no longer calls it; kept for installed apps |
| `POST /api/chat/<id>/period` | `{"period"}` | Modern / Historical / Unknown |
| `POST /api/chat/<id>/messages` | `{"text"}` | a message |
| `POST /api/chat/<id>/photo` | multipart, field `photos` (one or two files) and optional field `text` | a search by photo, together with the customer's words; taken in the phases `describe` and `await_photos`. `photo_question: true` in an answer or a chat's view: photo and words contradict each other, and the customer is asked which is right. Any typed answer works; the website's two buttons send the messages "The photo is right" and "My description is right" |
| `POST /api/chat/<id>/mine`, `/not-mine`, `/verify`, `/details`, `/figures`, `/history`, `/offers` | `{"number", "revision"}` | Confirm match, Not this one, Check in catalog, More details, Show printing figures, History, Where to buy |
| `POST /api/chat/<id>/more` | `{"revision"}` (optional) | One more search |
| `POST /api/chat/<id>/show-held` | `{}` | show the kept results while a question is open |
| `POST /api/chat/<id>/pictures` | `{"revision"}` | the free pictures of the shown list (once per list) |
| `GET /api/chat/<id>/progress` | | what the running answer is doing |
| `GET /api/chat/<id>/usage` | | the chat's usage totals |
| `POST /api/chat/<id>/delete` | `{"keep_found"}` | deletes the chat (optionally keeping its Found items) |

### Found, photos, settings, account

| Call | Body | What it does |
|---|---|---|
| `POST /api/found/remove` | `{"chat_id", "numista_id", "item_id"}` | removes an item (or a whole entry) from Found |
| `POST /api/photos/<photo_id>/remove` | `{}` | deletes a saved photo; `{"left"}` |
| `GET /api/settings` | | the AI model choices, "Save my photos", whether photos are offered, `has_photos`, the `timezone`, the profile `country` and the `countries` to choose from |
| `POST /api/settings/model` | `{"model"}` | an allowed model id |
| `POST /api/settings/photos` | `{"store"}` | "Save my photos" on or off |
| `POST /api/settings/timezone` | `{"timezone": "Asia/Tokyo"}` | the timezone of the times shown (an IANA name) |
| `POST /api/settings/country` | `{"country": "CZ"}` | the profile country where shop offers are searched |
| `POST /api/account/clear` | `{"confirm": "clear"}` | Clear all data in the account |
| `POST /api/account/remove` | `{"confirm": "remove"}` | Remove my account |

Times in the JSON are UTC (ISO 8601). The website and the app show them in the customer's timezone: Europe/Berlin
unless they chose another in Settings (`app/services/timezones.py`; the same setting for both).

Rules:

- A token works only for `/api/` paths. A request with an `Authorization` header never uses the website's cookie,
  and an invalid or missing token gets `401` with `{"error": …}`.
- Only a SHA-256 hash of each token is stored (table `app_tokens`, or memory without a database). A token stays valid
  for 90 days after its last use.
- A website page's `/api/` call whose session has ended gets the same `401` with "Please sign in again."; only pages
  redirect to the sign-in.
- "Remove my account" revokes all of the customer's tokens and one-time codes. A code belongs to the account that signed
  in: it never makes an account and never opens a newer one of the same customer; the app gets the usual `400` "The
  sign-in has expired. Please sign in again." Sign-ins and the removal take turns per account (`ChatService.sign_in`,
  `sign_in_app`, `app_token_for_code`, `remove_account`), so no token outlives a removal at the same moment. "Clear all data" keeps them, because the account stays.
- The one-time codes are kept in memory: the app runs as one process. A restart during a sign-in only means signing in
  again.
- The code and the token never appear in logs: the access log has no query strings, and no headers are logged.
