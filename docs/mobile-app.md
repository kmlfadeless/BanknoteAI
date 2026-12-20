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

The app's screens read what the website's pages show, as JSON (`app/chat.py`). The buttons use the same `/api/`
calls as the website's pages.

| Call | What it returns |
|---|---|
| `GET /api/chats` | the chat list, last active first |
| `POST /api/chats/new` | `{"id"}` of a new chat |
| `GET /api/chat/<id>` | the chat page's view (messages, phase, …), its title, and whether "By photo" is offered |
| `GET /api/found` | the Found list |
| `GET /api/photos` | the saved photos ("My photos") |
| `GET /api/settings` | the AI model choices, "Save my photos", whether photos are offered, and the `timezone` |
| `POST /api/settings/timezone` | `{"timezone": "Asia/Tokyo"}` saves the timezone of the times shown (an IANA name) |

Times in the JSON are UTC (ISO 8601). The website and the app show them in the customer's timezone: Europe/Berlin
unless they chose another in Settings (`app/services/timezones.py`; the same setting for both).

Rules:

- A token works only for `/api/` paths. A request with an `Authorization` header never uses the website's cookie,
  and an invalid or missing token gets `401` with `{"error": …}`.
- Only a SHA-256 hash of each token is stored (table `app_tokens`, or memory without a database). A token stays valid
  for 90 days after its last use.
- "Remove my account" revokes all of the customer's tokens. "Clear all data" keeps them, because the account stays.
- The one-time codes are kept in memory: the app runs as one process. A restart during a sign-in only means signing in
  again.
- The code and the token never appear in logs: the access log has no query strings, and no headers are logged.
