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

Google allows its sign-in only in the phone's browser, never in an app's own web view. The app therefore signs
in the standard way for native apps (RFC 8252 with PKCE; `app/services/app_tokens.py`, `app/auth.py`):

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
