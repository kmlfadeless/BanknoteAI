# Reverse proxy logging (nginx)

nginx is configured in the infrastructure repository (`docs/banknote-app.md` there). BanknoteAI's requests are logged
in the server's shared access log with the format `vcombined_noquery` (`log_without_query: true`): host, IP, time,
method, path **without the query string** (`$uri`), protocol, status, size and user agent; **no referrer**, no user
name, no headers. The Google OAuth callback's `code` and `state` therefore never reach the log. The log is rotated
daily and kept for 7 days (an entry at most 8 days); GoAccess and fail2ban read it.

The app keeps **no access log of its own** (`Dockerfile`: gunicorn without `--access-logfile`), so the IP addresses
and chat paths are not logged twice. Its error log is redacted (`app/services/redaction.py`) and names the route
pattern of a failed request, not its path.

Rules for any change to these formats:
- never `$request`, `$request_uri`, `$args`, `$query_string` or `$http_referer` for this app;
- never headers carrying credentials (`$http_authorization`, `$http_cookie`, `$sent_http_set_cookie`);
- `error_log` at `warn` or higher (`info` and `debug` can write request lines with arguments).

Matomo imports only the public pages and the APK download from this log (strict allowlist, infrastructure
`docs/analytics.md`).
