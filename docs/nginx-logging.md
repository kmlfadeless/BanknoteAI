# Reverse proxy logging (nginx)

The application redacts its own logs (`app/services/redaction.py`), and gunicorn's access log no longer contains
query strings or referrers (`Dockerfile`, `--access-logformat`). The reverse proxy in front of the app is
configured in the infrastructure repository, not here. Its default `combined` log format still writes:
- `$request`: the full request line, including the query string. The Google OAuth callback carries `code` and
  `state` (`/auth/google/callback?code=…&state=…`).
- `$http_referer`: can carry the same query string.

## Required change (infrastructure repository, `banknote_app` role)

1. Define a log format without query strings and without the referrer:

```nginx
# http { } context
log_format banknote_noquery '$remote_addr [$time_local] "$request_method $uri $server_protocol" '
                            '$status $body_bytes_sent $request_time';
```

   `$uri` is the normalised path without arguments. Do **not** use `$request`, `$request_uri`, `$args`,
   `$query_string` or `$http_referer`.

2. Use it for the app's server block:

```nginx
access_log /var/log/nginx/banknote.access.log banknote_noquery;
```

3. Never log headers carrying credentials. No custom format may include `$http_authorization`, `$http_cookie`,
   `$sent_http_set_cookie` or `$http_x_api_key`.

4. Optional: drop the callback from the access log entirely.

```nginx
location = /auth/google/callback { access_log off; proxy_pass http://banknote_app; }
```

5. Keep the `error_log` level at `warn` or higher: `info` and `debug` can write request lines with arguments.

## Check after deployment

```sh
grep -E 'code=|state=|token=' /var/log/nginx/banknote.access.log   # must print nothing
```

Existing log files written with the old format may contain authorization codes. They are single-use and expire
within minutes, but rotate the files out per the retention policy.
