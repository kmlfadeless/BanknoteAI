"""PostgreSQL: customers, their chats, the messages and every search result shown (per customer, per chat; the
visible ones make the Found list), plus LangGraph's checkpoint tables (the full graph state of every chat, so a
chat continues where it stopped after a restart).

Numista's terms: no table holds catalog data. Messages are saved in our own words (list numbers, N# and our LLM
identification); results keep the N#, its link, our scores and LLM-generated texts only.

The schema is applied at start (CREATE ... IF NOT EXISTS); LangGraph creates and migrates its own tables
(`PostgresSaver.setup()`).
"""

from __future__ import annotations

from datetime import UTC

from psycopg import Connection, Cursor
from psycopg.rows import DictRow, dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from app.agent.results import StoredResult, found_entries, saved_status
from app.agent.schemas import FoundEntry, ItemKind, ResultRef

Pool = ConnectionPool[Connection[DictRow]]

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            text PRIMARY KEY,               -- Google account id ("sub")
    name          text,
    email         text,
    created_at    timestamptz NOT NULL DEFAULT now(),
    last_seen_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chats (
    id          text PRIMARY KEY,                 -- also the LangGraph thread id
    user_id     text NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    item_kind   text CHECK (item_kind IN ('banknote', 'coin')),
    method      text CHECK (method IN ('description', 'photo')),
    phase       text NOT NULL,
    criteria    jsonb NOT NULL DEFAULT '{}',      -- everything the customer described (SearchCriteria)
    created_at  timestamptz NOT NULL DEFAULT now(),
    updated_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS chats_by_user ON chats (user_id, created_at DESC);
ALTER TABLE chats ADD COLUMN IF NOT EXISTS title text;              -- the customer's first description, shortened
ALTER TABLE chats ADD COLUMN IF NOT EXISTS deleted_at timestamptz;  -- deleted, only kept for its items in Found
-- The chat list, last active first, one page at a time (PostgresChatStore.chats_of).
CREATE INDEX IF NOT EXISTS chats_by_activity ON chats (user_id, updated_at DESC, id DESC) WHERE deleted_at IS NULL;

CREATE TABLE IF NOT EXISTS messages (
    id          bigserial PRIMARY KEY,
    chat_id     text NOT NULL REFERENCES chats (id) ON DELETE CASCADE,
    role        text NOT NULL CHECK (role IN ('user', 'assistant')),
    text        text NOT NULL,                    -- our own words: no catalog (Numista) data
    created_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS messages_by_chat ON messages (chat_id, id);


CREATE TABLE IF NOT EXISTS search_results (      -- every result shown in a chat
    chat_id        text NOT NULL REFERENCES chats (id) ON DELETE CASCADE,
    search_no      integer NOT NULL,              -- 1, 2, ... per chat: every new list shown
    number         integer NOT NULL,              -- its number in that list
    user_id        text NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    kind           text NOT NULL,
    item_id        text NOT NULL,
    numista_id     text NOT NULL,                 -- "N#12345": the only Numista data allowed
    url            text,                          -- built from the N#
    score          real NOT NULL DEFAULT 0,       -- our local comparison
    side_mismatch  boolean NOT NULL DEFAULT false,
    title          text,                          -- from our LLM identification
    years          text,
    description    text,
    pictures       jsonb NOT NULL DEFAULT '[]', -- Wikimedia Commons pictures (link, author, licence), never Numista's
    visible        boolean NOT NULL DEFAULT false, -- part of the chat's current outcome: shown in Found
    chosen         boolean NOT NULL DEFAULT false, -- chosen by the customer
    created_at     timestamptz NOT NULL DEFAULT now(),
    updated_at     timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (chat_id, search_no, number)
);
CREATE INDEX IF NOT EXISTS search_results_found ON search_results (user_id) WHERE visible;
ALTER TABLE search_results ADD COLUMN IF NOT EXISTS pictures jsonb NOT NULL DEFAULT '[]';
-- An AI suggestion's status ("AI suggestion, not verified in the catalog"), its numista_id is '' until matched.
ALTER TABLE search_results ADD COLUMN IF NOT EXISTS status text NOT NULL DEFAULT '';
-- Museum records that show the item (Smithsonian Open Access, Europeana in older rows: link and CC0 facts), never Numista's data.
ALTER TABLE search_results ADD COLUMN IF NOT EXISTS open_sources jsonb NOT NULL DEFAULT '[]';

-- Catalog request allowance (app/services/quota.py): aggregate counters only, no catalog content.
CREATE TABLE IF NOT EXISTS api_quota (
    provider    text NOT NULL,
    period      text NOT NULL,                   -- "2026-12"
    used        integer NOT NULL DEFAULT 0,      -- attempts reserved by this app (sent or not answered)
    updated_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (provider, period)
);
CREATE TABLE IF NOT EXISTS api_quota_user (
    provider    text NOT NULL,
    user_id     text NOT NULL,                   -- "p:" + keyed pseudonym of the account (quota.counter_key)
    day         text NOT NULL,                   -- "2026-12-18": earlier days are purged (quota.purge_user_counters)
    used        integer NOT NULL DEFAULT 0,
    PRIMARY KEY (provider, user_id, day)
);
CREATE TABLE IF NOT EXISTS api_quota_family (
    provider    text NOT NULL,
    period      text NOT NULL,
    family      text NOT NULL,                   -- search | metadata | details | figures
    used        integer NOT NULL DEFAULT 0,
    PRIMARY KEY (provider, period, family)
);

-- The customer's model choice and other preferences (app/services/models.py).
CREATE TABLE IF NOT EXISTS user_preferences (
    user_id     text NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    key         text NOT NULL,
    value       text NOT NULL,
    updated_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, key)
);

-- Usage per message (app/services/usage.py): counts, durations, model names and costs, no content.
CREATE TABLE IF NOT EXISTS chat_usage (
    id          bigserial PRIMARY KEY,
    chat_id     text NOT NULL REFERENCES chats (id) ON DELETE CASCADE,
    user_id     text NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    created_at  timestamptz NOT NULL DEFAULT now(),
    summary     jsonb NOT NULL
);
CREATE INDEX IF NOT EXISTS chat_usage_by_chat ON chat_usage (chat_id, id);

-- The customer's own photos, only with "Save my photos" on (app/services/photos.py): shrunk JPEG, no EXIF.
CREATE TABLE IF NOT EXISTS chat_photos (
    id          text PRIMARY KEY,
    chat_id     text NOT NULL REFERENCES chats (id) ON DELETE CASCADE,
    user_id     text NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    jpeg        bytea NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS chat_photos_by_chat ON chat_photos (chat_id);
CREATE INDEX IF NOT EXISTS chat_photos_by_user ON chat_photos (user_id, created_at DESC);

-- The customer's tool switches (formerly on "Search settings", no longer applied: app/tools/settings.py).
CREATE TABLE IF NOT EXISTS user_tool_settings (
    user_id     text NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    tool        text NOT NULL,
    enabled     boolean NOT NULL,
    updated_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, tool)
);

-- Sign-ins of the Android app (app/services/app_tokens.py): a hash of each token, never the token itself.
CREATE TABLE IF NOT EXISTS app_tokens (
    token_hash    text PRIMARY KEY,               -- SHA-256 of the token
    user_id       text NOT NULL,                  -- Google account id (deleted by "Remove my account")
    name          text,
    email         text,
    created_at    timestamptz NOT NULL DEFAULT now(),
    last_used_at  timestamptz NOT NULL DEFAULT now(),
    expires_at    timestamptz NOT NULL            -- 90 days after the last use
);
CREATE INDEX IF NOT EXISTS app_tokens_by_user ON app_tokens (user_id);
"""


def create_pool(url: str, **kwargs) -> Pool:
    """Settings LangGraph's PostgresSaver needs: autocommit, dict rows, no prepared statements."""
    return ConnectionPool(url, min_size=1, max_size=10, open=True, connection_class=Connection[DictRow],
                          kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row} | kwargs)


def _only(cursor: Cursor[DictRow]) -> DictRow:
    """The row of a query that always has one."""
    row = cursor.fetchone()
    if row is None:
        raise LookupError("the query returned no row")
    return row


def apply_schema(pool: Pool) -> None:
    with pool.connection() as conn, conn.transaction():
        for statement in SCHEMA.split(";"):  # one statement per call (psycopg's extended protocol)
            if statement.strip():
                conn.execute(statement)


class PostgresChatStore:
    """Chats per customer: owner, phase, criteria and the messages (as saved, in our own words)."""

    def __init__(self, pool: Pool) -> None:
        self._pool = pool

    def remember_user(self, user_id: str, name: str | None, email: str | None) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                """INSERT INTO users (id, name, email) VALUES (%s, %s, %s)
                   ON CONFLICT (id) DO UPDATE SET name = EXCLUDED.name, email = EXCLUDED.email, last_seen_at = now()""",
                (user_id, name, email),
            )

    def account_since(self, user_id: str) -> str | None:
        with self._pool.connection() as conn:
            row = conn.execute("SELECT created_at FROM users WHERE id = %s", (user_id,)).fetchone()
        return row["created_at"].astimezone(UTC).isoformat() if row else None

    def create(self, chat_id: str, user_id: str) -> None:
        with self._pool.connection() as conn:  # the account's row must exist: a removed account is never made again here
            conn.execute("INSERT INTO chats (id, user_id, phase) VALUES (%s, %s, 'choose_kind')", (chat_id, user_id))

    def owner(self, chat_id: str) -> str | None:
        with self._pool.connection() as conn:
            row = conn.execute("SELECT user_id FROM chats WHERE id = %s AND deleted_at IS NULL",
                               (chat_id,)).fetchone()
        return row["user_id"] if row else None

    def record(self, chat_id: str, state: dict, messages: list[tuple[str, str]], title: str | None = None) -> None:
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(
                """UPDATE chats SET item_kind = %s, method = %s, phase = %s, criteria = %s,
                                    title = coalesce(title, %s), updated_at = now()
                   WHERE id = %s""",
                (state.get("item_kind"), state.get("method"), state.get("phase") or "choose_kind",
                 Jsonb(state.get("criteria") or {}), title, chat_id),
            )
            with conn.cursor() as cursor:
                cursor.executemany("INSERT INTO messages (chat_id, role, text) VALUES (%s, %s, %s)",
                                   [(chat_id, role, text) for role, text in messages])

    def chats_of(self, user_id: str, limit: int | None = None, before: tuple | None = None) -> list[dict]:
        after_at, after_id = before if before is not None else (None, None)
        with self._pool.connection() as conn:
            return conn.execute(
                """SELECT id, title, item_kind, phase, updated_at FROM chats
                   WHERE user_id = %s AND deleted_at IS NULL
                     AND (%s::timestamptz IS NULL OR (updated_at, id) < (%s::timestamptz, %s::text))
                   ORDER BY updated_at DESC, id DESC LIMIT %s""",
                (user_id, after_at, after_at, after_id, limit),
            ).fetchall()

    def unused(self, user_id: str) -> str | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                """SELECT id FROM chats WHERE user_id = %s AND deleted_at IS NULL AND phase = 'choose_kind'
                   ORDER BY updated_at DESC LIMIT 1""",
                (user_id,),
            ).fetchone()
        return row["id"] if row else None

    def titles(self, user_id: str) -> dict[str, dict]:
        with self._pool.connection() as conn:
            rows = conn.execute("SELECT id, title, item_kind, deleted_at FROM chats WHERE user_id = %s",
                                (user_id,)).fetchall()
        return {r["id"]: {"title": r["title"], "item_kind": r["item_kind"], "deleted": r["deleted_at"] is not None}
                for r in rows}

    def forget_user(self, user_id: str) -> None:
        """The account row (name, email); everything that refers to it goes with it (ON DELETE CASCADE)."""
        with self._pool.connection() as conn:
            conn.execute("DELETE FROM users WHERE id = %s", (user_id,))

    def delete(self, chat_id: str, keep_stub: bool) -> None:
        with self._pool.connection() as conn, conn.transaction():
            if keep_stub:
                conn.execute("DELETE FROM messages WHERE chat_id = %s", (chat_id,))
                conn.execute("""UPDATE chats SET deleted_at = now(), phase = 'deleted', criteria = '{}',
                                                 updated_at = now() WHERE id = %s""", (chat_id,))
            else:
                conn.execute("DELETE FROM chats WHERE id = %s", (chat_id,))  # messages and results: cascade


class PostgresResultsStore:
    """Every result shown, with its visibility (app/agent/results.py explains the rules)."""

    def __init__(self, pool: Pool) -> None:
        self._pool = pool

    def add(self, chat_id: str, user_id: str, kind: ItemKind, refs: list[ResultRef], visible: bool = True) -> None:
        with self._pool.connection() as conn, conn.transaction():
            row = _only(conn.execute("SELECT coalesce(max(search_no), 0) + 1 AS n FROM search_results WHERE chat_id = %s",
                                     (chat_id,)))
            if visible:
                conn.execute("""UPDATE search_results SET visible = false, chosen = false, updated_at = now()
                                WHERE chat_id = %s AND visible""", (chat_id,))
            rows = [StoredResult.from_ref(chat_id, user_id, kind, row["n"], ref, visible) for ref in refs]
            with conn.cursor() as cursor:
                cursor.executemany(
                    """INSERT INTO search_results (chat_id, search_no, number, user_id, kind, item_id, numista_id, url,
                                                   score, side_mismatch, title, years, description, pictures, visible,
                                                   chosen, status, open_sources)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                    [(r.chat_id, r.search_no, r.number, r.user_id, r.kind, r.item_id, r.numista_id, r.url, r.score,
                      r.side_mismatch, r.title, r.years, r.description, Jsonb([p.model_dump() for p in r.pictures]),
                      r.visible, r.chosen, r.status, Jsonb([f.model_dump() for f in r.open_sources]))
                     for r in rows],
                )

    def set_pictures(self, chat_id: str, pictures: dict, sources: dict | None = None) -> None:
        """Open-licence pictures (and museum records) found after the list was saved (lazy enrichment): the latest
        list of the chat."""
        latest = "AND search_no = (SELECT max(search_no) FROM search_results WHERE chat_id = %s)"
        with self._pool.connection() as conn, conn.transaction():
            for item_id, found in pictures.items():
                conn.execute(
                    f"""UPDATE search_results SET pictures = %s, updated_at = now()
                        WHERE chat_id = %s AND item_id = %s {latest}""",  # noqa: S608 (`latest` is fixed text above, the values are parameters)
                    (Jsonb([p.model_dump() for p in found]), chat_id, item_id, chat_id))
            for item_id, facts in (sources or {}).items():
                conn.execute(
                    f"""UPDATE search_results SET open_sources = %s, updated_at = now()
                        WHERE chat_id = %s AND item_id = %s {latest}""",  # noqa: S608 (`latest` is fixed text above, the values are parameters)
                    (Jsonb([f.model_dump() for f in facts]), chat_id, item_id, chat_id))

    def choose(self, chat_id: str, item_ids: list[str]) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                """UPDATE search_results r
                   SET visible = hit, chosen = hit, updated_at = now()
                   FROM (SELECT search_no, number,
                                search_no = max(search_no) OVER () AND item_id = ANY(%s) AS hit
                         FROM search_results WHERE chat_id = %s) h
                   WHERE r.chat_id = %s AND r.search_no = h.search_no AND r.number = h.number""",
                (item_ids, chat_id, chat_id),
            )

    def save(self, chat_id: str, item_ids: list[str]) -> None:
        if item_ids:
            with self._pool.connection() as conn:
                conn.execute(
                    """UPDATE search_results r SET visible = true, chosen = true, updated_at = now()
                       WHERE r.chat_id = %s AND r.item_id = ANY(%s)
                         AND r.search_no = (SELECT max(s.search_no) FROM search_results s
                                            WHERE s.chat_id = r.chat_id AND s.item_id = r.item_id)""",
                    (chat_id, item_ids),
                )

    def update(self, chat_id: str, ref: ResultRef) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                """UPDATE search_results SET numista_id = %s, url = %s, status = %s, updated_at = now()
                   WHERE chat_id = %s AND item_id = %s
                     AND search_no = (SELECT max(search_no) FROM search_results WHERE chat_id = %s)""",
                (ref.numista_id, ref.url, saved_status(ref), chat_id, ref.id, chat_id))

    def hide(self, chat_id: str, item_ids: list[str]) -> None:
        if item_ids:
            with self._pool.connection() as conn:
                conn.execute("""UPDATE search_results SET visible = false, chosen = false, updated_at = now()
                                WHERE chat_id = %s AND item_id = ANY(%s)""", (chat_id, item_ids))

    def of_chat(self, chat_id: str) -> list[StoredResult]:
        with self._pool.connection() as conn:
            rows = conn.execute("SELECT * FROM search_results WHERE chat_id = %s ORDER BY search_no, number",
                                (chat_id,)).fetchall()
        return [StoredResult(**_result_fields(r)) for r in rows]

    def list_for_user(self, user_id: str, offset: int = 0, limit: int | None = None) -> list[FoundEntry]:
        """The Found list: visible results, newest chat first (ties by chat id, then the item's place in its list,
        so pages never overlap); offset/limit count items."""
        with self._pool.connection() as conn:
            rows = conn.execute(
                """SELECT r.* FROM search_results r JOIN chats c ON c.id = r.chat_id
                   WHERE r.user_id = %s AND r.visible
                   ORDER BY c.created_at DESC, r.chat_id DESC, r.search_no, r.number, r.item_id
                   OFFSET %s LIMIT %s""",
                (user_id, offset, limit),
            ).fetchall()
        return found_entries([StoredResult(**_result_fields(r)) for r in rows])

    def found_counts(self, user_id: str) -> dict[str, int]:
        with self._pool.connection() as conn:
            rows = conn.execute("""SELECT chat_id, count(*) AS n FROM search_results WHERE user_id = %s AND visible
                                   GROUP BY chat_id""", (user_id,)).fetchall()
        return {r["chat_id"]: r["n"] for r in rows}

    def remove_from_found(self, user_id: str, chat_id: str, numista_id: str | None = None,
                          item_id: str | None = None) -> int:
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(
                """UPDATE search_results SET visible = false, updated_at = now()
                   WHERE user_id = %s AND chat_id = %s AND visible AND (%s::text IS NULL OR numista_id = %s)
                     AND (%s::text IS NULL OR item_id = %s)""",
                (user_id, chat_id, numista_id, numista_id, item_id, item_id),
            )
            row = _only(conn.execute("SELECT count(*) AS n FROM search_results WHERE chat_id = %s AND visible",
                                     (chat_id,)))
        return row["n"]

    def delete_chat(self, chat_id: str, keep_found: bool) -> None:
        with self._pool.connection() as conn:
            conn.execute("DELETE FROM search_results WHERE chat_id = %s AND NOT (%s AND visible)",
                         (chat_id, keep_found))


def _result_fields(row: dict) -> dict:
    return {k: v for k, v in row.items() if k in StoredResult.model_fields}
