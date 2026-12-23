"""PostgreSQL stores and checkpoints, against the compose database (skipped without DATABASE_URL). Every test run
works in its own schema, which is dropped afterwards."""

import json
import os
import uuid

import pytest

from app.agent.catalog import DemoCatalog
from app.agent.compare import LocalComparator
from app.agent.graph import Dependencies, build_graph
from app.agent.memory import ShortTermMemory
from app.agent.service import ChatService
from app.tools.graph import make_graph_tools
from tests.conftest import FakeQAAgent, ScriptedBrain
from app.db import PostgresResultsStore
from app.services.quota import counter_key
from tests.test_graph import CATALOG_ONLY, DETAILED, LIST

DATABASE_URL = os.environ.get("DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="no DATABASE_URL")


@pytest.fixture
def pool():
    import psycopg

    from app.db import apply_schema, create_pool

    schema = f"test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    pool = create_pool(DATABASE_URL, options=f"-c search_path={schema}")
    apply_schema(pool)
    yield pool
    pool.close()
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA {schema} CASCADE")


def make_service(pool, brain, memory):
    """A fresh service on the same database: what the app gets after a restart."""
    from langgraph.checkpoint.postgres import PostgresSaver

    from app.db import PostgresChatStore, PostgresResultsStore

    checkpointer = PostgresSaver(pool)
    checkpointer.setup()
    store = PostgresResultsStore(pool)
    deps = Dependencies(brain=brain, tools=make_graph_tools(), store=store, qa_agent=FakeQAAgent(), catalog=DemoCatalog(),
                        memory=memory, comparator=LocalComparator())
    service = ChatService(build_graph(deps, checkpointer=checkpointer), store, memory, PostgresChatStore(pool))
    service.remember_user("user-1", "Ann", "ann@example.org")  # signed in once
    service.remember_user("user-2", None, None)
    return service


def test_a_chat_is_saved_per_customer_and_survives_a_restart(pool):
    brain = ScriptedBrain()
    service = make_service(pool, brain, ShortTermMemory())
    service.remember_user("user-1", "Ann", "ann@example.org")
    chat_id = service.new_chat("user-1")
    service.choose_kind("user-1", chat_id, "banknote")
    brain.queue(intent="describe", criteria_update=LIST)
    service.send("user-1", chat_id, "Demo Republic dollars")
    brain.queue(intent="select", selected_numbers=[2])
    service.send("user-1", chat_id, "number 2 is mine")

    restarted = make_service(pool, ScriptedBrain(), ShortTermMemory())  # new process: empty short-term memory
    assert restarted.owns("user-1", chat_id) and not restarted.owns("user-2", chat_id)
    view = restarted.view(chat_id)
    assert view["phase"] == "results" and view["kind"] == "banknote"
    assert [m["role"] for m in view["messages"]] == ["assistant", "user", "assistant", "user", "assistant", "user",
                                                     "assistant"]
    assert "N#D2" in view["messages"][-1]["text"]
    [entry] = restarted.found("user-1")
    assert [i.numista_id for i in entry.items] == ["N#D2"] and restarted.found("user-2") == []

    with pool.connection() as conn:
        chat = conn.execute("SELECT * FROM chats WHERE id = %s", (chat_id,)).fetchone()
        assert (chat["user_id"], chat["item_kind"], chat["method"]) == ("user-1", "banknote", "description")
        assert chat["criteria"]["place_text"] == "Demo Republic"
        assert conn.execute("SELECT name FROM users WHERE id = 'user-1'").fetchone()["name"] == "Ann"
        assert conn.execute("SELECT count(*) AS n FROM messages WHERE chat_id = %s", (chat_id,)).fetchone()["n"] == 7
        results = conn.execute("SELECT number, visible, chosen FROM search_results WHERE chat_id = %s ORDER BY number",
                               (chat_id,)).fetchall()
        assert [(r["number"], r["visible"], r["chosen"]) for r in results] == [
            (1, False, False), (2, True, True), (3, False, False)]  # all kept, only the chosen one in Found


def test_results_visibility_on_postgres(pool):
    brain = ScriptedBrain()
    service = make_service(pool, brain, ShortTermMemory())
    chat_id = service.new_chat("user-1")
    service.choose_kind("user-1", chat_id, "banknote")
    brain.queue(intent="describe", criteria_update=LIST)
    service.send("user-1", chat_id, "Demo Republic dollars")
    [entry] = service.found("user-1")
    assert len(entry.items) == 3 and not entry.exact  # a list without a choice is the outcome
    brain.queue(intent="describe", criteria_update=DETAILED)
    service.send("user-1", chat_id, "red, with an eagle")  # narrower: one card
    store = PostgresResultsStore(pool)
    assert [(r.search_no, r.visible) for r in store.of_chat(chat_id)] == [(1, False)] * 3 + [(2, True)]
    assert [i.numista_id for i in service.found("user-1")[0].items] == ["N#D2"]
    brain.queue(intent="reject")
    service.send("user-1", chat_id, "that's not it")
    assert service.found("user-1") == [] and len(store.of_chat(chat_id)) == 4


def test_no_catalog_data_is_written_to_any_table(pool):
    brain = ScriptedBrain()
    service = make_service(pool, brain, ShortTermMemory())
    chat_id = service.new_chat("user-1")
    service.choose_kind("user-1", chat_id, "banknote")
    brain.queue(intent="describe", criteria_update=LIST)
    service.send("user-1", chat_id, "Demo Republic dollars")
    brain.queue(intent="select", selected_numbers=[1, 2, 3])
    service.send("user-1", chat_id, "all of them are mine")
    shown = json.dumps([service.details(chat_id, n) for n in (1, 2, 3)], ensure_ascii=False)  # "More details"
    assert all(text in shown for text in CATALOG_ONLY)  # the customer sees it

    with pool.connection() as conn:
        tables = [r["table_name"] for r in conn.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = current_schema()").fetchall()]
        assert {"checkpoints", "checkpoint_blobs", "checkpoint_writes", "chats", "messages", "search_results"} <= set(tables)
        for table in tables:
            # Checkpoint blobs are binary (msgpack): searched as bytes, too.
            for row in conn.execute(f"SELECT * FROM {table}").fetchall():
                for value in row.values():
                    data = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False, default=str).encode()
                    for text in CATALOG_ONLY:
                        assert text.encode() not in data, (table, text)


def _rows_of(pool, chat_id):
    with pool.connection() as conn:
        return {table: conn.execute(f"SELECT count(*) AS n FROM {table} WHERE {column} = %s", (chat_id,)).fetchone()["n"]
                for table, column in (("chats", "id"), ("messages", "chat_id"), ("search_results", "chat_id"),
                                      ("checkpoints", "thread_id"), ("checkpoint_writes", "thread_id"))}


def test_deleting_a_chat_on_postgres(pool):
    brain = ScriptedBrain()
    service = make_service(pool, brain, ShortTermMemory())
    kept, gone = [], []
    for target in (kept, gone):
        chat_id = service.new_chat("user-1")
        service.choose_kind("user-1", chat_id, "banknote")
        brain.queue(intent="describe", criteria_update=LIST)
        service.send("user-1", chat_id, "Demo Republic dollars")
        target.append(chat_id)
    [kept], [gone] = kept, gone
    assert [c["id"] for c in service.chats("user-1")] == [gone, kept]
    assert service.chats("user-1")[0]["title"] == "Demo Republic dollars"

    service.delete_chat("user-1", gone, keep_found=False)
    assert set(_rows_of(pool, gone).values()) == {0}  # nothing of it is left, checkpoints included

    service.delete_chat("user-1", kept, keep_found=True)
    assert _rows_of(pool, kept) == {"chats": 1, "messages": 0, "search_results": 3, "checkpoints": 0,
                                    "checkpoint_writes": 0}  # only the stub and the items in Found
    [entry] = service.found("user-1")
    assert entry.chat_deleted and entry.title == "Demo Republic dollars" and service.chats("user-1") == []
    service.remove_from_found("user-1", kept, "N#D1")
    assert [i.numista_id for i in service.found("user-1")[0].items] == ["N#D2", "N#D3"]
    service.remove_from_found("user-1", kept)
    assert set(_rows_of(pool, kept).values()) == {0} and service.found("user-1") == []


def test_the_request_counter_is_shared_and_refuses_before_sending(pool):
    from datetime import UTC, datetime

    from app.services.quota import PostgresQuota, QuotaPolicy, QuotaRefused

    with pool.connection() as conn:
        conn.execute("INSERT INTO users (id, email) VALUES ('q-user', 'q@example.org') ON CONFLICT DO NOTHING")
    now = lambda: datetime(2026, 12, 18, tzinfo=UTC)  # noqa: E731
    quota = PostgresQuota(pool, QuotaPolicy(monthly_limit=103, safety_reserve=100, user_daily_limit=2), now=now)
    quota.reserve("q-user", "search")
    quota.reserve("q-user", "details")
    with pytest.raises(QuotaRefused) as error:  # the customer's daily limit
        quota.reserve("q-user", "search")
    assert error.value.reason == "user_daily"
    quota.reserve(None, "metadata")
    with pytest.raises(QuotaRefused) as error:  # the app's monthly allowance (limit minus reserve)
        quota.reserve(None, "metadata")
    assert error.value.reason == "monthly"
    status = PostgresQuota(pool, quota.policy, now=now).status()  # another process sees the same counts
    assert status["used_by_app"] == 3 and status["remaining"] == 0
    assert status["by_family"] == {"search": 1, "details": 1, "metadata": 1}


def test_the_counter_fails_closed_when_the_database_is_gone():
    from app.services.quota import PostgresQuota, QuotaRefused

    class Broken:
        def connection(self):
            raise OSError("down")

    with pytest.raises(QuotaRefused) as error:
        PostgresQuota(Broken()).reserve("u", "search")
    assert error.value.reason == "store_unavailable"


def test_museum_records_and_open_pictures_are_saved_on_postgres(pool):
    """The fallback sources' data (app/integrations/open_sources.py): saved with the result and in Found."""
    from app.agent.schemas import OpenSourceFact, Picture

    brain = ScriptedBrain()
    service = make_service(pool, brain, ShortTermMemory())
    chat_id = service.new_chat("user-1")
    service.choose_kind("user-1", chat_id, "banknote")
    brain.queue(intent="describe", criteria_update=DETAILED)
    service.send("user-1", chat_id, "red, with an eagle")
    store = PostgresResultsStore(pool)
    [row] = store.of_chat(chat_id)
    assert row.open_sources == []  # the column exists, empty by default
    picture = Picture(file="Demo Republic 20 dollars 2003", image="https://ids.si.edu/ids/thumb/1",
                      page="https://collections.si.edu/1", licence="CC0", source="smithsonian")
    record = OpenSourceFact(source="Smithsonian", url="https://collections.si.edu/1", years="2003",
                            material="cotton paper", dimensions="146 x 73 mm")
    store.set_pictures(chat_id, {row.item_id: [picture]}, {row.item_id: [record]})
    [item] = service.found("user-1")[0].items
    assert item.pictures == [picture] and item.open_sources == [record]
    assert item.pictures[0].source_name == "Smithsonian Open Access"


def test_saved_photos_on_postgres_belong_to_their_chat_and_owner(pool):
    from app.services.photos import PostgresPhotoStore, StoredPhoto

    service = make_service(pool, ScriptedBrain(), ShortTermMemory())
    chat_id = service.new_chat("user-1")
    photos = PostgresPhotoStore(pool)
    photos.save(StoredPhoto("ph_test", chat_id, "user-1", b"\xff\xd8 jpeg bytes"))
    assert photos.get("user-1", chat_id, "ph_test") == b"\xff\xd8 jpeg bytes"
    assert photos.get("user-2", chat_id, "ph_test") is None and photos.get("user-1", "other", "ph_test") is None
    photos.delete_chat(chat_id)
    assert photos.get("user-1", chat_id, "ph_test") is None
    photos.save(StoredPhoto("ph_two", chat_id, "user-1", b"\xff\xd8 two"))
    assert [p["id"] for p in photos.of_user("user-1")] == ["ph_two"] and photos.ids_of_chat(chat_id) == {"ph_two"}
    assert not photos.delete("user-2", "ph_two") and photos.delete("user-1", "ph_two")
    assert photos.of_user("user-1") == []


def test_a_sign_in_code_is_for_its_own_account_on_postgres(pool):
    from app.services.app_tokens import PostgresAppTokens, challenge_of

    service, verifier = make_service(pool, ScriptedBrain(), ShortTermMemory()), "v" * 43
    service.app_tokens = PostgresAppTokens(pool)
    user = {"id": "code-user", "email": "code@example.org", "name": "Code"}

    def code():
        return service.sign_in(user, challenge_of(verifier))[1]
    token, signed_in = service.app_token_for_code(code(), verifier)
    assert signed_in["id"] == "code-user" and service.app_tokens.user_for(token)["id"] == "code-user"
    old, kept = code(), dict(service.sign_in_codes._codes)
    service.remove_account("code-user")
    service.sign_in_codes._codes.update(kept)
    assert service.app_token_for_code(old, verifier) is None and service.account_since("code-user") is None
    service.sign_in(user)  # a new account
    service.sign_in_codes._codes.update(kept)
    assert service.app_token_for_code(old, verifier) is None and service.app_tokens.user_for(token) is None
    service.remove_account("code-user")


def test_removing_an_account_on_postgres_leaves_nothing_of_it(pool):
    brain = ScriptedBrain()
    service = make_service(pool, brain, ShortTermMemory())
    service.remember_user("gone-user", "Gone", "gone@example.org")
    chat_id = service.new_chat("gone-user")
    service.choose_kind("gone-user", chat_id, "banknote")
    brain.queue(intent="describe", criteria_update=LIST)
    service.send("gone-user", chat_id, "Demo Republic dollars")
    service.preferences.set("gone-user", "store_photos", "1")
    from app.services.app_tokens import PostgresAppTokens

    service.app_tokens = PostgresAppTokens(pool)
    service.app_tokens.issue({"id": "gone-user", "email": "gone@example.org", "name": "Gone"})
    service.remove_account("gone-user")
    with pool.connection() as conn:
        for table in ("users WHERE id", "chats WHERE user_id", "search_results WHERE user_id",
                      "user_preferences WHERE user_id", "chat_usage WHERE user_id", "app_tokens WHERE user_id"):
            assert conn.execute(f"SELECT count(*) AS n FROM {table} = %s", ("gone-user",)).fetchone()["n"] == 0
    assert service.chats("user-1") is not None  # the others' data is untouched


def test_the_daily_ai_model_limit_is_shared_through_the_database(pool):
    from datetime import UTC, datetime

    from app.services.quota import PostgresModelAllowance, QuotaRefused

    now = lambda: datetime(2026, 12, 19, 12, tzinfo=UTC)  # noqa: E731
    first = PostgresModelAllowance(pool, 5, now=now)
    first.check("pg-ann")
    first.add("pg-ann", 3)
    PostgresModelAllowance(pool, 5, now=now).add("pg-ann", 2)  # another process adds to the same count
    with pytest.raises(QuotaRefused, match="today's limit of AI answers"):
        first.check("pg-ann")
    first.check("pg-bob")
    with pool.connection() as conn:  # only the counts: provider, customer's pseudonym, day, number
        row = conn.execute("SELECT used FROM api_quota_user WHERE provider = 'openrouter' AND user_id = %s",
                           (counter_key("", "pg-ann"),)).fetchone()
        raw = conn.execute("SELECT count(*) AS n FROM api_quota_user WHERE user_id = 'pg-ann'").fetchone()
    assert row["used"] == 5 and raw["n"] == 0


def test_daily_counters_keep_a_pseudonym_for_today_only_and_survive_account_removal(pool):
    """The janitor's purge deletes earlier days; today's counters written by an older version under the raw account
    id are moved to the pseudonym (added up, so no limit resets); removing the account does not reset them."""
    from datetime import UTC, datetime

    from app.services.quota import PostgresModelAllowance, PostgresQuota, QuotaPolicy, QuotaRefused, counter_key

    day = [datetime(2026, 12, 20, 23, tzinfo=UTC)]
    now = lambda: day[0]  # noqa: E731
    quota = PostgresQuota(pool, QuotaPolicy(monthly_limit=1000, safety_reserve=0, user_daily_limit=3), now=now,
                          secret="k")
    allowance = PostgresModelAllowance(pool, 4, now=now, secret="k")
    quota.reserve("1234567890", "search")
    allowance.add("1234567890", 1)
    with pool.connection() as conn:  # an older version's rows: raw Google account ids, today and yesterday
        conn.execute("INSERT INTO api_quota_user (provider, user_id, day, used) VALUES "
                     "('numista', '1234567890', '2026-12-20', 1), ('openrouter', '1234567890', '2026-12-20', 2), "
                     "('numista', '555', '2026-12-19', 7)")
    quota.purge()
    allowance.purge()
    with pool.connection() as conn:
        rows = conn.execute("SELECT provider, user_id, day, used FROM api_quota_user ORDER BY provider").fetchall()
    key = counter_key("k", "1234567890")
    assert [(r["provider"], r["user_id"], r["day"], r["used"]) for r in rows] == [
        ("numista", key, "2026-12-20", 2), ("openrouter", key, "2026-12-20", 3)]
    quota.reserve("1234567890", "search")  # 3 of 3
    with pytest.raises(QuotaRefused):  # "Remove my account" and a new sign-in: still the same pseudonym
        quota.reserve("1234567890", "search")
    allowance.add("1234567890", 1)
    with pytest.raises(QuotaRefused):
        allowance.check("1234567890")
    day[0] = datetime(2026, 12, 21, 0, 5, tzinfo=UTC)  # the next UTC day: purged, limits start again
    quota.purge()
    allowance.purge()
    with pool.connection() as conn:
        assert conn.execute("SELECT count(*) AS n FROM api_quota_user").fetchone()["n"] == 0
    quota.reserve("1234567890", "search")
    allowance.check("1234567890")


def test_expired_app_tokens_and_their_name_and_email_are_purged(pool):
    from datetime import UTC, datetime, timedelta

    from app.services.app_tokens import PostgresAppTokens

    day = [datetime(2026, 12, 1, tzinfo=UTC)]
    tokens = PostgresAppTokens(pool, now=lambda: day[0])
    old = tokens.issue({"id": "tok-old", "email": "old@example.org", "name": "Old"})
    day[0] += timedelta(days=60)
    fresh = tokens.issue({"id": "tok-new", "email": "new@example.org", "name": "New"})
    day[0] += timedelta(days=31)  # the first is 91 days unused, the second 31
    tokens.purge_expired()
    with pool.connection() as conn:
        left = [r["user_id"] for r in conn.execute("SELECT user_id FROM app_tokens").fetchall()]
    assert left == ["tok-new"] and tokens.user_for(old) is None and tokens.user_for(fresh)["id"] == "tok-new"


def test_app_tokens_on_postgres_keep_only_a_hash_and_go_with_the_account(pool):
    from app.services.app_tokens import PostgresAppTokens

    tokens = PostgresAppTokens(pool)
    first = tokens.issue({"id": "pg-ann", "email": "ann@example.org", "name": "Ann"})
    second = PostgresAppTokens(pool).issue({"id": "pg-ann", "email": "ann@example.org", "name": "Ann"})
    other = tokens.issue({"id": "pg-bob", "email": "bob@example.org", "name": "Bob"})
    assert PostgresAppTokens(pool).user_for(first)["email"] == "ann@example.org"  # after a restart too
    with pool.connection() as conn:
        rows = conn.execute("SELECT token_hash FROM app_tokens").fetchall()
    assert len(rows) == 3 and not {first, second, other} & {r["token_hash"] for r in rows}
    tokens.revoke(first)
    assert tokens.user_for(first) is None and tokens.user_for(second) is not None
    tokens.revoke_user("pg-ann")
    assert tokens.user_for(second) is None and tokens.user_for(other)["id"] == "pg-bob"


def test_two_shop_searches_of_one_customer_at_once_take_the_last_one_only_once(pool):
    """The shop limit is reserved in one statement: two simultaneous reservations of the same
    customer's last search, through two allowances (two processes), give exactly one."""
    import threading
    from datetime import UTC, datetime

    from app.services.quota import PostgresModelAllowance, QuotaRefused

    now = lambda: datetime(2026, 12, 21, 12, tzinfo=UTC)  # noqa: E731
    PostgresModelAllowance(pool, 3, now=now, provider="shop_search").add("pg-cat", 2)  # one left
    start, outcomes = threading.Barrier(2), []

    def reserve():
        allowance = PostgresModelAllowance(pool, 3, now=now, provider="shop_search")
        start.wait()
        try:
            allowance.reserve("pg-cat")
            outcomes.append("reserved")
        except QuotaRefused:
            outcomes.append("refused")
    threads = [threading.Thread(target=reserve) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(outcomes) == ["refused", "reserved"]
    allowance = PostgresModelAllowance(pool, 3, now=now, provider="shop_search")
    allowance.release("pg-cat")  # a reserved search that was not sent
    allowance.reserve("pg-cat")
    with pytest.raises(QuotaRefused):
        allowance.reserve("pg-cat")
    with pytest.raises(QuotaRefused):
        PostgresModelAllowance(pool, 3, now=now, provider="shop_search").check("pg-cat")


def test_paged_lists_on_postgres_are_stable_complete_and_per_owner(pool):
    """Chats by cursor (identical times are ordered by id), Found and saved photos by offset: no repeats, no gaps,
    nothing of another customer."""
    from datetime import UTC, datetime

    from app.agent.schemas import ResultRef
    from app.db import PostgresChatStore
    from app.services.photos import PostgresPhotoStore, StoredPhoto

    chats, results, photos = PostgresChatStore(pool), PostgresResultsStore(pool), PostgresPhotoStore(pool)
    same = datetime(2026, 12, 21, 12, 0, tzinfo=UTC)
    for user, count in (("user-1", 23), ("user-2", 4)):
        chats.remember_user(user, None, None)
        for n in range(count):
            chats.create(f"{user}-c{n:02d}", user)
    with pool.connection() as conn:
        conn.execute("UPDATE chats SET updated_at = %s", (same,))
    shown, before = [], None
    while True:
        page = chats.chats_of("user-1", 10, before)
        shown += [c["id"] for c in page]
        if len(page) < 10:
            break
        before = (page[-1]["updated_at"], page[-1]["id"])
    assert shown == sorted((f"user-1-c{n:02d}" for n in range(23)), reverse=True)
    assert [c["id"] for c in chats.chats_of("user-1")] == shown  # without a limit: all, in the same order
    refs = [ResultRef(id=f"i{n}", number=n, kind="banknote", numista_id=f"N#{n}") for n in range(1, 26)]
    results.add("user-1-c00", "user-1", "banknote", refs)
    results.add("user-2-c00", "user-2", "banknote", refs[:5])
    pages = [results.list_for_user("user-1", offset, 20) for offset in (0, 20)]
    items = [i.item_id for entries in pages for e in entries for i in e.items]
    assert len(items) == len(set(items)) == 25 and results.found_counts("user-1") == {"user-1-c00": 25}
    for n in range(22):
        photos.save(StoredPhoto(f"ph_{n:02d}", "user-1-c01", "user-1", b"\xff\xd8", created_at=same))
    photos.save(StoredPhoto("ph_other", "user-2-c01", "user-2", b"\xff\xd8"))
    with pool.connection() as conn:  # saved at the same moment: ordered by id
        conn.execute("UPDATE chat_photos SET created_at = %s", (same,))
    second = photos.of_user("user-1", 20, 20)
    assert [p["id"] for p in second] == ["ph_20", "ph_21"] and photos.count_of_user("user-1") == 22


def test_a_message_with_characters_postgres_refuses_is_saved_without_them(pool):
    brain = ScriptedBrain()
    service = make_service(pool, brain, ShortTermMemory())
    service.remember_user("nul-user", None, None)
    chat_id = service.new_chat("nul-user")
    service.choose_kind("nul-user", chat_id, "banknote")
    brain.queue(intent="describe", criteria_update=LIST)
    service.send("nul-user", chat_id, "Demo Republic\0 dollars \ud800")
    assert "Demo Republic dollars" in [m["text"] for m in service.view(chat_id)["messages"]]
    service.remove_account("nul-user")


def test_the_account_row_says_since_when_and_only_a_sign_in_makes_one(pool):
    import psycopg

    from app.db import PostgresChatStore

    chats = PostgresChatStore(pool)
    assert chats.account_since("since-user") is None
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        chats.create("since-chat", "since-user")
    chats.remember_user("since-user", "S", None)
    since = chats.account_since("since-user")
    chats.remember_user("since-user", "S2", None)  # signed in again: the same account
    assert since and chats.account_since("since-user") == since
    chats.forget_user("since-user")
    chats.remember_user("since-user", "S", None)
    assert chats.account_since("since-user") != since
    chats.forget_user("since-user")
