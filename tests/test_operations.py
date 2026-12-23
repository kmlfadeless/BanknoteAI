"""Usage and cost reporting, model choice, help, and the lifecycle of short-term memory."""

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
import yaml
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from app.agent.memory import ShortTermMemory
from app.agent.schemas import ItemDetails
from app.services import models, usage


def finished(recorder, node, model, tokens=(100, 20), cost=None):
    run = uuid4()
    recorder.on_chat_model_start({"kwargs": {"model_name": model}}, [[]], run_id=run,
                                 metadata={"langgraph_node": node, "ls_model_name": model})
    message = AIMessage("x", usage_metadata={"input_tokens": tokens[0], "output_tokens": tokens[1],
                                             "total_tokens": sum(tokens)},
                        response_metadata={"token_usage": {"cost": cost}} if cost is not None else {})
    recorder.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]), run_id=run)


def test_usage_per_role_with_honest_cost_sources():
    prices = usage.PriceTable.parse("model-b=1.0/4.0", version="2026-12-18")
    recorder = usage.UsageRecorder(prices)
    finished(recorder, "analyze_input", "model-a", cost=0.0021)  # reported by the provider
    finished(recorder, "answer_question", "model-b", tokens=(1000, 500))  # price table: 0.001 + 0.002
    turn = {"used": {"catalog_search": 1, "catalog_metadata": 2, "tool_calls": 3, "picture_queries": 2},
            "events": [{"family": "search", "outcome": "reused"}], "seconds": 1.5}
    summary = recorder.summary(turn)
    assert summary["by_role"]["analysis"]["calls"] == 1 and summary["by_role"]["qa"]["tokens_in"] == 1000
    assert summary["cost_usd"] == pytest.approx(0.0051) and summary["cost_source"] == "price_table+provider"
    assert summary["cost_complete"] and summary["price_table"] == "2026-12-18" and summary["currency"] == "USD"
    assert summary["catalog_requests"] == {"search": 1, "metadata": 2} and summary["catalog_reused"] == 1
    finished(recorder, "identify_item", "model-c")  # no cost anywhere: unknown, total incomplete
    assert not recorder.summary(turn)["cost_complete"]


def test_chat_totals_and_the_page_shows_them(chat):
    chat.start()
    reply = chat.say(intent="describe", criteria_update={"place": "Demo Republic", "denomination": "Dollar",
                                                          "currency": "Demo Dollar", "era": "unknown"})
    assert reply["usage"]["message"]["currency"] == "USD" and reply["usage"]["chat"]["messages"] >= 1
    assert chat.service.usage_of(chat.id)["messages"] == reply["usage"]["chat"]["messages"]
    chat.service.delete_chat("user-1", chat.id, keep_found=False)
    assert chat.service.usage_of(chat.id) == {}


def test_models_come_from_the_allowlist_with_role_fallbacks():
    choices = models.parse_choices("small/model|Small|structured;big/model|Big|tools,structured", "default/model")
    assert [c.id for c in choices] == ["default/model", "small/model", "big/model"]
    made = []
    pool = models.ModelPool(lambda model_id: made.append(model_id) or model_id, choices, "default/model",
                            {"qa": "big/model"})
    assert pool.for_role("analysis") == "default/model" and pool.for_role("qa") == "big/model"
    with models.selected("small/model"):
        assert pool.for_role("analysis") == "small/model"
        assert pool.for_role("search") == "default/model"  # no tool calling: the role default
    with models.selected("evil/model"):  # not allowed: ignored
        assert pool.for_role("analysis") == "default/model"
    assert made.count("default/model") == 1  # created once


def test_the_customer_chooses_an_allowed_model(chat, client):
    from app.agent.service import ChatStateError

    choices = models.parse_choices("small/model|Small|structured", "default/model")
    chat.service.models = models.ModelPool(lambda m: m, choices, "default/model")
    with pytest.raises(ChatStateError):
        chat.service.choose_model("user-1", "not/allowed")
    assert client.post("/api/settings/model", json={"model": "not/allowed"}).status_code == 400
    assert client.post("/api/settings/model", json={"model": "small/model"}).get_json()["chosen"] == "small/model"
    assert chat.service.model_of("user-1") == "small/model" and chat.service.model_of("user-2") is None


def test_help_and_usage_pages(chat, client):
    page = client.get("/help").get_data(as_text=True)
    assert "Save my photos" in page and "Source: Numista" in page and "add one or two photos" in page
    assert "russia" not in page.lower()  # the examples name other countries
    assert client.get(f"/api/chat/{chat.id}/usage").status_code == 200
    assert client.get("/api/chat/someone-elses/usage").status_code == 404


def test_short_term_memory_is_bounded_and_expires_on_schedule(monkeypatch):
    from app.agent import memory as module

    now = [0.0]
    store = ShortTermMemory(ttl_seconds=10, clock=lambda: now[0])
    monkeypatch.setattr(module, "MAX_CHATS", 2)
    monkeypatch.setattr(module, "MAX_ITEMS_PER_CHAT", 3)
    item = ItemDetails(id="x", kind="banknote", title="t", country="c", years="1", denomination="1", currency="",
                       short_description="", obverse="", reverse="")
    store.put("a", [item.model_copy(update={"id": f"i{n}"}) for n in range(5)])
    assert store.stats()["items"] == 3 and store.get("a", "i0") is None and store.get("a", "i4")
    now[0] = 1
    store.put("b", [item])
    now[0] = 2
    store.put("c", [item])  # three chats: the least recently used ("a") goes
    assert store.stats()["chats"] == 2 and store.get("a", "i4") is None
    now[0] = 20
    assert store.purge() == 0  # expired by the schedule, without anyone reading


from tests.test_chats import client  # noqa: E402,F401  (the logged-in page client)


def test_the_usage_recorder_survives_langchain_config_merging():
    """LangChain merges callback managers with sets (a bound runnable inside a run): the recorder must be hashable."""
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from langchain_core.prompts import ChatPromptTemplate

    from app.services.usage import UsageRecorder

    recorder = UsageRecorder()
    chain = ChatPromptTemplate.from_messages([("human", "{q}")]) | FakeListChatModel(responses=["ok"]).with_config(
        {"tags": ["analysis"]})
    assert chain.invoke({"q": "a cow"}, config={"callbacks": [recorder]}).content == "ok"
    assert hash(recorder) and len(recorder.calls) == 1


def test_the_legal_pages_name_the_picture_sources_the_photos_and_the_models():
    from app import create_app
    from config import Config

    class Legal(Config):
        TESTING, LLM_MODEL = True, "google/gemini-3.8-flash"
        LLM_MODEL_CHOICES = "anthropic/claude-haiku-5.5|Claude Haiku 5.5|tools,structured"

    client = create_app(Legal).test_client()
    privacy = " ".join(client.get("/privacy").get_data(as_text=True).split())
    terms = " ".join(client.get("/terms").get_data(as_text=True).split())
    for page in (privacy, terms):
        assert "Wikimedia Commons" in page and "Smithsonian Open Access" in page
        assert "Claude Haiku 5.5" in page and "google/gemini-3.8-flash" in page
    assert "sent to our AI provider" in privacy and "Save my photos" in privacy and "2 AI models" in privacy
    assert "You can choose between them in Settings" in privacy and "Remove my account" in privacy


@pytest.mark.parametrize("environment, key", [
    ({"FLASK_SECRET_KEY": "new-name"}, "new-name"), ({"SECRET_KEY": "old-name"}, ""), ({}, "")])
def test_the_session_key_is_read_as_flask_secret_key_only(monkeypatch, environment, key):
    import importlib

    import config

    monkeypatch.delenv("FLASK_SECRET_KEY", raising=False)
    monkeypatch.delenv("SECRET_KEY", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)  # never the developer's .env
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    assert importlib.reload(config).Config.SECRET_KEY == key
    monkeypatch.undo()
    importlib.reload(config)


def test_without_flask_secret_key_the_app_starts_only_in_debug_mode_or_tests():
    from app import create_app

    class Production:
        SECRET_KEY, DEBUG, TESTING, OPENROUTER_API_KEY = "", False, False, ""

    with pytest.raises(RuntimeError, match="FLASK_SECRET_KEY"):
        create_app(Production)

    class Debug(Production):
        DEBUG = True

    assert create_app(Debug).config["SECRET_KEY"] == "dev-insecure-key"


LONG_ENOUGH = "a" * 64


@pytest.mark.parametrize("key, database, named", [
    ("change-me", "", "FLASK_SECRET_KEY"), (" Change-Me ", "", "FLASK_SECRET_KEY"), ("ci-only", "", "FLASK_SECRET_KEY"),
    (" " * 40, "", "FLASK_SECRET_KEY"), ("x" * 31, "", "FLASK_SECRET_KEY"),
    (LONG_ENOUGH, "postgresql://banknote:change-me@db:5432/banknote", "DATABASE_URL"),
    (LONG_ENOUGH, "", ""), (LONG_ENOUGH, "postgresql://banknote:9f2c@db:5432/banknote", "")])
def test_production_refuses_known_or_short_secrets_and_never_prints_them(key, database, named):
    from app import check_secrets, create_app

    settings = {"SECRET_KEY": key, "DATABASE_URL": database}
    if not named:
        check_secrets(settings)
        return
    production = type("Production", (), settings | {"DEBUG": False, "TESTING": False, "OPENROUTER_API_KEY": ""})
    with pytest.raises(RuntimeError, match=named) as refused:
        create_app(production)
    assert key.strip() not in str(refused.value) or not key.strip()
    local = type("Local", (), settings | {"DEBUG": True, "TESTING": False, "OPENROUTER_API_KEY": ""})
    assert create_app(local).config["SECRET_KEY"] == key  # .env.example works for local development


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / "Dockerfile").is_file(), reason="not in the image: checked in the repository's test runs")
def test_the_production_image_gets_the_app_only_and_the_local_app_no_visitors():
    stages = (ROOT / "Dockerfile").read_text(encoding="utf-8").split("\nFROM ")
    app = next(stage for stage in stages if stage.startswith("base AS app"))
    copied = [line for line in app.splitlines() if line.startswith(("COPY", "ADD")) and "--from=deps" not in line]
    assert copied == ["COPY config.py config.yaml wsgi.py ./", "COPY app ./app"]
    assert stages[-1].startswith("app AS production")
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    ports = [port for service in compose["services"].values() for port in service.get("ports", [])]
    assert ports == ["127.0.0.1:${APP_PORT:-5000}:5000"]
    assert 'host="127.0.0.1"' in (ROOT / "wsgi.py").read_text(encoding="utf-8")


@pytest.mark.skipif(not (ROOT / "docker-compose.yml").is_file(), reason="not in the image: checked in the repository's test runs")
def test_each_major_version_of_postgresql_has_a_volume_of_its_own():
    """A new major version cannot read the files of the old one, and CI always starts with an empty database."""
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    database = compose["services"]["db"]
    major = database["image"].removeprefix("postgres:").split(".")[0]
    assert database["volumes"] == [f"db-data-{major}:/var/lib/postgresql"]
    assert list(compose["volumes"]) == [f"db-data-{major}"]
    assert "--tmpfs /var/lib/postgresql " in (ROOT / "scripts/test-offline.sh").read_text(encoding="utf-8")


@pytest.mark.skipif(not (ROOT / ".github").is_dir(), reason="not in the image: checked in the repository's test runs")
def test_only_the_publishing_job_may_write_and_it_runs_no_code_of_the_repository():
    workflow = yaml.safe_load((ROOT / ".github/workflows/deploy.yml").read_text(encoding="utf-8"))
    jobs = workflow["jobs"]
    assert workflow["permissions"] == {"contents": "read"}
    writers = {name for name, job in jobs.items() if "write" in (job.get("permissions") or {}).values()}
    assert writers == {"publish"} and jobs["publish"]["permissions"] == {"packages": "write"}
    assert not any("checkout" in step.get("uses", "") for step in jobs["publish"]["steps"])
    for name in ("publish", "deploy"):
        assert "refs/heads/main" in jobs[name]["if"] and "kmlfadeless/BanknoteAI" in jobs[name]["if"]
    assert jobs["publish"]["needs"] == "image" and jobs["deploy"]["needs"] == "publish"


@pytest.mark.skipif(not (ROOT / ".github").is_dir(), reason="not in the image: checked in the repository's test runs")
def test_the_checks_come_before_a_release_and_a_run_on_main_is_never_cancelled():
    workflow = yaml.safe_load((ROOT / ".github/workflows/deploy.yml").read_text(encoding="utf-8"))
    on_main = "github.ref == 'refs/heads/main'"
    assert workflow["concurrency"] == {"group": f"checks-${{{{ {on_main} && github.run_id || github.ref }}}}",
                                       "cancel-in-progress": "${{ github.ref != 'refs/heads/main' }}"}
    assert workflow["jobs"]["deploy"]["concurrency"] == {"group": "banknote-production", "cancel-in-progress": False}
    names = [step.get("name", "") for step in workflow["jobs"]["image"]["steps"]]
    order = ["Secret scan (all commits)", "Build", "Checks and tests", "Check that the app starts", "Save the image"]
    assert [n for n in names if n in order] == order
    steps = {step["name"]: step for step in workflow["jobs"]["image"]["steps"] if "name" in step}
    assert not any("continue-on-error" in steps[name] or "if" in steps[name] for name in order[:-1])
    [checkout] = [step for step in workflow["jobs"]["image"]["steps"] if "checkout" in step.get("uses", "")]
    assert checkout["with"]["fetch-depth"] == 0 and steps[order[0]]["run"] == "sh scripts/secrets.sh history"
    checks = steps["Checks and tests"]["run"]
    assert "scripts/check.sh lint" in checks and "sh scripts/test-offline.sh ||" in checks  # without arguments: all tests
    assert steps["Build the test image"]["with"]["cache-to"].startswith(f"${{{{ {on_main} && ")  # a branch never writes it
    assert "cache-to" not in steps["Build"]["with"] and "push" not in steps["Build"]["with"]


def test_a_customer_gets_a_daily_limit_of_ai_model_calls():
    from app.services.quota import InMemoryModelAllowance, QuotaRefused

    day = [datetime(2026, 12, 19, 10, tzinfo=UTC)]
    allowance = InMemoryModelAllowance(5, now=lambda: day[0])
    allowance.check("ann")
    allowance.add("ann", 4)
    allowance.check("ann")  # 4 of 5: one more action may start (and may go a few calls over)
    allowance.add("ann", 3)
    with pytest.raises(QuotaRefused, match="today's limit of AI answers"):
        allowance.check("ann")
    allowance.check("bob")  # per customer
    day[0] = datetime(2026, 12, 20, 0, 1, tzinfo=UTC)
    allowance.check("ann")  # a new UTC day


def test_the_daily_model_limit_refuses_the_next_action_with_a_message(chat):
    from app.services.quota import InMemoryModelAllowance

    from app.agent.service import ChatStateError

    chat.service.model_allowance = InMemoryModelAllowance(1)
    chat.service.model_allowance.add("user-1", 1)
    chat_id = chat.service.new_chat("user-2")  # opening a chat calls no model: never refused
    assert chat_id
    with pytest.raises(ChatStateError, match="today's limit of AI answers"):
        chat.choose()
    chat.service.choose_kind("user-2", chat_id, "banknote")  # another customer still may
