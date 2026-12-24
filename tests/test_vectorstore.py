import socket
import time
from datetime import date
from types import SimpleNamespace

import pytest
from pinecone import Pinecone

from app.core.config import get_settings
from app.models import Audience, Role
from app.rag import vectorstore
from app.services import policies

DATE = date(2026, 1, 1)


def fake_api():
    pool = SimpleNamespace(request=None)
    return SimpleNamespace(api_client=SimpleNamespace(
        rest_client=SimpleNamespace(pool_manager=pool)))


class FakeIndex:
    def __init__(self):
        self._vector_api = fake_api()
        self.vectors = {}
        self.queries = []

    def upsert(self, vectors, namespace):
        self.vectors.update({v["id"]: v for v in vectors})

    def query(self, vector, top_k, filter, include_metadata, namespace):
        self.queries.append(filter)
        keys = filter["version_key"]["$in"]
        matches = [SimpleNamespace(id=i, metadata=v["metadata"])
                   for i, v in self.vectors.items() if v["metadata"]["version_key"] in keys]
        return SimpleNamespace(matches=matches[:top_k])


class FakePinecone:
    """No delete method is allowed to run: the test fails if anything calls one."""

    def __init__(self, indexes=None):
        self.indexes = indexes or {}
        self.index = FakeIndex()
        self.created = []
        self._openapi_config = SimpleNamespace()
        self.db = SimpleNamespace(index=SimpleNamespace(_index_api=fake_api()))

    def __call__(self, api_key):
        return self

    def has_index(self, name):
        return name in self.indexes

    def describe_index(self, name):
        dimension, tags = self.indexes[name]
        return SimpleNamespace(dimension=dimension, status={"ready": True},
                               to_dict=lambda: {"tags": tags})

    def create_index(self, name, dimension, metric, spec, tags):
        self.created.append(name)
        self.indexes[name] = (dimension, tags)

    def Index(self, name):
        return self.index

    def delete_index(self, *args, **kwargs):
        pytest.fail("an index was deleted")


class FakeEmbeddings:
    def __init__(self, **kwargs):
        pass

    def embed_documents(self, texts):
        return [[1.0] for _ in texts]

    def embed_query(self, text):
        return [1.0]


@pytest.fixture(autouse=True)
def settings_env(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def live(monkeypatch, client, **env):
    values = {"DEMO_MODE": "false", "OPENAI_API_KEY": "fake", "PINECONE_API_KEY": "fake",
              "PINECONE_INDEX_NAME": "hr", "EMBEDDING_MODEL": "text-embedding-3-small", **env}
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(vectorstore, "Pinecone", client)
    monkeypatch.setattr(vectorstore, "OpenAIEmbeddings", FakeEmbeddings)
    get_settings.cache_clear()


def publish(text, title="Handbook", audience=Audience.EMPLOYEE):
    content = f"## Annual Leave\n{text}".encode()
    return policies.publish(content, "a.md", title, audience, DATE)


def sections(query, role=Role.EMPLOYEE):
    return [p.section for p in vectorstore.search(query, role)]


@pytest.mark.parametrize(("question", "section"), [
    ("How much annual leave do full-time employees get?", "Annual Leave"),
    ("Can I work remotely three days every week?", "Remote Work Policy"),
    ("How many sick days can I take?", "Sick Leave"),
    ("My salary is missing and my bank details are here", "Payroll"),
])
def test_demo_search_finds_the_section(question, section):
    policies.load_samples()
    assert sections(question)[0] == section


@pytest.mark.parametrize("question", [
    "What is the capital of France?",
    "How do I bake a chocolate cake?",
    "What is the next public holiday here?",
    "How does a car engine work?",
    "",
])
def test_demo_search_returns_nothing_for_unrelated_questions(question):
    policies.load_samples()
    assert sections(question, Role.HR) == []


def test_employee_never_receives_hr_passages():
    policies.load_samples()
    assert "Payroll Issue Priority" in sections("payroll", Role.HR)
    found = vectorstore.search("payroll", Role.EMPLOYEE)
    assert found and all(p.audience is Audience.EMPLOYEE for p in found)


def test_search_respects_top_k(monkeypatch):
    monkeypatch.setenv("TOP_K", "1")
    get_settings.cache_clear()
    policies.load_samples()
    assert len(sections("payroll", Role.HR)) == 1  # two sections match without the limit


def test_no_readable_versions_means_no_search(monkeypatch):
    client = FakePinecone()
    live(monkeypatch, client)
    publish("secret", audience=Audience.HR)
    assert vectorstore.search("secret", Role.EMPLOYEE) == []
    assert client.index.queries == []


def test_store_is_only_asked_for_active_readable_versions(monkeypatch):
    client = FakePinecone()
    live(monkeypatch, client)
    publish("old")
    publish("new")
    publish("secret", title="Runbook", audience=Audience.HR)
    assert [p.text for p in vectorstore.search("x", Role.EMPLOYEE)] == ["new"]
    assert len(client.index.queries[-1]["version_key"]["$in"]) == 1
    assert {p.text for p in vectorstore.search("x", Role.HR)} == {"new", "secret"}


def test_audience_is_checked_again_on_results(monkeypatch):
    client = FakePinecone()
    live(monkeypatch, client)
    publish("open")
    for vector in client.index.vectors.values():
        vector["metadata"]["audience"] = "hr"
    assert vectorstore.search("x", Role.EMPLOYEE) == []


def test_results_outside_the_filter_are_dropped(monkeypatch):
    client = FakePinecone()
    live(monkeypatch, client)
    publish("old")
    publish("new")
    everything = [SimpleNamespace(id=i, metadata=v["metadata"])
                  for i, v in client.index.vectors.items()]
    monkeypatch.setattr(client.index, "query", lambda **_: SimpleNamespace(matches=everything))
    assert [p.text for p in vectorstore.search("x", Role.EMPLOYEE)] == ["new"]


def test_missing_index_is_created_with_the_model_recorded(monkeypatch):
    client = FakePinecone()
    live(monkeypatch, client)
    with pytest.raises(RuntimeError, match="ingest_sample_kb"):
        vectorstore.check_ready()
    assert client.created == []
    publish("text")
    assert client.indexes["hr"] == (1536, {"embedding_model": "text-embedding-3-small"})
    vectorstore.check_ready()


@pytest.mark.parametrize(("index", "message"), [
    ((384, {}), "PINECONE_INDEX_NAME"),
    ((1536, {"embedding_model": "text-embedding-ada-002"}), "text-embedding-ada-002"),
])
def test_mismatched_index_is_refused_and_left_alone(monkeypatch, index, message):
    client = FakePinecone({"hr": index})
    live(monkeypatch, client)
    with pytest.raises(RuntimeError, match=message):
        publish("text")
    with pytest.raises(RuntimeError, match=message):
        vectorstore.check_ready()
    assert client.indexes == {"hr": index}
    assert client.created == [] and client.index.vectors == {}
    assert policies.list_policies() == []


def test_live_registry_survives_a_restart(monkeypatch):
    client = FakePinecone()
    live(monkeypatch, client)
    publish("text")
    get_settings.cache_clear()
    assert publish("text").status == "unchanged"
    assert vectorstore.search("x", Role.EMPLOYEE)


def test_a_new_index_starts_empty_so_documents_are_stored_again(monkeypatch):
    client = FakePinecone()
    live(monkeypatch, client)
    publish("text")
    live(monkeypatch, client, PINECONE_INDEX_NAME="hr-v2")
    assert policies.list_policies() == []
    assert publish("text").status == "published"


@pytest.mark.parametrize(("env", "message"), [
    ({"PINECONE_API_KEY": ""}, "PINECONE_API_KEY"),
    ({"OPENAI_API_KEY": ""}, "OPENAI_API_KEY"),
    ({"EMBEDDING_MODEL": "mystery"}, "mystery"),
])
def test_bad_configuration_is_explained(monkeypatch, env, message):
    live(monkeypatch, FakePinecone(), **env)
    with pytest.raises(RuntimeError, match=message):
        vectorstore.check_ready()


def test_unreachable_pinecone_is_reported_without_details(monkeypatch):
    class Down(FakePinecone):
        def has_index(self, name):
            raise ConnectionError("secret-host")

    live(monkeypatch, Down())
    with pytest.raises(RuntimeError) as error:
        vectorstore.check_ready()
    assert "ConnectionError" in str(error.value) and "secret-host" not in str(error.value)


def test_demo_is_ready_once_policies_are_loaded():
    with pytest.raises(RuntimeError, match="No policies"):
        vectorstore.check_ready()
    policies.load_samples()
    vectorstore.check_ready()


def test_demo_search_ignores_common_words():
    publish("This does not matter.")
    assert vectorstore.search("Does this count?", Role.EMPLOYEE) == []


@pytest.fixture
def silent_server():
    """Accepts connections (the backlog completes them) and never replies."""
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(16)
        yield f"http://127.0.0.1:{server.getsockname()[1]}"


@pytest.mark.parametrize("call", ["check", "create", "query", "upsert"])
def test_a_silent_pinecone_cannot_hang_a_call(monkeypatch, silent_server, call):
    class Silent(Pinecone):
        """The real client, pointed at the silent server."""

        def __init__(self, api_key):
            super().__init__(api_key=api_key, host=silent_server)

        def has_index(self, name):
            return False if call == "create" else super().has_index(name)

        def Index(self, name):
            return super().Index(host=silent_server)

    live(monkeypatch, Silent, PROVIDER_TIMEOUT_SECONDS="0.3")
    if call in ("query", "upsert"):
        monkeypatch.setattr(vectorstore.PineconeStore, "_check_index", lambda *_: None)
        monkeypatch.setattr(vectorstore.PineconeStore, "_create_index", lambda *_: None)
        monkeypatch.setattr(Silent, "has_index", lambda *_: True)
    passage = vectorstore.Passage(
        passage_id="k:0", document_id="d", title="t", section="s", version=1,
        effective_date=DATE, audience=Audience.EMPLOYEE, text="x",
    )
    store = vectorstore.get_store()
    actions = {
        "check": store.check_ready,
        "create": lambda: store.add([passage]),
        "query": lambda: store.search("x", ["k"], 1),
        "upsert": lambda: store.add([passage]),
    }
    started = time.monotonic()
    with pytest.raises(Exception) as error:
        actions[call]()
    assert "timed out" in f"{error.value} {error.value.__cause__}".lower()
    # One try and at most one retry of 0.3s each.
    assert time.monotonic() - started < 1.5


def test_embedding_calls_are_bounded(monkeypatch):
    seen = {}
    live(monkeypatch, FakePinecone(), PROVIDER_TIMEOUT_SECONDS="7")
    monkeypatch.setattr(vectorstore, "OpenAIEmbeddings",
                        lambda **kwargs: seen.update(kwargs) or FakeEmbeddings())
    publish("text")
    assert (seen["timeout"], seen["max_retries"]) == (7, 1)


def test_live_is_not_ready_until_a_policy_is_active(monkeypatch):
    live(monkeypatch, FakePinecone({"hr": (1536, {})}))
    with pytest.raises(RuntimeError, match="No policies"):
        vectorstore.check_ready()
    publish("text")
    vectorstore.check_ready()
