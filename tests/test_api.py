import logging
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from app.api import routes
from app.core.config import get_settings
from app.main import app
from app.models import (
    AnswerStatus,
    Audience,
    ChatResult,
    PolicyVersion,
    PublishResult,
    Role,
)
from app.services.ingestion import UnreadableDocument

EMPLOYEE = {"Authorization": "Bearer demo-employee"}
HR = {"Authorization": "Bearer demo-hr"}

POLICY = PolicyVersion(
    document_id="leave",
    title="Leave",
    audience=Audience.EMPLOYEE,
    version=1,
    effective_date=date(2026, 1, 1),
    chunks=3,
    active=True,
)
FORM = {"title": "Leave", "audience": "employee", "effective_date": "2026-01-01"}


def configure(monkeypatch, **values: str) -> None:
    for name, value in values.items():
        monkeypatch.setenv(name.upper(), value)
    get_settings.cache_clear()


@pytest.fixture
def calls(monkeypatch) -> dict:
    """Replaces the document store and the workflow, and records what the API passed them."""
    seen: dict = {"loads": 0}

    def load_samples() -> None:
        seen["loads"] += 1

    def ask(question: str, role: Role) -> ChatResult:
        seen["ask"] = (question, role)
        return ChatResult(status=AnswerStatus.ANSWERED, answer="Twenty days.", steps=["Searched"])

    def publish(content, filename, title, audience, effective_date) -> PublishResult:
        seen["publish"] = (content, filename, title, audience, effective_date)
        return PublishResult(status="published", policy=POLICY)

    def restore(document_id: str, version: int) -> PolicyVersion:
        if document_id != "leave" or version != 1:
            raise KeyError("internal detail")
        return POLICY

    monkeypatch.setattr(routes, "ask", ask)
    monkeypatch.setattr(routes.policies, "load_samples", load_samples)
    monkeypatch.setattr(routes.policies, "publish", publish)
    monkeypatch.setattr(routes.policies, "restore", restore)
    monkeypatch.setattr(routes.policies, "list_policies", lambda: [POLICY])
    monkeypatch.setattr(routes.vectorstore, "check_ready", lambda: None)
    return seen


@pytest.fixture
def client(calls):
    with TestClient(app) as test_client:
        yield test_client


def upload(client, content=b"text", name="leave.md", headers=HR, **form):
    return client.post(
        "/api/documents", headers=headers, data=FORM | form, files={"file": (name, content)}
    )


def test_public_endpoints_need_no_key(client):
    assert client.get("/api/health").json() == {"status": "ok"}
    assert client.get("/api/ready").status_code == 200
    assert client.get("/api/config").json() == {
        "app_name": "PeoplePrime HR help",
        "demo_mode": True,
        "hr_contact": "hr@peopleprime.example",
    }
    assert client.get("/").status_code == 200


def test_readiness_failure_is_503_without_internal_detail(client, monkeypatch):
    def broken() -> None:
        raise RuntimeError("index secret-index has dimension 3")

    monkeypatch.setattr(routes.vectorstore, "check_ready", broken)
    response = client.get("/api/ready")

    assert response.status_code == 503
    assert "secret-index" not in response.text


@pytest.mark.parametrize("error", [None, RuntimeError("down"), ConnectionError("down")])
def test_readiness_result_is_reused_so_the_provider_is_not_hammered(client, monkeypatch, error):
    made = []

    def check_ready() -> None:
        made.append(1)
        if error:
            raise error

    monkeypatch.setattr(routes.vectorstore, "check_ready", check_ready)
    statuses = [client.get("/api/ready").status_code for _ in range(5)]

    assert statuses == [503 if error else 200] * 5
    assert len(made) == 1


def test_readiness_is_checked_again_once_the_result_is_old(client, monkeypatch):
    made = []
    monkeypatch.setattr(routes.vectorstore, "check_ready", lambda: made.append(1))
    monkeypatch.setattr(routes, "READY_SECONDS", 0)

    client.get("/api/ready")
    client.get("/api/ready")

    assert len(made) == 2


def test_calls_during_a_slow_readiness_check_do_not_start_another(client, monkeypatch):
    made, inner = [], []

    def slow_check() -> None:
        made.append(1)
        if len(made) == 1:  # a second caller arrives while the first check is still running
            inner.append(client.get("/api/ready").status_code)

    monkeypatch.setattr(routes.vectorstore, "check_ready", slow_check)

    assert client.get("/api/ready").status_code == 200
    assert inner == [503]
    assert len(made) == 1


@pytest.mark.parametrize(
    "header", [None, "Bearer wrong", "Bearer ", "demo-hr", "Basic demo-hr", "Bearer caf\xe9"]
)
def test_bad_or_missing_key_is_401(client, header):
    headers = {"Authorization": header.encode("latin-1")} if header else {}
    response = client.get("/api/me", headers=headers)

    assert response.status_code == 401
    assert isinstance(response.json()["detail"], str)


@pytest.mark.parametrize("path", ["/api/me", "/api/documents"])
def test_protected_endpoints_refuse_anonymous_callers(client, path):
    assert client.get(path).status_code == 401


def test_anonymous_callers_cannot_chat_publish_restore_or_rate(client, calls):
    assert client.post("/api/chat", json={"question": "hello"}).status_code == 401
    assert client.post("/api/feedback", json={"request_id": "x", "helpful": True}).status_code == 401
    assert upload(client, headers={}).status_code == 401
    assert client.post("/api/documents/leave/restore", json={"version": 1}).status_code == 401
    assert "ask" not in calls and "publish" not in calls


def test_demo_keys_give_their_roles(client):
    assert client.get("/api/me", headers=EMPLOYEE).json() == {"role": "employee"}
    assert client.get("/api/me", headers=HR).json() == {"role": "hr"}


def test_configured_keys_replace_demo_keys_outside_demo_mode(monkeypatch, calls):
    configure(monkeypatch, demo_mode="false", employee_access_key="e-key", hr_access_key="h-key")
    with TestClient(app) as client:
        assert client.get("/api/me", headers={"Authorization": "Bearer h-key"}).json() == {
            "role": "hr"
        }
        assert client.get("/api/me", headers={"Authorization": "Bearer e-key"}).json() == {
            "role": "employee"
        }
        assert client.get("/api/me", headers=HR).status_code == 401
        assert client.get("/api/me", headers=EMPLOYEE).status_code == 401
    assert calls["loads"] == 0


def test_demo_mode_loads_the_samples_at_startup(client, calls):
    assert calls["loads"] == 1


def test_placeholder_key_never_signs_in(client, monkeypatch):
    configure(monkeypatch, hr_access_key="change-me-in-production")

    response = client.get("/api/me", headers={"Authorization": "Bearer change-me-in-production"})

    assert response.status_code == 401


@pytest.mark.parametrize(
    "employee_key, hr_key",
    [
        ("", ""),
        ("e-key", ""),
        ("", "h-key"),
        ("e-key", "change-me-in-production"),
        ("e-key", "demo-hr"),
        ("same", "same"),
    ],
)
def test_refuses_to_start_outside_demo_mode_with_unsafe_keys(
    monkeypatch, calls, employee_key, hr_key
):
    configure(
        monkeypatch, demo_mode="false", employee_access_key=employee_key, hr_access_key=hr_key
    )

    with pytest.raises(RuntimeError, match="ACCESS_KEY"), TestClient(app):
        pass


def test_chat_returns_the_result_with_an_id_and_audits_it(client, calls):
    response = client.post("/api/chat", headers=EMPLOYEE, json={"question": "  Annual leave?  "})

    body = response.json()
    assert response.status_code == 200
    assert body.keys() == {"request_id", "status", "answer", "citations", "steps"}
    assert body["answer"] == "Twenty days."
    assert calls["ask"] == ("Annual leave?", Role.EMPLOYEE)
    feedback = {"request_id": body["request_id"], "helpful": True}
    assert client.post("/api/feedback", headers=EMPLOYEE, json=feedback).status_code == 204


def test_feedback_for_unknown_request_is_404(client):
    response = client.post(
        "/api/feedback", headers=EMPLOYEE, json={"request_id": "nope", "helpful": True}
    )

    assert response.status_code == 404
    assert isinstance(response.json()["detail"], str)


@pytest.mark.parametrize("body", [{}, {"question": "   "}, {"question": "x" * 3001}])
def test_invalid_question_is_422_with_a_sentence_that_does_not_echo_it(client, calls, body):
    response = client.post("/api/chat", headers=EMPLOYEE, json=body)

    assert response.status_code == 422
    assert isinstance(response.json()["detail"], str)
    assert "xxx" not in response.text
    assert "ask" not in calls


@pytest.mark.parametrize("content", ['{"question": ', "[1, 2]", "", '"text"'])
def test_a_body_that_cannot_be_read_gets_a_plain_sentence(client, calls, content):
    response = client.post(
        "/api/chat", headers=EMPLOYEE | {"Content-Type": "application/json"}, content=content
    )

    assert response.status_code == 422
    assert response.json() == {"detail": "The request could not be read."}


def test_an_invalid_field_is_named(client):
    response = client.post("/api/chat", headers=EMPLOYEE, json={"question": "x"})

    assert response.json() == {"detail": "Please check: question."}


def test_unexpected_errors_are_safe_for_the_client_and_the_log(client, monkeypatch, caplog):
    def explode(question, role):
        raise ValueError(f"provider echoed: {question}")

    monkeypatch.setattr(routes, "ask", explode)
    with caplog.at_level(logging.INFO):
        response = client.post("/api/chat", headers=EMPLOYEE, json={"question": "my iban 123"})

    assert response.status_code == 500
    assert isinstance(response.json()["detail"], str)
    assert "iban" not in response.text
    assert "ValueError" in caplog.text
    assert "iban" not in caplog.text


@pytest.mark.parametrize("method, path", [("get", "/api/documents"), ("post", "/api/documents")])
def test_employees_cannot_manage_documents(client, calls, method, path):
    response = (
        upload(client, headers=EMPLOYEE)
        if method == "post"
        else client.get(path, headers=EMPLOYEE)
    )

    assert response.status_code == 403
    assert "publish" not in calls


def test_employees_cannot_restore(client):
    response = client.post(
        "/api/documents/leave/restore", headers=EMPLOYEE, json={"version": 1}
    )

    assert response.status_code == 403


def test_hr_lists_publishes_and_restores(client, calls):
    assert client.get("/api/documents", headers=HR).json()[0]["document_id"] == "leave"

    response = upload(client, content=b"policy text", title="  Leave  ")
    assert response.json()["status"] == "published"
    assert calls["publish"] == (
        b"policy text",
        "leave.md",
        "Leave",
        Audience.EMPLOYEE,
        date(2026, 1, 1),
    )

    restored = client.post("/api/documents/leave/restore", headers=HR, json={"version": 1})
    assert restored.json()["version"] == 1


def test_restoring_a_missing_version_is_404(client):
    response = client.post("/api/documents/leave/restore", headers=HR, json={"version": 9})

    assert response.status_code == 404
    assert "internal detail" not in response.text


@pytest.mark.parametrize("version", [0, 1_000_001, 10**30])
def test_impossible_version_numbers_are_422(client, version):
    response = client.post("/api/documents/leave/restore", headers=HR, json={"version": version})

    assert response.status_code == 422


def test_upload_filename_is_reduced_to_a_bare_name(client, calls):
    upload(client, name="..\\..\\etc/passwd.MD")

    assert calls["publish"][1] == "passwd.MD"


def test_wrong_file_type_is_415(client, calls):
    assert upload(client, name="run.exe").status_code == 415
    assert "publish" not in calls


@pytest.mark.parametrize(
    "form",
    [
        {"title": "   "},
        {"title": "!!!"},
        {"title": "x" * 151},
        {"audience": "everyone"},
        {"effective_date": "soon"},
    ],
)
def test_invalid_upload_fields_are_422(client, calls, form):
    response = upload(client, **form)

    assert response.status_code == 422
    assert isinstance(response.json()["detail"], str)
    assert "publish" not in calls


@pytest.mark.parametrize(
    "error, status",
    [
        (UnreadableDocument("The file could not be read."), 422),
        (RuntimeError("internal trace"), 503),
        (ConnectionError("internal trace"), 502),
    ],
)
def test_publish_failures_give_a_safe_sentence(client, monkeypatch, error, status):
    def reject(*args):
        raise error

    monkeypatch.setattr(routes.policies, "publish", reject)
    response = upload(client)

    assert response.status_code == status
    assert isinstance(response.json()["detail"], str)
    assert "trace" not in response.text


def test_effective_date_may_be_today_but_not_later(client, calls):
    tomorrow = date.today() + timedelta(days=1)

    assert upload(client, effective_date=tomorrow.isoformat()).status_code == 422
    assert "publish" not in calls
    assert upload(client, effective_date=date.today().isoformat()).status_code == 200


def test_file_over_the_limit_is_413(client, calls, monkeypatch):
    configure(monkeypatch, max_upload_mb="1")

    assert upload(client, content=b"x" * (1024 * 1024)).status_code == 200
    assert upload(client, content=b"x" * (1024 * 1024 + 1)).status_code == 413


def test_oversized_body_is_refused_before_it_is_parsed(client, calls, monkeypatch):
    configure(monkeypatch, max_upload_mb="1")

    # No key: the size limit has to apply before anyone is identified.
    response = upload(client, content=b"x" * (3 * 1024 * 1024), headers={})

    assert response.status_code == 413
    assert isinstance(response.json()["detail"], str)
    assert "publish" not in calls
