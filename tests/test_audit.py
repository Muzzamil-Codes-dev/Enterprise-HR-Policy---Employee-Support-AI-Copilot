import json
import sqlite3

from app.core.config import get_settings
from app.models import AnswerStatus, ChatResult, Citation, Role
from app.services import audit

RESULT = ChatResult(
    status=AnswerStatus.ANSWERED,
    answer="SECRET-ANSWER twenty days",
    citations=[
        Citation(title="Handbook", section="Annual Leave", version=2, quote="SECRET-QUOTE"),
        Citation(title="Handbook", section="Sick Leave", version=2, quote="SECRET-QUOTE"),
    ],
    steps=["Searched company policy"],
)


def rows(table: str) -> list[sqlite3.Row]:
    con = sqlite3.connect(get_settings().database_path)
    con.row_factory = sqlite3.Row
    found = con.execute(f"SELECT * FROM {table}").fetchall()
    con.close()
    return found


def test_record_keeps_outcome_but_no_answer_or_quote():
    audit.record("req-1", Role.EMPLOYEE, RESULT, 0.25)

    [row] = rows("audit_log")
    assert (row["request_id"], row["role"], row["status"]) == ("req-1", "employee", "answered")
    assert json.loads(row["sources"]) == [{"title": "Handbook", "version": 2}]
    assert json.loads(row["steps"]) == ["Searched company policy"]
    assert row["seconds"] == 0.25
    assert row["created_at"]
    assert b"SECRET" not in get_settings().database_path.read_bytes()


def test_feedback_for_unknown_request_is_refused():
    assert audit.save_feedback("nope", True) is False
    assert rows("feedback") == []


def test_feedback_is_one_row_per_request_and_can_change():
    audit.record("req-1", Role.HR, RESULT, 1.0)

    assert audit.save_feedback("req-1", True) is True
    assert audit.save_feedback("req-1", False) is True

    [row] = rows("feedback")
    assert (row["request_id"], row["helpful"]) == ("req-1", 0)
