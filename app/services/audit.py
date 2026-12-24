# Modified from entbappy's tutorial project. See NOTICE and CHANGES.md.
"""What happened to each request. The question and the answer are never stored."""
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime

from app.core.config import get_settings
from app.models import ChatResult, Role

SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_log (
    request_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    role TEXT NOT NULL,
    status TEXT NOT NULL,
    sources TEXT NOT NULL,
    steps TEXT NOT NULL,
    seconds REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS feedback (
    request_id TEXT PRIMARY KEY REFERENCES audit_log (request_id),
    created_at TEXT NOT NULL,
    helpful INTEGER NOT NULL
);
"""


@contextmanager
def _database() -> Iterator[sqlite3.Connection]:
    path = get_settings().database_path
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    try:
        connection.executescript(SCHEMA)
        with connection:  # commits, or rolls back on an error
            yield connection
    finally:
        connection.close()


def _now() -> str:
    return datetime.now(UTC).isoformat()


def record(request_id: str, role: Role, result: ChatResult, seconds: float) -> None:
    # dict.fromkeys drops repeats and keeps the order.
    cited = dict.fromkeys((c.title, c.version) for c in result.citations)
    sources = [{"title": title, "version": version} for title, version in cited]
    with _database() as db:
        db.execute(
            "INSERT INTO audit_log VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                request_id,
                _now(),
                role.value,
                result.status.value,
                json.dumps(sources),
                json.dumps(result.steps),
                seconds,
            ),
        )


def save_feedback(request_id: str, helpful: bool) -> bool:
    """Keeps the latest answer for a request. False if the request is unknown."""
    with _database() as db:
        known = db.execute("SELECT 1 FROM audit_log WHERE request_id = ?", (request_id,))
        if known.fetchone() is None:
            return False
        db.execute(
            "INSERT OR REPLACE INTO feedback VALUES (?, ?, ?)", (request_id, _now(), helpful)
        )
    return True
