"""Which policy versions exist and which one is live. This SQLite table is the authority."""
import hashlib
import re
import sqlite3
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date

from app.core.config import get_settings
from app.models import Audience, Passage, PolicyVersion, PublishResult, Role
from app.rag import vectorstore
from app.services import ingestion

# location: where the vectors are. A new index starts with no versions, so files are stored again.
# version_key: unique per publish attempt, so vectors left by a failed attempt are never searched.
_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS policy_versions (
        location TEXT NOT NULL,
        document_id TEXT NOT NULL,
        version INTEGER NOT NULL,
        version_key TEXT NOT NULL,
        content_hash TEXT NOT NULL,
        title TEXT NOT NULL,
        audience TEXT NOT NULL,
        effective_date TEXT NOT NULL,
        chunks INTEGER NOT NULL,
        active INTEGER NOT NULL,
        PRIMARY KEY (location, document_id, version)
    )""",
    """CREATE UNIQUE INDEX IF NOT EXISTS one_active_version
        ON policy_versions (location, document_id) WHERE active = 1""",
)

_SAMPLES = (
    ("company_hr_handbook.md", "Employee Handbook", Audience.EMPLOYEE),
    ("hr_operations_runbook.md", "HR Operations Runbook", Audience.HR),
)
_SAMPLE_DATE = date(2026, 1, 1)

_database_lock = threading.RLock()
_publish_lock = threading.Lock()  # separate, so searches do not wait while a file is embedded


@contextmanager
def _database() -> Iterator[tuple[sqlite3.Connection, str]]:
    """One transaction on the version table, and the location its rows belong to."""
    store = vectorstore.get_store()
    with _database_lock:
        connection = store.registry
        if connection is None:
            settings = get_settings()
            settings.data_dir.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(settings.database_path)
        try:
            connection.row_factory = sqlite3.Row
            with connection:
                for statement in _SCHEMA:
                    connection.execute(statement)
                yield connection, store.location
        finally:
            if connection is not store.registry:
                connection.close()


def publish(
    content: bytes, filename: str, title: str, audience: Audience, effective_date: date
) -> PublishResult:
    document_id = _slug(title)
    if not document_id:
        raise ingestion.UnreadableDocument("The title needs at least one letter or number.")
    parts = ingestion.read_passages(content, filename)
    content_hash = hashlib.sha256(content).hexdigest()

    with _publish_lock:
        with _database() as (db, location):
            rows = db.execute(
                "SELECT * FROM policy_versions WHERE location = ? AND document_id = ?",
                (location, document_id),
            ).fetchall()
        live = next((row for row in rows if row["active"]), None)
        if live and _plain(live["title"]) != _plain(title):
            raise ingestion.UnreadableDocument(
                f'This title is too close to the existing policy "{live["title"]}". '
                "Use that exact title to replace it, or choose a clearly different one."
            )
        if live and (live["content_hash"], live["audience"], live["effective_date"]) == (
            content_hash, audience.value, effective_date.isoformat()
        ):
            return PublishResult(status="unchanged", policy=_policy(live))

        policy = PolicyVersion(
            document_id=document_id,
            title=title.strip(),
            audience=audience,
            version=max((row["version"] for row in rows), default=0) + 1,
            effective_date=effective_date,
            chunks=len(parts),
            active=True,
        )
        key = uuid.uuid4().hex
        vectorstore.get_store().add([
            Passage(
                passage_id=f"{key}:{number}",
                document_id=document_id,
                title=policy.title,
                section=section,
                version=policy.version,
                effective_date=effective_date,
                audience=audience,
                text=text,
            )
            for number, (section, text) in enumerate(parts)
        ])
        with _database() as (db, location):
            _deactivate(db, location, document_id)
            db.execute(
                "INSERT INTO policy_versions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)",
                (location, document_id, policy.version, key, content_hash, policy.title,
                 audience.value, effective_date.isoformat(), policy.chunks),
            )
    return PublishResult(status="published", policy=policy)


def restore(document_id: str, version: int) -> PolicyVersion:
    """Make an older version live again. Its vectors are still stored."""
    with _database() as (db, location):
        where = "WHERE location = ? AND document_id = ? AND version = ?"
        values = (location, document_id, version)
        if not db.execute(f"SELECT 1 FROM policy_versions {where}", values).fetchone():
            raise KeyError(f"{document_id} version {version}")
        _deactivate(db, location, document_id)
        db.execute(f"UPDATE policy_versions SET active = 1 {where}", values)
        return _policy(db.execute(f"SELECT * FROM policy_versions {where}", values).fetchone())


def list_policies() -> list[PolicyVersion]:
    return [_policy(row) for row in _rows()]


def active_versions(role: Role) -> list[PolicyVersion]:
    return [_policy(row) for row in _rows() if row["active"] and _may_read(role, row)]


def readable_keys(role: Role) -> list[str]:
    """The search filter: keys of the live versions this role may read."""
    return [row["version_key"] for row in _rows() if row["active"] and _may_read(role, row)]


def load_samples() -> None:
    """Seed the sample documents. One that already exists is left alone."""
    existing = {policy.document_id for policy in list_policies()}
    for filename, title, audience in _SAMPLES:
        if _slug(title) not in existing:
            content = (get_settings().sample_kb_dir / filename).read_bytes()
            publish(content, filename, title, audience, _SAMPLE_DATE)


def _rows() -> list[sqlite3.Row]:
    """Every version at the current location, newest first."""
    with _database() as (db, location):
        return db.execute(
            "SELECT * FROM policy_versions WHERE location = ? ORDER BY rowid DESC", (location,)
        ).fetchall()


def _deactivate(db: sqlite3.Connection, location: str, document_id: str) -> None:
    db.execute(
        "UPDATE policy_versions SET active = 0 WHERE location = ? AND document_id = ?",
        (location, document_id),
    )


def _may_read(role: Role, row: sqlite3.Row) -> bool:
    return role is Role.HR or row["audience"] == Audience.EMPLOYEE


def _policy(row: sqlite3.Row) -> PolicyVersion:
    return PolicyVersion.model_validate(dict(row))


def _plain(title: str) -> str:
    """A title without the differences that do not matter: letter case and spacing."""
    return "".join(title.casefold().split())


def _slug(title: str) -> str:
    return re.sub(r"[\W_]+", "-", title.lower()).strip("-")
