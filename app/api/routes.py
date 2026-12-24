# Modified from entbappy's tutorial project. See NOTICE and CHANGES.md.
import logging
import threading
import time
import uuid
from datetime import date
from pathlib import PurePosixPath
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field, StringConstraints

from app.api.access import hr_only, signed_in_role
from app.api.limits import MEGABYTE, too_large
from app.core.config import Settings, get_settings
from app.models import Audience, ChatResult, PolicyVersion, PublishResult, Role
from app.rag import vectorstore
from app.rag.workflow import ask
from app.services import audit, policies
from app.services.ingestion import SUPPORTED, UnreadableDocument

router = APIRouter(prefix="/api")
logger = logging.getLogger(__name__)

SignedIn = Annotated[Role, Depends(signed_in_role)]

# /ready needs no key and may contact Pinecone, so its result is reused for this long.
READY_SECONDS = 30
_ready_lock = threading.Lock()
_last_check: tuple[Settings, float, bool] | None = None  # settings, time and result


class ChatRequest(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=2, max_length=3000)
    ]


class ChatResponse(ChatResult):
    request_id: str


class Feedback(BaseModel):
    request_id: str = Field(max_length=64)
    helpful: bool


class Restore(BaseModel):
    # Bounded because the database cannot hold an arbitrarily large number.
    version: int = Field(ge=1, le=1_000_000)


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def _check_search() -> bool:
    try:
        vectorstore.check_ready()
    except RuntimeError as error:
        # The message is for the operator. /ready is public, so it stays in the log.
        logger.warning("Not ready: %s", error)
        return False
    except Exception as error:  # noqa: BLE001 - any failure means not ready, and is cached too
        logger.warning("Not ready: %s", type(error).__name__)
        return False
    return True


def _search_is_ready() -> bool:
    global _last_check
    settings = get_settings()
    last = _last_check if _last_check and _last_check[0] is settings else None
    if last and time.monotonic() - last[1] < READY_SECONDS:
        return last[2]
    # One check at a time. Other callers get the previous result instead of queueing.
    if not _ready_lock.acquire(blocking=False):
        return last is not None and last[2]
    try:
        result = _check_search()
        _last_check = (settings, time.monotonic(), result)
        return result
    finally:
        _ready_lock.release()


@router.get("/ready")
def ready() -> dict[str, str]:
    if not _search_is_ready():
        raise HTTPException(503, "The policy search is not ready yet.")
    return {"status": "ready"}


@router.get("/config")
def config() -> dict[str, str | bool]:
    settings = get_settings()
    return {
        "app_name": settings.app_name,
        "demo_mode": settings.demo_mode,
        "hr_contact": settings.hr_contact,
    }


@router.get("/me")
def me(role: SignedIn) -> dict[str, Role]:
    return {"role": role}


@router.post("/chat")
def chat(body: ChatRequest, role: SignedIn) -> ChatResponse:
    request_id = uuid.uuid4().hex
    started = time.perf_counter()
    result = ask(body.question, role)
    audit.record(request_id, role, result, time.perf_counter() - started)
    return ChatResponse(request_id=request_id, **result.model_dump())


@router.post("/feedback", status_code=204, dependencies=[Depends(signed_in_role)])
def feedback(body: Feedback) -> None:
    if not audit.save_feedback(body.request_id, body.helpful):
        raise HTTPException(404, "That answer could not be found.")


@router.get("/documents", dependencies=[Depends(hr_only)])
def documents() -> list[PolicyVersion]:
    return policies.list_policies()


def _read_limited(file: UploadFile) -> bytes:
    limit = get_settings().max_upload_mb * MEGABYTE
    content = bytearray()
    while piece := file.file.read(MEGABYTE):
        content += piece
        if len(content) > limit:
            raise too_large()
    return bytes(content)


@router.post("/documents", dependencies=[Depends(hr_only)])
def publish(
    file: Annotated[UploadFile, File()],
    title: Annotated[str, Form()],
    audience: Annotated[Audience, Form()],
    effective_date: Annotated[date, Form()],
) -> PublishResult:
    # Only the bare name is passed on, for its type. Nothing here writes to a path built from it.
    filename = PurePosixPath((file.filename or "").replace("\\", "/")).name
    if PurePosixPath(filename).suffix.lower() not in SUPPORTED:
        raise HTTPException(415, f"Upload one of these file types: {', '.join(sorted(SUPPORTED))}.")
    title = title.strip()
    if len(title) > 150 or not any(character.isalnum() for character in title):
        raise HTTPException(422, "Give the document a title of up to 150 characters.")
    # A published version goes live at once, so it cannot start later.
    if effective_date > date.today():
        raise HTTPException(422, "The effective date cannot be in the future.")
    content = _read_limited(file)
    try:
        return policies.publish(content, filename, title, audience, effective_date)
    except UnreadableDocument as error:  # its messages are written to be shown
        raise HTTPException(422, str(error)) from None
    except RuntimeError as error:  # setup problems, such as a missing key or a mismatched index
        logger.error("Publish failed: %s", error)
        raise HTTPException(
            503, "Publishing is not set up correctly. Nothing was published."
        ) from None
    except Exception as error:  # noqa: BLE001 - providers fail in many ways
        logger.error("Publish failed: %s", type(error).__name__)
        raise HTTPException(
            502, "The search service did not respond. Nothing was published. Please try again."
        ) from None


@router.post("/documents/{document_id}/restore", dependencies=[Depends(hr_only)])
def restore(document_id: str, body: Restore) -> PolicyVersion:
    try:
        return policies.restore(document_id, body.version)
    except KeyError:
        raise HTTPException(404, "That document version does not exist.") from None
