"""Data shared by the document store, the answer workflow and the API."""
from datetime import date
from enum import StrEnum

from pydantic import BaseModel, Field


class Role(StrEnum):
    EMPLOYEE = "employee"
    HR = "hr"


class Audience(StrEnum):
    """Who may read a document. HR staff can read both kinds."""

    EMPLOYEE = "employee"
    HR = "hr"


class Passage(BaseModel):
    """One section, or part of one, from a published policy."""

    passage_id: str
    document_id: str
    title: str
    section: str
    version: int
    effective_date: date
    audience: Audience
    text: str


class Citation(BaseModel):
    title: str
    section: str = ""
    version: int | None = None
    effective_date: date | None = None
    quote: str = ""
    url: str = ""  # only for external sources
    external: bool = False


class AnswerStatus(StrEnum):
    ANSWERED = "answered"  # from company policy, with citations
    EXTERNAL = "external"  # from an approved public source, not company policy
    CLARIFY = "clarify"  # needs a detail from the employee
    NEEDS_HR = "needs_hr"  # no supported answer, so contact HR
    GREETING = "greeting"
    ERROR = "error"  # a provider failed


class ChatResult(BaseModel):
    status: AnswerStatus
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    steps: list[str] = Field(default_factory=list)  # safe to show; never names restricted documents


class PolicyVersion(BaseModel):
    document_id: str
    title: str
    audience: Audience
    version: int
    effective_date: date
    chunks: int
    active: bool


class PublishResult(BaseModel):
    status: str  # "published" or "unchanged"
    policy: PolicyVersion
