# Modified from entbappy's tutorial project. See NOTICE and CHANGES.md.
"""What the model must return, and what the workflow carries between steps."""
import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field

from app.models import AnswerStatus, Citation, Passage


class Evidence(BaseModel):
    """Whether the passages found can answer the question."""

    verdict: Literal["enough", "weak", "conflict", "needs_detail"]
    missing_detail: Literal["none", "location", "employment type"] = Field(
        description="The detail the employee must give when the verdict is needs_detail"
    )


class SearchQuery(BaseModel):
    query: str


class Statement(BaseModel):
    text: str = Field(description="One short sentence that answers part of the question")
    passage_id: str = Field(description="The id of the passage that supports it")
    quote: str = Field(description="Words copied exactly from that passage")


class Draft(BaseModel):
    statements: list[Statement]


class WorkflowState(TypedDict, total=False):
    question: str  # already masked
    query: str
    role: str
    route: Literal["greeting", "personal", "public", "policy"]
    retries: int
    passages: list[Passage]
    evidence: Evidence | None
    draft: Draft | None
    status: AnswerStatus
    answer: str
    citations: list[Citation]
    steps: Annotated[list[str], operator.add]
