"""Turns a question into an answer that is backed by policy, or says who can help."""
import logging
import re
from datetime import date

from langgraph.graph import END, START, StateGraph

from app.core.config import get_settings
from app.models import AnswerStatus, ChatResult, Citation, Passage, Role
from app.rag import privacy, public_lookup, vectorstore
from app.rag.llm import get_model
from app.rag.state import Statement, WorkflowState

logger = logging.getLogger(__name__)

NUMBER_WORDS = {
    "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
    "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19",
    "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90", "hundred": "100", "once": "1", "twice": "2",
}  # fmt: skip
LINK = re.compile(r"https?://\S+|\S+@\S+|\b(?:[a-z][\w-]+\.)+[a-z]{2,}\S*", re.IGNORECASE)


def ask(question: str, role: Role) -> ChatResult:
    masked = privacy.mask(question)
    state: WorkflowState = {"question": masked, "query": masked, "role": role, "retries": 0}
    limit = 10 + 3 * get_settings().max_retries  # each retry runs three more steps
    try:
        # Streaming keeps the steps completed so far if a provider then fails.
        for latest in GRAPH.stream(state, {"recursion_limit": limit}, stream_mode="values"):
            state = latest
    except Exception as error:  # noqa: BLE001 - every provider fails in its own way
        # The message could contain the question, so only the type is logged.
        logger.error("Answer workflow failed: %s", type(error).__name__)
        return ChatResult(
            status=AnswerStatus.ERROR,
            answer=f"Something went wrong while looking this up. Please try again, {_or_contact()}",
            steps=[*state.get("steps", []), "Stopped because a service did not respond properly."],
        )
    return ChatResult(
        status=state["status"],
        answer=state["answer"],
        citations=state.get("citations", []),
        steps=state["steps"],
    )


def _or_contact() -> str:
    return f"or contact HR at {get_settings().hr_contact}."


def _needs_hr(reason: str, step: str) -> dict:
    return {
        "status": AnswerStatus.NEEDS_HR,
        "answer": f"{reason} Please contact HR at {get_settings().hr_contact}.",
        "citations": [],
        "steps": [step],
    }


# --- Steps ------------------------------------------------------------------


def classify(state: WorkflowState) -> dict:
    """Runs locally, so no provider sees a message until we know that it needs one."""
    question = state["question"]
    if privacy.is_greeting(question):
        return {"route": "greeting"}
    if privacy.is_personal_lookup(question):
        return {"route": "personal"}
    # A question that held personal details never leads to a web lookup.
    if privacy.MASK not in question and public_lookup.asks_for_holiday_dates(question):
        return {"route": "public"}
    return {"route": "policy"}


def greet(state: WorkflowState) -> dict:
    return {
        "status": AnswerStatus.GREETING,
        "answer": "Hello. Ask me about a company policy, such as leave, remote work or benefits.",
        "steps": ["Replied without searching."],
    }


def personal_record(state: WorkflowState) -> dict:
    return _needs_hr(
        "I can't see personal records such as your leave balance or pay. You can check them in the "
        "HR portal. I can explain the policy if you ask about the rule itself.",
        "Recognised a question about a personal record, so nothing was searched.",
    )


def search_policies(state: WorkflowState) -> dict:
    query = state["query"].replace(privacy.MASK, " ").strip()
    passages = vectorstore.search(query, state["role"]) if query else []
    found = "Found sections that may help." if passages else "Found no matching section."
    return {"passages": passages, "steps": [f"Searched the policies you can read. {found}"]}


def grade(state: WorkflowState) -> dict:
    if not state["passages"]:
        return {"evidence": None}
    evidence = get_model().grade(state["question"], state["passages"])
    return {"evidence": evidence, "steps": ["Checked whether those sections answer the question."]}


def rewrite(state: WorkflowState) -> dict:
    query = privacy.mask(get_model().rewrite(state["question"]))[:300]
    return {
        "query": query,
        "retries": state["retries"] + 1,
        # Nothing from the failed search may reach the next answer.
        "passages": [],
        "evidence": None,
        "draft": None,
        "citations": [],
        "steps": ["Tried the search again with different words."],
    }


def write_draft(state: WorkflowState) -> dict:
    return {"draft": get_model().draft(state["question"], state["passages"])}


def check_citations(state: WorkflowState) -> dict:
    """Show the draft only if every statement is backed by the passage it names."""
    passages = {passage.passage_id: passage for passage in state["passages"]}
    statements = state["draft"].statements
    if not statements or not all(is_supported(s, passages) for s in statements):
        return _needs_hr(
            "I could not confirm an answer against the wording of the policy.",
            "Held back the answer because the policy text did not support all of it.",
        )
    citations = []
    for statement in statements:
        citation = _cite(passages[statement.passage_id], statement.quote)
        if citation not in citations:
            citations.append(citation)
    return {
        "status": AnswerStatus.ANSWERED,
        "answer": " ".join(statement.text.strip() for statement in statements),
        "citations": citations,
        "steps": ["Checked each statement against the policy wording."],
    }


def ask_for_detail(state: WorkflowState) -> dict:
    detail = state["evidence"].missing_detail
    wanted = "your location or employment type" if detail == "none" else f"your {detail}"
    return {
        "status": AnswerStatus.CLARIFY,
        "answer": f"The policy depends on {wanted}. Please ask again and include it.",
        "steps": ["Needed one more detail to pick the right rule."],
    }


def no_answer(state: WorkflowState) -> dict:
    evidence = state["evidence"]
    if evidence and evidence.verdict == "conflict":
        return _needs_hr(
            "The published policies do not agree on this, so I would rather not guess.",
            "Found policy sections that disagree.",
        )
    return _needs_hr(
        "I could not find an answer to this in the published policies.",
        "Stopped without an answer rather than guess.",
    )


def look_up_holidays(state: WorkflowState) -> dict:
    question = state["question"]
    country = public_lookup.named_country(question)
    if country is None:
        names = ", ".join(public_lookup.OFFICIAL_DOMAINS)
        return {
            "status": AnswerStatus.CLARIFY,
            "answer": "Which country do you mean? Public holidays differ by location. Please ask "
            f"again and name one of these: {names}.",
            "steps": ["Needed a country before looking for public holidays."],
        }
    if not get_settings().public_lookup_enabled:
        return _needs_hr(
            "I can't look up public holidays, and I would rather not guess the date.",
            "Did not search the web, because public lookups are turned off.",
        )
    named_year = re.search(r"\b20\d\d\b", question)
    year = int(named_year[0]) if named_year else date.today().year
    citations = public_lookup.find_public_holidays(country, year)
    if not citations:
        return _needs_hr(
            f"I could not find an official page listing public holidays in {country} for {year}.",
            "Searched the official government site and found nothing suitable.",
        )
    return {
        "status": AnswerStatus.EXTERNAL,
        "answer": f"These official pages cover public holidays in {country} for {year}. They are "
        "public information, not company policy, so check with HR which days the company observes.",
        "citations": citations,
        "steps": ["Searched an official government site using only the country and year."],
    }


# --- Checks -----------------------------------------------------------------


def is_supported(statement: Statement, passages: dict[str, Passage]) -> bool:
    """The quote must be in the passage, and the statement's numbers and links in the quote."""
    passage = passages.get(statement.passage_id)
    quote = _squash(statement.quote)
    if passage is None or not statement.text.strip() or len(quote.split()) < 3:
        return False
    return (
        _contains(_squash(passage.text), quote)
        and _numbers(statement.text) <= _numbers(quote)
        and all(link.rstrip(".,;:)") in quote for link in LINK.findall(statement.text))
    )


def _squash(text: str) -> str:
    return " ".join(text.split())


def _contains(text: str, quote: str) -> bool:
    """Match whole words and numbers only, so "0 days" is not found inside "20 days"."""
    pattern = rf"(?<!\w)(?<!\d[.,:]){re.escape(quote)}(?!\w|[.,:]\d)"
    return re.search(pattern, text) is not None


def _numbers(text: str) -> set[str]:
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    # "One" is only a number next to a unit: "one of your managers" is not a claim to check.
    text = re.sub(r"\bone(?=[ -](?:\w+ )?(?:hour|day|week|month|year)s?\b)", "1", text)
    words = {NUMBER_WORDS[word] for word in re.findall(r"[a-z]+", text) if word in NUMBER_WORDS}
    return words | set(re.findall(r"\d+(?:[.:]\d+)*", text))


def _cite(passage: Passage, quote: str) -> Citation:
    return Citation(
        title=passage.title,
        section=passage.section,
        version=passage.version,
        effective_date=passage.effective_date,
        quote=_squash(quote),
    )


# --- Graph ------------------------------------------------------------------


def after_grade(state: WorkflowState) -> str:
    verdict = state["evidence"].verdict if state["evidence"] else "weak"
    if verdict == "weak" and state["retries"] < get_settings().max_retries:
        return "rewrite"
    return {"enough": "write_draft", "needs_detail": "ask_for_detail"}.get(verdict, "no_answer")


def build_graph():
    graph = StateGraph(WorkflowState)
    graph.add_node("classify", classify)
    graph.add_node("greeting", greet)
    graph.add_node("personal", personal_record)
    graph.add_node("public", look_up_holidays)
    graph.add_node("policy", search_policies)
    graph.add_node("grade", grade)
    graph.add_node("rewrite", rewrite)
    graph.add_node("write_draft", write_draft)
    graph.add_node("check_citations", check_citations)
    graph.add_node("ask_for_detail", ask_for_detail)
    graph.add_node("no_answer", no_answer)

    graph.add_edge(START, "classify")
    # Only "policy" goes further. The public route has no path from or to the policy steps.
    graph.add_conditional_edges(
        "classify", lambda state: state["route"], ["greeting", "personal", "public", "policy"]
    )
    graph.add_edge("policy", "grade")
    graph.add_conditional_edges(
        "grade", after_grade, ["rewrite", "write_draft", "ask_for_detail", "no_answer"]
    )
    graph.add_edge("rewrite", "policy")
    graph.add_edge("write_draft", "check_citations")
    for ending in (
        "greeting", "personal", "public", "check_citations", "ask_for_detail", "no_answer"
    ):  # fmt: skip
        graph.add_edge(ending, END)
    return graph.compile()


GRAPH = build_graph()
