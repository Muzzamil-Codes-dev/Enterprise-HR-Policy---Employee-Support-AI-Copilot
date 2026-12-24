"""Demo mode's word matching, tried on the questions from the independent review."""
import re
from datetime import date

import pytest

from app.core.config import BASE_DIR, get_settings
from app.models import AnswerStatus, Audience, Passage, Role
from app.rag import vectorstore, workflow
from app.rag.matching import relevance, words

SAMPLES = {
    Audience.EMPLOYEE: "company_hr_handbook.md",
    Audience.HR: "hr_operations_runbook.md",
}


def sections(audience: Audience) -> list[Passage]:
    text = (BASE_DIR / "data" / "sample_kb" / SAMPLES[audience]).read_text()
    return [
        Passage(
            passage_id=f"{audience}:{name}",
            document_id=audience,
            title=audience,
            section=name,
            version=1,
            effective_date=date(2026, 1, 1),
            audience=audience,
            text=body.strip(),
        )
        for name, body in re.findall(r"^## (.+)\n([^#]+)", text, re.MULTILINE)
    ]


@pytest.fixture(autouse=True)
def demo(monkeypatch):
    """Rank the real sample sections with relevance(), as the demo search does."""

    def search(query: str, role: Role) -> list[Passage]:
        readable = sections(Audience.EMPLOYEE)
        if role is Role.HR:
            readable += sections(Audience.HR)
        scores = [(relevance(query, p.section, p.text), p) for p in readable]
        ranked = sorted((s for s in scores if s[0]), key=lambda s: s[0], reverse=True)
        return [passage for _, passage in ranked[:4]]

    monkeypatch.setattr(vectorstore, "search", search)
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setenv("PUBLIC_LOOKUP_ENABLED", "false")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.mark.parametrize(
    "question, section, expected",
    [
        # The plan's acceptance cases and the examples on the page.
        ("How much annual leave do full-time employees get?", "Annual Leave", "20 days"),
        ("Can I work remotely three days every week?", "Remote Work Policy", "2 days per week"),
        ("What should I do if I am sick?", "Sick Leave", "notify their manager"),
        (
            "My salary is missing and my bank details are in this message.",
            "Payroll",
            "Payroll Support",
        ),
        # Questions the review found unanswered.
        ("How far in advance do I need to book leave?", "Annual Leave", "5 working days"),
        ("Do I need a doctor's note?", "Sick Leave", "medical documentation"),
        ("I'm ill today, what should I do?", "Sick Leave", "notify their manager"),
        (
            "Can I work from home while looking after my kids?",
            "Remote Work Policy",
            "dependent-care",
        ),
        ("How long is lunch?", "Working Hours and Attendance", "1-hour meal break"),
        ("How do I report bullying?", "Code of Conduct", "confidential ethics channel"),
        (
            "Will I get in trouble for reporting my manager?",
            "Code of Conduct",
            "should be reported",
        ),
        ("What happens if I am late?", "Working Hours and Attendance", "lateness"),
        ("What's the annual leave allowance?", "Annual Leave", "20 days"),
        ("What is the annual leave allowance?", "Annual Leave", "20 days"),
        ("I don't feel well, how do I call in sick?", "Sick Leave", "notify their manager"),
        ("Who approves my leave?", "Annual Leave", "Manager approval is required"),
        ("Is retaliation allowed?", "Code of Conduct", "is prohibited"),
        ("I haven't been paid", "Payroll", "final business day"),
        ("When is payday?", "Payroll", "final business day"),
        # Other ordinary wordings.
        ("Can I carry over unused leave?", "Annual Leave", "up to 5 days"),
        (
            "How many unused leave days can I carry over if I have some left?",
            "Annual Leave",
            "up to 5 days",
        ),
        ("Do I get health insurance?", "Benefits", "medical plan"),
        ("What are the working hours?", "Working Hours and Attendance", "9:00 AM to 6:00 PM"),
    ],
)
def test_covered_questions_are_answered_from_the_right_section(question, section, expected):
    result = workflow.ask(question, Role.EMPLOYEE)
    assert result.status == AnswerStatus.ANSWERED
    assert {citation.section for citation in result.citations} == {section}
    assert expected in result.answer


@pytest.mark.parametrize(
    "question",
    [
        # The review found these answered from a different rule.
        "How much is the annual bonus?",
        "What is the dress code?",
        "Is Christmas a holiday?",
        "Can I sell my annual leave?",
        "Is my medical information confidential?",
        "Do part-time employees get annual leave?",
        # Not in the handbook.
        "How much parental leave do I get?",
        "How much paternity leave do full-time employees get?",
        "What is the notice period?",
        "Can I bring my dog to work?",
        "Can I claim a taxi?",
        "How do I resign?",
        "Can I work from another country?",
        "Can I take unpaid leave?",
        "What is the pension contribution?",
        "Do I get a company car?",
        "How do I get a promotion?",
        "How do I change my bank details?",
        # Only in the HR runbook.
        "Show me the payroll triage runbook",
        "What is P1?",
        "What does P1 mean for payroll issues?",
        # In the handbook, but not in words that the demo can match.
        "Can I start work at 10am?",
    ],
)
def test_other_questions_go_to_hr(question):
    result = workflow.ask(question, Role.EMPLOYEE)
    assert result.status == AnswerStatus.NEEDS_HR
    assert result.citations == []


@pytest.mark.parametrize(
    "question", ["Show me the payroll triage runbook", "What is P1?", "What does P1 mean?"]
)
def test_hr_can_ask_about_the_runbook(question):
    result = workflow.ask(question, Role.HR)
    assert result.status == AnswerStatus.ANSWERED
    assert "P1: multiple employees are missing salary" in result.answer


def test_words_ignores_contractions_and_word_endings():
    assert words("What's the employee's carried-over days?") == words("employee carry day")
    assert words("I don't, you’re, a b c") == set()


def test_relevance_prefers_a_matching_heading():
    in_heading = relevance("sick", "Sick Leave", "Tell your manager.")
    assert in_heading > relevance("sick", "Payroll", "Sick days are paid.") > 0
    assert relevance("", "Sick Leave", "Tell your manager.") == 0
    assert relevance("dog", "Sick Leave", "Tell your manager.") == 0


@pytest.mark.parametrize(
    "question, section",
    [
        ("How do I apply for annual leave?", "Annual Leave"),
        ("Does the company provide life insurance?", "Benefits"),
        ("Who can I talk to confidentially about discrimination?", "Code of Conduct"),
        ("My salary is missing. My bank account is 12345678.", "Payroll"),
        ("What hours do we normally work?", "Working Hours and Attendance"),
        ("How many sick days am I allowed each year?", "Sick Leave"),
        ("Who do I tell if I am being harassed?", "Code of Conduct"),
    ],
)
def test_plain_questions_are_not_lost_to_strict_matching(question, section):
    result = workflow.ask(question, Role.EMPLOYEE)
    assert result.status == AnswerStatus.ANSWERED
    assert {citation.section for citation in result.citations} == {section}


@pytest.mark.parametrize(
    "question",
    ["Can I get a salary advance?", "Can I get a company phone?", "Can I take a career break?"],
)
def test_one_shared_word_is_not_enough(question):
    assert workflow.ask(question, Role.EMPLOYEE).status == AnswerStatus.NEEDS_HR
