"""Word matching for demo mode, shared by the search and the demo model."""
import re

# Words that say nothing about the subject of a question.
_STOPWORDS = frozenset(
    "a about after all allowed am an and another any are as at be been being by can company "  # noqa: SIM905
    "could did do does during each every far feel for from get give go got had handbook "
    "happen happens has have he here how i if in into is it its know left let long look "
    "looking many may me mean message much must my need next normally of off on one or our "
    "over per please policies policy removed rule rules runbook say she should show so some "
    "take tell than that the their them there these they this three to today two up us want "
    "was we well what when where which while who why will with work would you your".split()
)
# Words found all over an HR handbook. "Parental leave" is not covered just because "leave" is.
_COMMON = (
    "account apply company day days detail details employee employees full hour hours hr "
    "information leave manager month months number people staff time week weeks year years"
)
# Everyday words and the handbook's word for the same thing.
_SYNONYMS = {
    "absence": "sick", "ill": "sick", "unwell": "sick", "call": "notify", "doctor": "medical",
    "health": "medical", "note": "documentation", "certificate": "documentation",
    "holiday": "annual", "pto": "annual", "vacation": "annual", "allowance": "receive",
    "entitlement": "receive", "book": "request", "approval": "approve",
    "home": "remote", "wfh": "remote", "kids": "dependent", "children": "dependent",
    "lunch": "meal", "bank": "payroll", "paid": "payroll", "pay": "payroll", "payday": "payroll",
    "payslip": "payroll", "salary": "payroll", "wages": "payroll", "missing": "discrepancies",
    "wrong": "discrepancies", "trouble": "retaliation", "triage": "priority",
}  # fmt: skip


def _stem(word: str) -> str:
    for ending in ("ment", "ness", "ing", "ly", "ed", "es", "s"):
        if ending == "s" and word.endswith("ss"):
            continue  # "dress" is not a plural
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            word = word.removesuffix(ending)
            break
    # So that "remote" meets "remotely", and "carry" meets "carried". "Care" must not become "car".
    return re.sub("y$", "i", word.removesuffix("e") if len(word) > 4 else word)


_STOP_STEMS = {_stem(word) for word in _STOPWORDS}
_COMMON_STEMS = {_stem(word) for word in _COMMON.split()}
_SYNONYM_STEMS = {_stem(word): _stem(other) for word, other in _SYNONYMS.items()}


def words(text: str) -> set[str]:
    """The subject words of a text, shortened to a stem, with synonyms made the same."""
    text = re.sub(r"(?:n't|'[a-z]+)\b", "", text.lower().replace("’", "'"))
    text = text.replace("in advance", "")  # "a salary advance" is a subject, "in advance" is not
    found = re.findall(r"[a-z][a-z0-9]+", text)
    stems = {_stem(word) for word in found if word not in _STOPWORDS} - _STOP_STEMS
    return {_SYNONYM_STEMS.get(stem, stem) for stem in stems}


def key_words(query: str) -> set[str]:
    """The words that make this question different from other HR questions, if it has any."""
    asked = words(query)
    return (asked - _COMMON_STEMS) or asked


def relevance(query: str, section: str, text: str) -> int:
    """How well a section fits a question. 0 means that it is about something else.

    At least two thirds of the key words must be there. Sending a question to HR is better than
    answering a different one, so "annual bonus" must not match the rule on annual leave.
    """
    heading = words(section)
    everything = heading | words(text)
    wanted = key_words(query)
    if not wanted or len(wanted & everything) * 3 < len(wanted) * 2:
        return 0
    asked = words(query)
    return 3 * len(asked & heading) + len(asked & everything)
