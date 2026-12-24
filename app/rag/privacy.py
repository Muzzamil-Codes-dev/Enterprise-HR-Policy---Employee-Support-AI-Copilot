"""Keeps personal details away from outside providers, and answers simple messages locally."""
import re
import unicodedata

MASK = "[removed]"

EMAIL = re.compile(r"[\w.+-]+@[\w.-]*\w")

# "account number 4521", "employee ID is E-204": the label gives away a value too short to spot alone.
LABELLED = re.compile(
    r"\b(?P<label>(?:bank (?:details|account)|account|acct|a/c|iban|ifsc|swift|sort code|routing"
    r"|credit card|debit card|card|cvv|pin|otp|passport|ssn|social security|national insurance"
    r"|aadhaar|pan|tax id|(?:employee|staff|payroll|national) (?:id|number|no)|id|phone|mobile)"
    r"(?:\s*(?:number|no\b\.?|code|is|was|ending(?: in)?|[:#=-]))*\s*)"
    r"(?P<value>(?-i:[A-Z]{1,3} (?=\d))?(?=[^\s\d]*\d)[A-Z\d][A-Z\d-]*(?:[ -]\d+)*)",
    re.IGNORECASE,
)

# National insurance numbers and spaced IBANs mix short groups of letters and digits.
FORMATTED_ID = re.compile(
    r"\b[A-Z]{2} ?\d{2} ?\d{2} ?\d{2} ?[A-D]\b"
    r"|\b[A-Z]{2}\d{2}(?: ?[A-Z\d]{4}){2,7}(?: ?[A-Z\d]{1,3})?\b"
)

# Dates, year ranges and money are matched first so that they are kept.
DAY = r"(?:0?[1-9]|[12]\d|3[01])"
YEAR = r"(?:19|20)\d\d"
DATE = (
    rf"(?<!\d)(?:{YEAR}[-./]{DAY}[-./]{DAY}|{DAY}[-./]{DAY}[-./]{YEAR}|{DAY}/{DAY}/\d\d)"
    r"(?![-./]?\d)"
)
YEARS = rf"(?<!\d){YEAR}[-/–](?:{YEAR}|\d\d)(?![-./]?\d)"
CLOCK = r"(?:[01]\d|2[0-3])(?:00|15|30|45)"
CLOCK_RANGE = rf"(?<!\d){CLOCK} ?[-–] ?{CLOCK}(?![\s-]?\d)"
# Amounts: 45000.00, 1,500,000, 12,00,000, 80000-95000, and a figure after a word such as salary.
AMOUNT = (
    r"(?<![\d.,])(?:\d{1,6}\.\d\d|\d{1,3}(?:,\d{2,3}){0,3},\d{3}(?:\.\d\d)?"
    r"|\d{1,5}00 ?[-–] ?\d{1,5}00)(?![\d.,-]?\d)"
    r"|\b(?i:salary|pay|wages|earn|bonus|allowance|amount)(?: (?:is|was|of))? [$£€₹]?\d{1,7}"
    r"(?![\s-]?\d)"
)
SEPARATOR = r"(?:[\s()._/|;–-]{0,3}|,)"
# Seven or more digits, however they are grouped, stopping before a date.
LONG_NUMBER = re.compile(
    rf"(?P<keep>{DATE}|{YEARS}|{CLOCK_RANGE}|{AMOUNT})|\+?\(?\d(?:{SEPARATOR}(?!{DATE})\d){{6,}}"
)
WORD = re.compile(r"[A-Za-z\d][\w-]*")
LONE_YEAR = re.compile(rf"(?<!\d){YEAR}(?!\d)")

GREETING = re.compile(
    r"(?:(?:hi|hello|hey|good (?:morning|afternoon|evening)|thanks|thank you|bye|goodbye"
    r"|how are you|there|team|everyone|so much|very much)[\s,.!?]*)+",
    re.IGNORECASE,
)
PERSONAL = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        (
            r"\bhow (?:many|much)\b(?!.{0,80}\b(?:carry|if)\b)(?=.{0,80}\b(?:i|my|me)\b)"
            r".{0,80}\b(?:leave|days?|holidays?|vacation|pto|time off)\b.{0,80}\b(?:left|remaining)\b"
        ),
        r"\bhow (?:many|much)\b.{0,80}\b(?:have i|i have|i've) (?:already )?(?:used|taken)\b",
        (
            r"\b(?:what(?:'s| is)|show(?: me)?|check|tell me|see|view)\b.{0,15}\bmy\b.{0,25}"
            r"\b(?:balance|payslips?|salary|rating|remaining leave)\s*[?.!]*$"
        ),
    )
]


def _mask_word(match: re.Match[str]) -> str:
    """Hide codes such as EMP12345 or ABCDE1234F, but keep words such as FY2026 401k or ISO27001."""
    word = re.sub(r"^ISO-?\d{4,5}$", "", LONE_YEAR.sub("", match[0]))
    has_letter = any(char.isalpha() for char in word)
    return MASK if has_letter and sum(char.isdigit() for char in word) >= 4 else match[0]


def _mask_labelled(match: re.Match[str]) -> str:
    digits = sum(char.isdigit() for char in match["value"])
    return match["label"] + MASK if digits >= 3 else match[0]


def mask(text: str) -> str:
    """Replace account, card, phone, email and ID-like values. Ordinary numbers and dates stay."""
    text = unicodedata.normalize("NFKC", text)
    # Invisible characters could split a number so that it is not recognised.
    text = "".join(char for char in text if unicodedata.category(char) != "Cf")
    text = EMAIL.sub(MASK, text)
    text = FORMATTED_ID.sub(MASK, text)
    text = LABELLED.sub(_mask_labelled, text)
    text = LONG_NUMBER.sub(lambda match: match["keep"] or MASK, text)
    return WORD.sub(_mask_word, text)


def is_greeting(text: str) -> bool:
    return GREETING.fullmatch(text.strip()) is not None


def is_personal_lookup(text: str) -> bool:
    """True for questions about the employee's own record, which this assistant cannot see."""
    text = text.replace("’", "'")
    return any(pattern.search(text) for pattern in PERSONAL)


def may_mean_own_balance(text: str) -> bool:
    """True if "How many leave days do I have?" could ask for the rule or for the employee's own record."""
    return re.search(r"\bhow (?:many|much)\b.{0,60}\bdo i have\b", text, re.IGNORECASE) is not None
