"""Finds official public holiday pages. Only a country and a year ever leave this module."""
import re
from urllib.parse import urlparse

import httpx

from app.core.config import get_settings
from app.models import Citation

SEARCH_URL = "https://api.tavily.com/search"

# Country, the official domain that publishes its holidays, and the names employees use for it.
OFFICIAL_DOMAINS = {
    "Australia": "fairwork.gov.au",
    "Canada": "canada.ca",
    "India": "dopt.gov.in",
    "Singapore": "mom.gov.sg",
    "United Kingdom": "gov.uk",
    "United States": "opm.gov",
}
# "US" must be in capitals, because "us" is an ordinary word.
COUNTRY_NAMES = {
    "Australia": r"(?i:\baustralia\b)",
    "Canada": r"(?i:\bcanada\b)",
    "India": r"(?i:\bindia\b)",
    "Singapore": r"(?i:\bsingapore\b)",
    "United Kingdom": r"(?i:\b(?:united kingdom|uk|great britain|england|scotland|wales)\b)|\bU\.K\.",
    "United States": r"(?i:\b(?:united states|usa)\b)|\bUS\b|\bU\.S\.",
}

HOLIDAY = r"\b(?:public|bank|national|federal|gazetted) holidays?\b"
ASKS_FOR_DATE = re.compile(
    rf"\b(?:when (?:is|are)|next|upcoming|list|dates?|which days?)\b.*{HOLIDAY}"
    rf"|\bwhat (?:is|are) the (?:\w+ ){{0,2}}{HOLIDAY}|{HOLIDAY} (?:dates|list|calendar)\b"
    rf"|^is\b.*\b(?:a|an) {HOLIDAY}",
    re.IGNORECASE,
)
# Anything about how the company treats a holiday is a policy question, so it stays private.
COMPANY_MATTER = re.compile(
    r"\b(?:we|our|company|office|team|manager|policy|policies|rules?|contract|peopleprime|paid|pay"
    r"|payroll|salary|bank details|overtime|leave|sick|work|working|carry|claim|entitled"
    r"|entitlement|allowance|if)\b",
    re.IGNORECASE,
)


def asks_for_holiday_dates(question: str) -> bool:
    return bool(ASKS_FOR_DATE.search(question)) and not COMPANY_MATTER.search(question)


def named_country(question: str) -> str | None:
    """The one approved country in the question, or None if there is none or more than one."""
    found = [name for name, pattern in COUNTRY_NAMES.items() if re.search(pattern, question)]
    return found[0] if len(found) == 1 else None


def find_public_holidays(country: str, year: int) -> list[Citation]:
    """Search the country's official site. This never accepts the employee's question."""
    settings = get_settings()
    if not settings.public_lookup_enabled:
        raise RuntimeError("Public lookup is turned off")
    if not settings.tavily_api_key:
        raise RuntimeError("TAVILY_API_KEY is missing")
    domain = OFFICIAL_DOMAINS[country]
    response = httpx.post(
        SEARCH_URL,
        headers={"Authorization": f"Bearer {settings.tavily_api_key}"},
        json={
            "query": f"{country} public holidays {int(year)}",
            "include_domains": [domain],
            "max_results": 3,
        },
        timeout=settings.provider_timeout_seconds,
    )
    response.raise_for_status()
    results = response.json()["results"]
    return [_citation(result) for result in results if _is_official(result, domain, int(year))]


def _is_official(result: dict, domain: str, year: int) -> bool:
    """Check the address ourselves rather than trust the search service's domain filter."""
    url = result.get("url", "")
    # Browsers and urlparse disagree about these characters, which can disguise the real host.
    if re.search(r"[\s\\@]", url):
        return False
    try:
        address = urlparse(url)
        host = address.hostname or ""
    except ValueError:
        return False
    text = f"{result.get('title', '')} {result.get('content', '')}".lower()
    on_domain = host == domain or host.endswith("." + domain)
    return address.scheme == "https" and on_domain and "holiday" in text and str(year) in text


def _citation(result: dict) -> Citation:
    return Citation(
        title=result.get("title") or result["url"],
        quote=" ".join((result.get("content") or "").split())[:300],
        url=result["url"],
        external=True,
    )
