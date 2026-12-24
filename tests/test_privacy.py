import pytest

from app.rag.privacy import MASK, is_greeting, is_personal_lookup, mask


@pytest.mark.parametrize(
    "secret",
    [
        "4111 1111 1111 1111",
        "4111-1111-1111-1111",
        "4111/1111/1111/1111",
        "4111|1111|1111|1111",
        "4111;1111;1111;1111",
        "4111,1111,1111,1111",
        "4111-1100-1200-1300",
        "01.12.20.21.22",
        "4111\u200b1111\u200b1111\u200b1111",
        "12345678",
        "+91 98765 43210",
        "(555) 123-4567",
        "+44 20 7946 0958",
        "priya.k+hr@example.co.in",
        "priya@okbank",
        "123-45-6789",
        "1234 5678 9012",
        "ABCDE1234F",
        "EMP-10423",
        "GB29 NWBK 6016 1331 9268 19",
        "QQ 12 34 56 C",
    ],
)
def test_personal_values_are_masked(secret):
    assert mask(f"My details: {secret}, please help") == f"My details: {MASK}, please help"


@pytest.mark.parametrize(
    "text, secret",
    [
        ("my account number is 4521", "4521"),
        ("Employee ID: 7731", "7731"),
        ("card ending in 4242", "4242"),
        ("sort code 12-34-56", "12-34-56"),
        ("my PIN is 9081", "9081"),
        ("employee id EMP-2024", "2024"),
        ("passport number is AB 123456", "123456"),
        ("bank account 12 34 56", "34"),
    ],
)
def test_short_values_are_masked_when_a_label_names_them(text, secret):
    masked = mask(text)
    assert MASK in masked
    assert secret not in masked


@pytest.mark.parametrize(
    "text",
    [
        "Can I carry over 5 days into 2027?",
        "I need 3 days from 2026-01-01 to 2026-01-03",
        "Leave on 31/12/2026 and 01-02-2027",
        "What changed in 2025-2026 and 2026/27?",
        "Is FY2026 different for the 401k?",
        "Working hours are 9:00 to 18:00, 24/7 support",
        "The allowance is 20,000 or 45000.00",
        "Can I put 5 days on account?",
        "Does my ID card expire in 2026?",
        "I want 5 2026-01-01",
        "Leave 24/12/26 - 02/01/27",
        "My salary is 1200000",
        "The band is 80000-95000",
        "The shift is 0900-1730",
        "Is ISO27001 training paid?",
        "A budget of 1,500,000 or 12,00,000",
    ],
)
def test_ordinary_numbers_and_dates_are_kept(text):
    assert mask(text) == text


@pytest.mark.parametrize("text", ["Hi", "hello there!", "Good morning, team", "Thanks so much."])
def test_greetings(text):
    assert is_greeting(text)


@pytest.mark.parametrize("text", ["", "Hi, how much leave do I get?", "history"])
def test_not_greetings(text):
    assert not is_greeting(text)


@pytest.mark.parametrize(
    "text",
    [
        "How many leave days do I have left?",
        "how much annual leave do I have remaining",
        "What is my leave balance?",
        "What’s my salary?",
        "Show me my payslip",
        "How many sick days have I used?",
    ],
)
def test_personal_lookups(text):
    assert is_personal_lookup(text)


@pytest.mark.parametrize(
    "text",
    [
        "How much annual leave do full-time employees get?",
        "How many sick days do I get each year?",
        "What happens to my leave balance if I resign?",
        "My salary is missing",
        "How many unused leave days can I carry over if I have some left?",
    ],
)
def test_policy_questions_are_not_personal_lookups(text):
    assert not is_personal_lookup(text)
