"""The trained router's cheap paths: company detection and when the code path must hand a
question up to the agent instead of answering. Offline: company names and fiscal years are
faked, so no filings and no Google credentials are needed."""
import pytest

import mh_agent
import routed

FAKE = {t: {"ticker": t, "name": n} for t, n in {
    "AAPL": "Apple Inc.", "MSFT": "MICROSOFT CORPORATION", "COST": "COSTCO WHOLESALE CORP /NEW",
    "LOW": "LOWES COMPANIES INC", "F": "Ford Motor Co", "DIS": "The Walt Disney Company",
    "INTC": "Intel Corporation", "JPM": "JPMorgan Chase & Co", "DE": "DEERE & CO",
    "USB": "U.S. BANCORP \\DE\\", "MRK": "Merck\xa0& Co., Inc."}.items()}


@pytest.fixture(autouse=True)
def fake_companies(monkeypatch):
    monkeypatch.setattr(mh_agent, "companies", lambda: FAKE)
    monkeypatch.setattr(routed, "fiscal_years", lambda tickers: {"2025"})


@pytest.mark.parametrize("q, want", [
    ("Apple's cost of sales?", ["AAPL"]),                     # "cost" is a word, not Costco
    ("Apple net income? Low or high?", ["AAPL"]),             # "low" is not Lowe's
    ("COST vs AAPL revenue?", ["COST", "AAPL"]),              # in capitals it is the ticker
    ("jpm cash?", ["JPM"]),                                   # a ticker that isn't a word: any case
    ("Intel vs Disney revenue?", ["INTC", "DIS"]),            # order follows the question
    ("U.S. BANCORP \\DE\\ total assets", ["USB"]),            # state code is not Deere
    ("Merck\xa0& Co. net income", ["MRK"]),                   # non-breaking space in the name
])
def test_detect_tickers(q, want):
    assert mh_agent.detect_tickers(q) == want


@pytest.mark.parametrize("q, measure", [
    ("What was Apple's revenue?", ("field", "revenue")),
    ("Which had the higher net margin, Apple or Microsoft?", ("ratio", "net_margin")),
    ("What was Apple's operating margin (operating income as a percentage of revenue) for the "
     "fiscal year ended 2025-09-27?", ("ratio", "operating_margin")),    # definition isn't 3 measures
    ("UPS op margin? (Apple)", ("ratio", "operating_margin")),
])
def test_code_path_answers(q, measure):
    assert routed.parse(q)[1] == measure


@pytest.mark.parametrize("q", [
    "What was Apple's gross profit?",                 # a variant the 9 fields don't hold
    "What was Apple's free cash flow?",
    "Apple's cost of sales?",
    "What was Apple's revenue in 2023?",              # not the filing's fiscal year
    "Apple's revenue two years ago?",
    "How much did Apple's revenue grow from last year?",
    "Which had more revenue, Ford or GM?",            # a comparison with only one known company
    "Apple R&D as a percentage of revenue?",          # a fact outside the 9
    "Apple, Microsoft and Intel: highest revenue?",   # 3 companies
])
def test_code_path_hands_up(q):
    tickers, measure, why = routed.parse(q)
    assert measure is None and why
