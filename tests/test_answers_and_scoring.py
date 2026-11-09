"""The RAG answer contract (quote must be on the cited page and hold the number) and the
scoring rules. No network: rag.py creates its Google clients only on first use."""
import pytest

from rag import verify
from rag_eval import correct, rounded_ok
from score import matches

HITS = [
    {"page": 41, "text": "Research and development expense was $31,370 million in 2025, up from "
                         "$29,915 million in 2024."},
    {"page": 63, "text": "We paid dividends of $15,234 million during 2025."},
]


def answer(printed="31,370", page=41, quote="Research and development expense was $31,370 million in 2025",
           scale="millions", found=True):
    return {"found": found, "printed": printed, "scale": scale, "page": page, "quote": quote}


def test_verify_accepts_a_quote_on_the_cited_page():
    a = verify(answer(), HITS)
    assert a["checks"] == []
    assert a["value"] == 31_370e6
    assert a["retrieved_pages"] == [41, 63]


def test_verify_ignores_whitespace_differences_in_the_quote():
    a = verify(answer(quote="Research and development   expense was\n$31,370 million in 2025"), HITS)
    assert a["checks"] == []


def test_verify_flags_a_quote_from_another_page():
    a = verify(answer(page=63), HITS)
    assert "quote not found on the cited page" in a["checks"]


def test_verify_flags_an_invented_quote():
    a = verify(answer(quote="R&D expense was $31,370 million"), HITS)
    assert "quote not found on the cited page" in a["checks"]


def test_verify_flags_a_number_that_is_not_in_the_quote():
    a = verify(answer(printed="29,915"), HITS)
    assert "number not in the quote" in a["checks"]


def test_verify_leaves_abstentions_alone():
    a = verify(answer(found=False, printed=None, page=None, quote=None), HITS)
    assert a["value"] is None and a["checks"] == []


# --- scoring rules ------------------------------------------------------------------

def test_extraction_match_allows_rounding_to_the_printed_scale():
    assert matches("revenue", 391_035e6, 391_035_123_456)          # printed in millions
    assert not matches("revenue", 383_285e6, 391_035e6)             # wrong column
    assert matches("eps_diluted", 6.41, 6.414)
    assert not matches("eps_diluted", 6.41, 6.42)


def test_answer_correct_compares_magnitudes():
    # cash-flow statements print payments as "(15,234)"; XBRL stores them as positive
    assert correct(-15_234e6, 15_234e6)
    assert not correct(None, 15_234e6)
    assert not correct(15_000e6, 15_234e6)


@pytest.mark.parametrize("printed,scale,value,want,ok", [
    ("5.8", "billions", 5.8e9, 5_787e6, True),       # right at the precision printed
    ("5.7", "billions", 5.7e9, 5_787e6, False),
    ("5,787", "millions", 5_787e6, 5_787e6, True),
    ("5,780", "millions", 5_780e6, 5_787e6, False),   # exact figure printed, so no slack
])
def test_rounded_ok_gives_credit_only_to_printed_precision(printed, scale, value, want, ok):
    assert rounded_ok({"printed": printed, "scale": scale, "value": value}, want) is ok
