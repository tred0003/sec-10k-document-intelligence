"""The code-side checks around Gemini's extraction. No network: every input is a small
hand-written page that mimics a real 10-K statement page."""
from extract import FIELDS, check, column_year, includes_nci, page_scale, to_number, wrong_year

INCOME_PAGE = """CONSOLIDATED STATEMENTS OF OPERATIONS
(In millions, except per share amounts)
Years ended December 31, 2025 2024 2023
Total revenues 391,035 383,285 394,328
Operating income 123,216 114,301 119,437
Net income 96,995 93,736 99,803
Diluted earnings per share 6.41 6.08 6.16
"""

BALANCE_PAGE = """CONSOLIDATED BALANCE SHEETS
(In millions)
December 31, 2025 2024
Cash and cash equivalents 29,943 30,737
Total assets 364,980 352,583
Total liabilities 308,030 290,437
Total stockholders' equity 56,950 62,146
"""

PAGES = {50: INCOME_PAGE, 52: BALANCE_PAGE}


def field(printed, page, value, row_label="", column_header="December 31, 2025", scale="millions"):
    return {"printed": printed, "page": page, "value": value, "row_label": row_label,
            "column_header": column_header, "scale": scale}


def clean_fields():
    """Every field read correctly from the 2025 column."""
    return {
        "revenue": field("391,035", 50, 391_035e6, "Total revenues"),
        "operating_income": field("123,216", 50, 123_216e6, "Operating income"),
        "net_income": field("96,995", 50, 96_995e6, "Net income"),
        "eps_diluted": field("6.41", 50, 6.41, "Diluted earnings per share", scale="units"),
        "operating_cash_flow": field(None, None, None),
        "total_assets": field("364,980", 52, 364_980e6, "Total assets"),
        "total_liabilities": field("308,030", 52, 308_030e6, "Total liabilities"),
        "stockholders_equity": field("56,950", 52, 56_950e6, "Total stockholders' equity"),
        "cash": field("29,943", 52, 29_943e6, "Cash and cash equivalents"),
    }


# --- small helpers -------------------------------------------------------------------

def test_to_number_handles_parentheses_dollars_and_dashes():
    assert to_number("(1,234)") == -1234
    assert to_number("$5.8") == 5.8
    assert to_number("−12") == -12
    assert to_number("—") is None
    assert to_number("n/a") is None


def test_wrong_year_accepts_the_fiscal_year_column():
    assert wrong_year("December 31, 2025", "2025-12-31") is None
    assert wrong_year("2025", "2025-12-31") is None
    # 52/53-week years end on varying days
    assert wrong_year("September 27, 2025", "2025-09-28") is None
    # fiscal years ending Jan-Mar are often labeled by the prior year (Walmart's "fiscal 2025")
    assert wrong_year("Fiscal 2025", "2026-01-31") is None


def test_wrong_year_rejects_other_columns():
    assert "not the fiscal year" in wrong_year("December 31, 2024", "2025-12-31")
    assert "spans several years" in wrong_year("2025 2024", "2025-12-31")
    assert wrong_year(None, "2025-12-31") == "no column header given"


def test_page_scale_reads_the_first_unit_mentioned():
    assert page_scale(INCOME_PAGE) == "millions"
    assert page_scale("Statement\nIn millions, except shares, which are in thousands") == "millions"
    assert page_scale("Statement\n(Dollars in thousands)") == "thousands"
    assert page_scale("no units here") is None


# --- the column check: the error that every consistency check misses ----------------

def test_column_year_finds_the_column_a_value_came_from():
    assert column_year("391,035", INCOME_PAGE) == (2025, 2025)
    assert column_year("383,285", INCOME_PAGE) == (2024, 2025)
    assert column_year("394,328", INCOME_PAGE) == (2023, 2025)


def test_check_flags_a_whole_prior_year_column_even_though_it_balances():
    """Gemini says '2025' but copied the 2024 column. The balance sheet still adds up
    (all numbers share the wrong column), so only the column check can see it."""
    fields = clean_fields()
    fields["total_assets"] = field("352,583", 52, 352_583e6, "Total assets")
    fields["total_liabilities"] = field("290,437", 52, 290_437e6, "Total liabilities")
    fields["stockholders_equity"] = field("62,146", 52, 62_146e6, "Total stockholders' equity")
    flags = check(fields, PAGES, "2025-12-31")
    for f in ("total_assets", "total_liabilities", "stockholders_equity"):
        assert flags[f] == ["value is in the 2024 column, latest is 2025"]


# --- check() end to end -------------------------------------------------------------

def test_check_passes_a_clean_extraction():
    assert check(clean_fields(), PAGES, "2025-12-31") == {}


def test_check_flags_a_value_not_on_the_cited_page():
    fields = clean_fields()
    fields["revenue"] = field("391,035", 52, 391_035e6, "Total revenues")   # wrong page
    assert "printed value not found on page 52" in check(fields, PAGES, "2025-12-31")["revenue"]


def test_check_flags_assets_not_equal_liabilities_plus_equity():
    fields = clean_fields()
    fields["total_liabilities"]["value"] = 250_000e6     # misread, 16% gap
    flags = check(fields, PAGES, "2025-12-31")
    for f in ("total_assets", "total_liabilities", "stockholders_equity"):
        assert any(r.startswith("assets != liabilities + equity") for r in flags[f])


def test_check_flags_pre_tax_income_taken_as_operating_income():
    fields = clean_fields()
    fields["operating_income"]["row_label"] = "Income before income taxes"
    assert "row is pre-tax income, not operating income" in check(
        fields, PAGES, "2025-12-31")["operating_income"]


def test_check_flags_scale_that_disagrees_with_the_page():
    fields = clean_fields()
    fields["revenue"]["scale"] = "thousands"
    fields["revenue"]["value"] = 391_035e3
    assert "page says millions, extraction used thousands" in check(
        fields, PAGES, "2025-12-31")["revenue"]


def test_check_flags_eps_with_the_opposite_sign_to_net_income():
    fields = clean_fields()
    fields["eps_diluted"]["value"] = -6.41
    flags = check(fields, PAGES, "2025-12-31")
    assert "net income and EPS have opposite signs" in flags["net_income"]
    assert "net income and EPS have opposite signs" in flags["eps_diluted"]


def test_check_covers_every_field():
    assert set(clean_fields()) == set(FIELDS)


# --- noncontrolling interest --------------------------------------------------------

EQUITY_PAGE = """Total liabilities 400,000
Total Company stockholders' equity 100,000
Noncontrolling interests 5,000
Total equity 105,000
Total liabilities and equity 505,000
"""

NET_INCOME_PAGE = """Income before income taxes 15,000
Provision for income taxes 3,000
Net income 12,000
Less: Net income attributable to noncontrolling interests 500
Net income attributable to Company 11,500
"""


def test_includes_nci_spots_equity_that_includes_minority_owners():
    assert includes_nci("stockholders_equity", "105,000", EQUITY_PAGE) is True
    assert includes_nci("stockholders_equity", "100,000", EQUITY_PAGE) is False


def test_includes_nci_spots_net_income_before_the_minority_share():
    assert includes_nci("net_income", "12,000", NET_INCOME_PAGE) is True
    assert includes_nci("net_income", "11,500", NET_INCOME_PAGE) is False
