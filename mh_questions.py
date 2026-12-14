"""Step 6a: multi-step questions, where one search should not be enough.

Every earlier question (questions.py) asks for ONE printed number from ONE
filing. These need two to four numbers, sometimes from two filings, plus
arithmetic:

  ratio      one company, two facts, a division   ("net margin")
  yoy        one company, this year and last year ("revenue change, %")
  pair_amt   two companies, one fact each         ("who spent more on R&D, by how much")
  pair_ratio two companies, two facts each        ("who had the higher operating margin, by how many points")

The answers are computed in code from the XBRL facts tagged in the SAME
filing as the PDF (same accession number), current and prior-year columns
both, so every input number is printed somewhere in the PDFs the system
searches. No LLM grades anything: an answer is right when its number is
within tolerance (0.3 percentage points for percentages, 1% for dollars)
and, for pairs, it names the right company.

Banks are left out: their "revenue" and "operating income" are not
comparable to anyone else's (see the bank results in score.py).

Run:  python mh_questions.py
Writes results/mh_questions.json
"""
import json
from datetime import date
from functools import lru_cache
from pathlib import Path

from questions import pages_with, printed_forms

DATA = Path(__file__).parent / "data"
RESULTS = Path(__file__).parent / "results"

CONCEPTS = {
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "operating_income": ["OperatingIncomeLoss"],
    "rnd": ["ResearchAndDevelopmentExpense",
            "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"],
}
LABEL = {"revenue": "revenue", "net_income": "net income",
         "operating_income": "operating income", "rnd": "research and development expense"}

RATIO = ["AAPL", "NVDA", "COST", "NKE", "DIS", "CAT", "LULU", "HD", "MCD", "ADBE", "INTC", "F"]
YOY = ["MSFT", "AMZN", "WMT", "PEP", "TGT", "SBUX", "NFLX", "DE", "LMT", "CVS", "META", "BA"]
# Candidates in order; the first 10 whose inputs all pass the checks are kept.
PAIR_AMT = [("MRK", "LLY"), ("PFE", "BMY"), ("GOOGL", "META"), ("AAPL", "MSFT"), ("JNJ", "ABT"),
            ("CRM", "ADBE"), ("AMGN", "BMY"), ("ORCL", "INTC"), ("NVDA", "INTC"), ("LLY", "JNJ"),
            ("MSFT", "GOOGL"), ("ABT", "AMGN"), ("BA", "LMT"), ("META", "NVDA"), ("F", "BA")]
PAIR_RATIO = [("KO", "PEP"), ("HD", "LOW"), ("MCD", "SBUX"), ("WMT", "TGT"), ("CVX", "XOM"),
              ("NKE", "LULU"), ("CAT", "DE"), ("COST", "WMT"), ("UPS", "F"), ("ABT", "JNJ"),
              ("MSFT", "AAPL"), ("GOOGL", "META"), ("NVDA", "INTC"), ("ADBE", "CRM"), ("MRK", "PFE"),
              ("LMT", "BA"), ("AMGN", "ABT")]
MAX_PAIRS = 10


@lru_cache(maxsize=None)
def load(t):
    meta = json.loads((DATA / t / "meta.json").read_text())
    facts = json.loads((DATA / t / "facts.json").read_text())
    key = json.loads((DATA / t / "answer_key.json").read_text())
    return meta, facts, key


def days(a, b):
    return (date.fromisoformat(b) - date.fromisoformat(a)).days


@lru_cache(maxsize=None)
def annual(t, field):
    """{period_end: value} for a full-year fact tagged in this filing."""
    meta, facts, key = load(t)
    gaap = facts["facts"].get("us-gaap", {})
    concepts = [key["revenue"]["concept"]] if field == "revenue" else CONCEPTS[field]
    for c in concepts:
        rows = [r for u in gaap.get(c, {}).get("units", {}).values() for r in u
                if r.get("accn") == meta["accn"] and r.get("start") and 350 <= days(r["start"], r["end"]) <= 380]
        if rows:
            return {r["end"]: r["val"] for r in rows}
    return {}


def current(t, field):
    meta = load(t)[0]
    return annual(t, field).get(meta["period_end"])


def prior(t, field):
    meta = load(t)[0]
    ends = sorted(e for e in annual(t, field) if e < meta["period_end"])
    return annual(t, field)[ends[-1]] if ends else None


@lru_cache(maxsize=None)
def pages(t):
    return json.loads((DATA / t / "pages.json").read_text())


def printed(t, value):
    """The number must be printed in the PDF, or nothing could find it. This is
    what catches a mis-tagged fact (J&J's "R&D" came out as $109 million)."""
    return value is not None and bool(pages_with(printed_forms(value), pages(t)))


def ok(t, *values):
    return all(printed(t, v) for v in values)


def name(t):
    return load(t)[1]["entityName"]


def fy(t):
    return load(t)[0]["period_end"]


def build():
    qs = []

    def add(kind, tickers, question, answer, unit, winner=None, inputs=None):
        qs.append({"id": f"{kind}-{'-'.join(tickers)}-{len(qs)}", "kind": kind, "tickers": tickers,
                   "question": question, "answer": round(answer, 4), "unit": unit,
                   "winner": winner, "inputs": inputs})

    ratios = [("net_income", "net profit margin (net income as a percentage of revenue)"),
              ("operating_income", "operating margin (operating income as a percentage of revenue)"),
              ("rnd", "research and development spending as a percentage of revenue")]
    for i, t in enumerate(RATIO):
        for field, words in ratios[i % 3:] + ratios[:i % 3]:      # rotate, take the first that exists
            top, rev = current(t, field), current(t, "revenue")
            if top and rev and ok(t, top, rev) and (field != "rnd" or 0.005 < top / rev < 0.6):
                add("ratio", [t], f"What was {name(t)}'s {words} for the fiscal year ended {fy(t)}?",
                    100 * top / rev, "percent", inputs={field: top, "revenue": rev})
                break

    for i, t in enumerate(YOY):
        field = ["revenue", "net_income", "operating_income"][i % 3]
        now, before = current(t, field), prior(t, field)
        if now and before and before > 0 and ok(t, now, before):   # % change from a loss is ambiguous
            add("yoy", [t], f"By what percentage did {name(t)}'s {LABEL[field]} change from the prior "
                f"fiscal year to the fiscal year ended {fy(t)}? (Negative if it fell.)",
                100 * (now - before) / abs(before), "percent", inputs={"current": now, "prior": before})

    for a, b in PAIR_AMT:
        if sum(q["kind"] == "pair_amt" for q in qs) >= MAX_PAIRS:
            break
        va, vb = current(a, "rnd"), current(b, "rnd")
        if va and vb and ok(a, va) and ok(b, vb) and all(
                0.005 < v / current(t, "revenue") < 0.6 for t, v in ((a, va), (b, vb))):
            win = a if va > vb else b
            add("pair_amt", [a, b], f"Which company spent more on research and development in its most "
                f"recent fiscal year, {name(a)} (fiscal year ended {fy(a)}) or {name(b)} (fiscal year ended "
                f"{fy(b)}), and how much more, in millions of dollars?",
                abs(va - vb) / 1e6, "usd_millions", winner=win, inputs={a: va, b: vb})

    for a, b in PAIR_RATIO:
        if sum(q["kind"] == "pair_ratio" for q in qs) >= MAX_PAIRS:
            break
        m = {}
        for t in (a, b):
            oi, rev = current(t, "operating_income"), current(t, "revenue")
            if oi and rev and ok(t, oi, rev):
                m[t] = 100 * oi / rev
        if len(m) == 2:
            win = max(m, key=m.get)
            add("pair_ratio", [a, b], f"Which company had the higher operating margin (operating income as a "
                f"percentage of revenue) in its most recent fiscal year, {name(a)} (fiscal year ended "
                f"{fy(a)}) or {name(b)} (fiscal year ended {fy(b)}), and by how many percentage points?",
                abs(m[a] - m[b]), "points", winner=win, inputs={t: round(v, 3) for t, v in m.items()})
    return qs


if __name__ == "__main__":
    qs = build()
    (RESULTS / "mh_questions.json").write_text(json.dumps(qs, indent=1))
    from collections import Counter
    print(len(qs), Counter(q["kind"] for q in qs))
    for q in qs[::7]:
        print(f"  {q['id']}: {q['answer']} {q['unit']} {q['winner'] or ''}\n    {q['question']}")
