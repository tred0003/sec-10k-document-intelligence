"""Step 10a: labeled questions for the router (which path should answer this question?).

Three routes, cheapest first:

  code   every number the question needs is one of the 9 fields extract.py already pulled
         from the filing (current year only), and the math is a lookup, a ratio of two of
         them, or a comparison between companies. Answered by Python: no model call, $0.
  light  exactly one company, one fact that is NOT among the 9 (R&D, income taxes, goodwill...).
         One search of that filing + one Gemini 2.5 Flash-Lite call.
  agent  everything else: growth from last year (the 9 fields are current year only), several
         companies on a fact outside the 9, rankings, stock prices, open-ended questions.
         The LangGraph agent.

Where the labels come from (never from a model's opinion):
  real    results/questions.json (434 single-company facts outside the 9  -> light)
          results/mh_questions.json (42 multi-step, labeled by what they need)
  made    specs built here in code (route, companies, measure, operation), each phrased three
          ways by Gemini 2.5 Flash. The route is fixed by the spec, so the label is known.
          Gemini can drift from its spec; check_sample() prints some for a human check.

Writes results/router_data.json: [{question, route, source, tickers, slots}]
Run: python router_data.py        (~30 Gemini Flash calls, a few cents)
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from google.genai import types

import mh_agent as base
import rag

RESULTS = Path(__file__).parent / "results"
OUT = RESULTS / "router_data.json"
ROUTES = ("code", "light", "agent")

# The 9 extracted fields, in words people use. RATIOS are what code can compute from them.
FIELD_WORDS = {"revenue": "revenue / total sales", "operating_income": "operating income",
               "net_income": "net income / profit", "eps_diluted": "diluted earnings per share",
               "operating_cash_flow": "cash flow from operations", "total_assets": "total assets",
               "total_liabilities": "total liabilities", "stockholders_equity": "shareholders' equity",
               "cash": "cash and cash equivalents"}
RATIOS = {"operating_margin": ("operating_income", "revenue", "operating margin"),
          "net_margin": ("net_income", "revenue", "net profit margin"),
          "roe": ("net_income", "stockholders_equity", "return on equity"),
          "roa": ("net_income", "total_assets", "return on assets"),
          "liabilities_to_equity": ("total_liabilities", "stockholders_equity", "liabilities-to-equity ratio")}
# Facts outside the 9 (each needs a search of the filing).
OTHER_FACTS = ["research and development expense", "income tax expense", "goodwill", "share buybacks",
               "capital expenditures", "inventory", "depreciation and amortization", "long-term debt",
               "stock-based compensation", "dividends paid", "interest expense", "number of employees",
               "shares outstanding", "advertising expense", "number of stores or locations",
               "revenue from its largest segment", "lease liabilities", "accounts receivable"]

GEN_PROMPT = """Write natural questions a user might type into a chat box about companies' annual reports
(10-K filings). For each numbered spec below, write exactly 3 questions that ask for exactly what the
spec says, no more and no less. Vary the style across the three: one short and casual (how people
really type, may skip the year, may use a ticker or a nickname like "Coke"), one plain, one more
formal (may name the fiscal year). Do not add other measures, other companies, or growth/trend
words unless the spec asks for them.

Specs:
{specs}

Return JSON: a list with one object per spec, in order: {{"spec": <number>, "questions": [3 strings]}}"""
GEN_SCHEMA = {"type": "array", "items": {"type": "object", "properties": {
    "spec": {"type": "integer"}, "questions": {"type": "array", "items": {"type": "string"}}},
    "required": ["spec", "questions"]}}


def name(t: str) -> str:
    return f"{base.companies()[t]['name']} ({t})"


def make_specs(rng: random.Random) -> list[dict]:
    tickers = list(base.companies())
    specs = []

    def add(route, text, tickers_, slots):
        specs.append({"route": route, "spec": text, "tickers": tickers_, "slots": slots})

    for _ in range(40):          # code: one company, one of the 9
        t, f = rng.choice(tickers), rng.choice(list(FIELD_WORDS))
        add("code", f"{name(t)}'s {FIELD_WORDS[f]} for its latest fiscal year", [t], {"op": "lookup", "a": f})
    for _ in range(35):          # code: one company, a ratio of two of the 9
        t, r = rng.choice(tickers), rng.choice(list(RATIOS))
        add("code", f"{name(t)}'s {RATIOS[r][2]} for its latest fiscal year", [t], {"op": "ratio", "a": r})
    for _ in range(45):          # code: two companies compared on one of the 9 or a ratio
        a, b = rng.sample(tickers, 2)
        m = rng.choice(list(FIELD_WORDS) + list(RATIOS))
        words = FIELD_WORDS.get(m) or RATIOS[m][2]
        how = rng.choice(["which one is higher", "which one is higher and by how much", "the difference between them"])
        add("code", f"compare {name(a)} and {name(b)} on {words} (latest fiscal year): {how}", [a, b],
            {"op": "compare", "a": m})

    for _ in range(70):          # light: one company, one fact outside the 9
        t, f = rng.choice(tickers), rng.choice(OTHER_FACTS)
        add("light", f"{name(t)}'s {f} for its latest fiscal year", [t], {"fact": f})

    for _ in range(30):          # agent: growth (needs the prior year)
        t = rng.choice(tickers)
        m = rng.choice(list(FIELD_WORDS)[:3] + ["research and development expense", "free cash flow"])
        add("agent", f"how much {name(t)}'s {FIELD_WORDS.get(m, m)} grew or fell from the prior fiscal year, in percent",
            [t], {"why": "growth"})
    for _ in range(25):          # agent: two companies on a fact outside the 9
        a, b = rng.sample(tickers, 2)
        add("agent", f"compare {name(a)} and {name(b)} on {rng.choice(OTHER_FACTS)}: which is higher and by how much",
            [a, b], {"why": "two companies, fact outside the 9"})
    for _ in range(20):          # agent: three or more companies ranked
        ts = rng.sample(tickers, rng.choice([3, 4]))
        m = rng.choice(list(FIELD_WORDS) + OTHER_FACTS[:6])
        add("agent", f"rank {', '.join(name(t) for t in ts)} by {FIELD_WORDS.get(m, m)}", ts, {"why": "ranking 3+"})
    for _ in range(15):          # agent: stock price
        t = rng.choice(tickers)
        add("agent", f"how {name(t)}'s stock price has moved since its 10-K was filed, and whether the 10-K's results "
            "line up with that move", [t], {"why": "stock price"})
    for _ in range(15):          # agent: a ratio of a fact outside the 9
        t = rng.choice(tickers)
        f = rng.choice(["research and development expense", "share buybacks", "capital expenditures", "dividends paid"])
        add("agent", f"{name(t)}'s {f} as a percentage of its revenue", [t], {"why": "ratio with a fact outside the 9"})
    for _ in range(15):          # agent: open-ended
        t = rng.choice(tickers)
        topic = rng.choice(["whether the business is doing well", "the biggest risks it lists", "what drove its results",
                            "how its profitability compares with peers", "its strategy for next year"])
        add("agent", f"an open-ended question about {name(t)}: {topic}", [t], {"why": "open-ended"})
    return specs


def gen(text: str):
    return rag.genai_client().models.generate_content(
        model=base.MODEL, contents=GEN_PROMPT.format(specs=text),
        config=types.GenerateContentConfig(temperature=0.9, response_mime_type="application/json",
                                           response_json_schema=GEN_SCHEMA,
                                           thinking_config=types.ThinkingConfig(thinking_budget=0),
                                           http_options=types.HttpOptions(timeout=90_000)))


def generate(specs: list[dict], batch: int = 10) -> list[dict]:
    rows, meter = [], base.Meter()
    for i in range(0, len(specs), batch):
        chunk = specs[i:i + batch]
        text = "\n".join(f"{j + 1}. {s['spec']}" for j, s in enumerate(chunk))
        for attempt in range(3):      # high temperature for variety occasionally breaks the JSON
            try:
                resp = gen(text)
            except Exception as e:  # noqa: BLE001  (network hiccup: try again)
                print(f"batch {i // batch}: {type(e).__name__}, retry {attempt + 1}")
                continue
            meter.add(resp)
            try:
                items = json.loads(resp.text)
                break
            except ValueError:
                print(f"batch {i // batch}: bad JSON, retry {attempt + 1}")
        else:
            continue
        for item in items:
            s = chunk[item["spec"] - 1]
            for q in item["questions"][:3]:
                rows.append({"question": q.strip(), "route": s["route"], "source": "generated",
                             "tickers": s["tickers"], "slots": s["slots"], "spec": s["spec"]})
        print(f"generated {len(rows)} (${meter.usd:.4f})")
    base.record_spend(meter.usd)
    return rows


def real_rows() -> list[dict]:
    rows = []
    for q in json.loads((RESULTS / "questions.json").read_text()):
        rows.append({"question": q["question"], "route": "light", "source": "questions.json",
                     "tickers": [q["ticker"]], "slots": {"fact": q["concept"]}, "id": q["id"], "split": q["split"]})
    for q in json.loads((RESULTS / "mh_questions.json").read_text()):
        text = q["question"].lower()
        outside = "research and development" in text
        route = "agent" if (q["kind"] == "yoy" or outside) else "code"
        tickers = q["tickers"]
        slots = {}
        if route == "code":
            m = "operating_margin" if "operating margin" in text else "net_margin" if "net profit margin" in text \
                or "net margin" in text else None
            slots = {"op": "ratio" if q["kind"] == "ratio" else "compare", "a": m}
        rows.append({"question": q["question"], "route": route, "source": "mh_questions.json",
                     "tickers": tickers, "slots": slots, "id": q["id"]})
    return rows


def check_sample(rows: list[dict], n: int = 4, seed: int = 1) -> None:
    rng = random.Random(seed)
    for r in ROUTES:
        print(f"--- {r}")
        for row in rng.sample([x for x in rows if x["route"] == r and x["source"] == "generated"], n):
            print("  ", row["question"])


if __name__ == "__main__":
    base.check_budget()
    rows = real_rows() + generate(make_specs(random.Random(7)))
    OUT.write_text(json.dumps(rows, indent=1))
    from collections import Counter
    print(Counter((r["route"], r["source"]) for r in rows))
    check_sample(rows)
