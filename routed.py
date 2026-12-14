"""Step 10c: answer a question by the cheapest path that can, chosen by the trained router.

    question --> router (XGBoost on hand-made features, ~1 ms, no API call)
                   |-- code   parse companies + measure, look up extract.py's numbers, do the math in Python
                   |-- light  one search of one filing (LlamaIndex + Vertex ranker) + Gemini 2.5 Flash,
                   |          thinking off (light="lite" for Flash-Lite: cheaper, 4 fewer right of 88)
                   '-- agent  the LangGraph agent (mh_langgraph.py)

Each cheap path checks itself and hands the question up a level when it can't be sure:
  code  -> agent  if the parser can't find exactly the companies and one measure it knows,
                  or a needed number was never extracted
  light -> agent  if the question doesn't name exactly one company, or the light model says the
                  passages don't contain the answer (found=false)
An escalation costs a little time; a wrong cheap answer costs trust. The events say which
path answered and why it moved.

Code-route numbers come from data/<T>/extracted.json: the system's own extraction from the
PDF (87.8% right on the clean test), NOT the official XBRL values, so grading stays honest.
"""
from __future__ import annotations

import json
import re
import time
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from google.genai import types

import mh_agent as base
import rag
import router

HERE = Path(__file__).parent
# The light path's model. routed_eval.py on 88 single-company questions: Flash-Lite 77 right at
# $0.0018 each, Flash thinking-off 81 at $0.0032, the Ask box (Flash, thinking on) 84 at $0.0049.
# Default: flash0, the middle option.
LIGHT_MODELS = {"lite": ("gemini-2.5-flash-lite", 0.10, 0.40, None),
                "flash0": ("gemini-2.5-flash", 0.30, 2.50, 0)}      # model, $/M in, $/M out, thinking budget
FLOOR = 0.5                              # router confidence below this -> agent

# measure words -> (kind, field or ratio). Ratios first, then the longest field phrases first.
MEASURES = [
    (r"(operating|\bop\.?) margin", ("ratio", "operating_margin")),
    (r"(net (profit )?margin|profit margin)", ("ratio", "net_margin")),
    (r"(return on equity|\broe\b)", ("ratio", "roe")),
    (r"(return on assets|\broa\b)", ("ratio", "roa")),
    (r"liabilities[- ]to[- ]equity", ("ratio", "liabilities_to_equity")),
    (r"(operating cash flow|cash flows? from operati\w+|cash from operations|cash provided by operating)",
     ("field", "operating_cash_flow")),
    (r"(operating income|operating profit|income from operations)", ("field", "operating_income")),
    (r"(diluted eps|earnings per share|\beps\b)", ("field", "eps_diluted")),
    (r"(net income|net profit|net earnings|bottom line|\bprofits?\b|\bearnings\b)", ("field", "net_income")),
    (r"(total liabilities|\bliab\w*)", ("field", "total_liabilities")),
    (r"(stockholders'?|shareholders'?)?\s*equity", ("field", "stockholders_equity")),
    (r"(total assets|\bassets\b)", ("field", "total_assets")),
    (r"(cash and cash equivalents|\bcash\b)", ("field", "cash")),
    (r"(revenues?|\bsales\b|top line|turnover)", ("field", "revenue")),
]
RATIOS = {"operating_margin": ("operating_income", "revenue", "operating margin", True),
          "net_margin": ("net_income", "revenue", "net margin", True),
          "roe": ("net_income", "stockholders_equity", "return on equity", True),
          "roa": ("net_income", "total_assets", "return on assets", True),
          "liabilities_to_equity": ("total_liabilities", "stockholders_equity", "liabilities-to-equity ratio", False)}
NAMES = {"revenue": "revenue", "operating_income": "operating income", "net_income": "net income",
         "eps_diluted": "diluted EPS", "operating_cash_flow": "operating cash flow", "total_assets": "total assets",
         "total_liabilities": "total liabilities", "stockholders_equity": "stockholders' equity", "cash": "cash"}


@lru_cache(maxsize=1)
def model():
    return joblib.load(HERE / "models" / "router.joblib")


def classify(q: str, m: dict | None = None) -> dict:
    m = m or model()
    t0 = time.time()
    if m["name"] == "xgb_feat":
        X = np.array([router.features(q)], dtype=np.float32)
    else:      # an embedding model would need one embedding call here
        X = router.matrix(m["name"], router.embed([q]), np.array([router.features(q)], dtype=np.float32))
    p = m["model"].predict_proba(X)[0]
    route = m["routes"][int(p.argmax())]
    if p.max() < FLOOR:
        route = "agent"
    return {"route": route, "p": round(float(p.max()), 3),
            "probs": {r: round(float(x), 3) for r, x in zip(m["routes"], p)}, "ms": round(1000 * (time.time() - t0), 2)}


# The code path only has the latest fiscal year's 9 totals. These mean "something else" -> hand up.
OTHER_TIME_RX = router.GROWTH_RX[:-3] + r"|ago|previous|prior|earlier|quarter\w*|q[1-4])\b"
MODIFIER_RX = (r"\b(gross|free cash|retained|pre-?tax|before (income )?tax\w*|cost of|debt|adjusted|non-gaap"
               r"|segment\w*|per employee|capex|capital expenditure\w*|average|excluding|ex-)")


def fiscal_years(tickers: list[str]) -> set[str]:
    years = set()
    for t in tickers:
        meta = json.loads((base.DATA / t / "meta.json").read_text())
        years.add(meta["period_end"][:4])
    return years


# ---- code route ----
def parse(q: str) -> tuple[list[str], tuple[str, str] | None, str]:
    """(tickers, (kind, measure) or None, reason if it can't be parsed)."""
    s = q.lower()
    tickers = base.detect_tickers(q)
    found = []
    for rx, m in MEASURES:
        if re.search(rx, s):
            found.append(m)
            s = re.sub(rx, " ", s)          # "operating margin" must not also count as "operating income"
    found = list(dict.fromkeys(found))
    ratios = [m for m in found if m[0] == "ratio"]
    if len(ratios) == 1:      # "operating margin (operating income as a percentage of revenue)" is one measure
        num, den = RATIOS[ratios[0][1]][:2]
        found = [m for m in found if m == ratios[0] or m[1] not in (num, den)]
    if not 1 <= len(tickers) <= 2:
        return tickers, None, f"names {len(tickers)} companies; code handles 1 or 2"
    if re.search(OTHER_TIME_RX, q.lower()):
        return tickers, None, "asks about another period; code has only the latest fiscal year"
    other_years = set(re.findall(r"\b(?:19|20)\d\d\b", q)) - fiscal_years(tickers)
    if other_years:
        return tickers, None, f"mentions {', '.join(sorted(other_years))}, not the filing's fiscal year"
    if re.search(router.OTHER_RX, q.lower()):
        return tickers, None, "names a fact outside the 9 extracted ones (R&D, taxes, goodwill...)"
    if re.search(MODIFIER_RX, q.lower()):
        return tickers, None, "asks for a variant (gross, free cash, pre-tax...) code doesn't compute"
    if len(tickers) == 1 and re.search(router.COMPARE_RX, q.lower()):
        return tickers, None, "a comparison naming only 1 known company"
    if len(found) != 1:
        return tickers, None, "no measure it knows" if not found else \
            f"several measures ({', '.join(m[1] for m in found)}); code handles one"
    return tickers, found[0], ""


def extracted(t: str, f: str) -> dict | None:
    e = json.loads((base.DATA / t / "extracted.json").read_text())["fields"].get(f) or {}
    return e if e.get("value") is not None else None


def code_answer(q: str) -> dict:
    """Returns an answer dict, or {'escalate': reason}."""
    tickers, m, why = parse(q)
    if m is None:
        return {"escalate": why}
    kind, measure = m
    rows, cites = {}, []
    for t in tickers:
        if kind == "field":
            e = extracted(t, measure)
            if not e:
                return {"escalate": f"{t} {measure} was not extracted"}
            v = e["value"]
            rows[t] = v if measure == "eps_diluted" else v / 1e6
            cites.append(f"[{t} p.{e['page']}]")
        else:
            num, den, _, pct = RATIOS[measure]
            a, b = extracted(t, num), extracted(t, den)
            if not (a and b) or not b["value"]:
                return {"escalate": f"{t} {num} or {den} was not extracted"}
            rows[t] = a["value"] / b["value"] * (100 if pct else 1)
            cites.append(f"[{t} p.{a['page']}]" + ("" if b["page"] == a["page"] else f" [{t} p.{b['page']}]"))
    label = NAMES.get(measure) or RATIOS[measure][2]
    pct = kind == "ratio" and RATIOS[measure][3]
    unit = "percent" if pct else "other" if kind == "ratio" else "usd" if measure == "eps_diluted" else "usd_millions"
    fmt = lambda v: f"{v:.2f}%" if pct else f"{v:.2f}" if kind == "ratio" else \
        f"${v:.2f}" if measure == "eps_diluted" else f"${v:,.0f} million"
    name = lambda t: base.companies()[t]["name"]
    if len(tickers) == 1:
        t = tickers[0]
        return {"answer_text": f"{name(t)}'s {label} was {fmt(rows[t])} {cites[0]}.",
                "answer_number": round(rows[t], 4), "unit": unit, "winner_ticker": None}
    a, b = tickers
    win, lose = (a, b) if rows[a] >= rows[b] else (b, a)
    gap = rows[win] - rows[lose]
    gap_txt = f"{gap:.2f} percentage points" if pct else fmt(gap)
    return {"answer_text": f"{name(win)} had the higher {label}: {fmt(rows[win])} {cites[tickers.index(win)]} vs "
                           f"{name(lose)}'s {fmt(rows[lose])} {cites[tickers.index(lose)]}, a difference of {gap_txt}.",
            "answer_number": round(gap, 4), "unit": "points" if pct else unit, "winner_ticker": win}


# ---- light route ----
def light_answer(q: str, meter: base.Meter, light: str = "flash0") -> dict:
    tickers = base.detect_tickers(q)
    if len(tickers) != 1:
        return {"escalate": f"names {len(tickers)} companies; light handles exactly 1"}
    t = tickers[0]
    import llamaindex_rag      # here, not at the top: it builds a Gemini client on import
    hits = llamaindex_rag.search(q, t, "li_rank")[:8]
    meter.rank_calls += 1
    excerpts = "\n\n".join(f"[page {h['page']}]\n{h['text']}" for h in hits)
    model_name, p_in, p_out, budget = LIGHT_MODELS[light]
    think = types.ThinkingConfig(thinking_budget=budget) if budget is not None else None
    resp = rag.genai_client().models.generate_content(
        model=model_name, contents=rag.PROMPT.format(company=base.companies()[t]["name"], question=q, excerpts=excerpts),
        config=types.GenerateContentConfig(temperature=0, response_mime_type="application/json",
                                           response_schema=rag.Answer, thinking_config=think))
    u = resp.usage_metadata
    meter.extra_usd += ((u.prompt_token_count or 0) * p_in
                        + ((u.candidates_token_count or 0) + (u.thoughts_token_count or 0)) * p_out) / 1e6
    a = rag.verify(rag.Answer.model_validate_json(resp.text).model_dump(), hits)
    if not (a["found"] and a.get("value") is not None):
        return {"escalate": f"{LIGHT_MODELS[light][0]} found no answer in the top passages", "raw": a}
    # a count (employees, shares, stores) is not dollars, however big
    count_q = re.search(r"\b(how many|number of|employees?|headcount|shares outstanding|stores|locations"
                        r"|restaurants|subscribers|members)\b", q.lower()) and not re.search(r"\$|dollar|how much", q.lower())
    unit = "usd_millions" if abs(a["value"]) >= 1e5 and not count_q else "other"
    return {"answer_text": f"{a['printed']} ({a['scale']}) [{t} p.{a['page']}]: \"{a.get('quote') or ''}\"",
            "answer_number": a["value"] / 1e6 if unit == "usd_millions" else a["value"], "unit": unit,
            "winner_ticker": None, "value": a["value"], "raw": a,
            "flags": a.get("checks", [])}


def run_routed(q: str, router_model: dict | None = None, escalate: bool = True, light: str = "flash0"):
    """Same event stream as the other designs: start, route, (escalate), the path's own events,
    answer, done. The done event carries the total cost across every path tried."""
    base.check_budget()
    meter, t0 = base.Meter(), time.time()
    c = classify(q, router_model)
    yield {"type": "start", "design": "routed"}
    yield {"type": "route", **c}
    route, tried, agent = c["route"], [], {}
    while True:
        tried.append(route)
        if route == "code":
            a = code_answer(q)
        elif route == "light":
            try:
                a = light_answer(q, meter, light)
            except Exception as e:  # noqa: BLE001
                a = {"escalate": f"light path error: {type(e).__name__}"}
        else:
            import mh_langgraph                     # LangGraph only loads when a question needs it
            for ev in mh_langgraph.run_langgraph(q):
                if ev["type"] == "start":
                    continue
                if ev["type"] == "done":            # the agent records its own spend; we only report it
                    agent = ev
                    break
                if ev["type"] == "answer":
                    ev["route"] = "agent"
                yield ev
            break
        if "escalate" not in a:
            yield {"type": "answer", "route": route, **{k: a.get(k) for k in
                   ("answer_text", "answer_number", "unit", "winner_ticker")},
                   "flags": a.get("flags", []), "value": a.get("value")}
            break
        nxt = "agent" if escalate else None
        yield {"type": "escalate", "from": route, "to": nxt, "why": a["escalate"]}
        if nxt is None:
            yield {"type": "answer", "route": route, "answer_text": None, "answer_number": None, "unit": "other",
                   "winner_ticker": None, "flags": [a["escalate"]], "value": None}
            break
        route = nxt
    base.record_spend(meter.usd)
    total = meter.summary()
    for k in ("tokens_in", "tokens_out", "ranker_calls", "usd"):
        total[k] = round(total[k] + agent.get(k, 0), 5)
    yield {"type": "done", "routes_tried": tried, "tool_calls": agent.get("tool_calls", 0),
           "seconds": round(time.time() - t0, 2), **total}


if __name__ == "__main__":
    import sys
    for ev in run_routed(sys.argv[1]):
        print(json.dumps(ev, default=str)[:400])
