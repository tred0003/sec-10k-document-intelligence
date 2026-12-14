"""Step 8: stock prices next to the filings, for the LangGraph agent's stock_price tool.

Source: Yahoo Finance's public chart endpoint (no API key, unofficial: fine for a
demo, not something to build a product on). Daily closes, plus the "adjusted"
close, which folds in splits and dividends, so a % change is the real return a
holder got.

What the tool returns is a summary, not hundreds of daily rows: the price on the
start and end days, the % change, the high and low, month-end closes, and the
S&P 500's % change over the same days. The benchmark matters: if Apple rose 20%
while the whole market rose 18%, the filing has little to do with it.

A 10-K does not predict prices. The question this supports is narrower and
honest: "after this filing came out, did the stock move the way the reported
results pointed, and did it beat the market?"
"""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import requests

DATA = Path(__file__).parent / "data"
URL = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
BENCH = ("^GSPC", "S&P 500")


def filed_date(ticker: str) -> str:
    return json.loads((DATA / ticker / "meta.json").read_text())["filed"]


@lru_cache(maxsize=256)
def _daily(sym: str, start: str, end: str) -> tuple:
    """((date, close, adj_close), ...) for trading days start..end inclusive."""
    p1 = int(datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp())
    p2 = int((datetime.fromisoformat(end) + timedelta(days=1)).replace(tzinfo=timezone.utc).timestamp())
    r = requests.get(URL.format(sym=sym), timeout=15, headers={"User-Agent": "Mozilla/5.0"},
                     params={"period1": p1, "period2": p2, "interval": "1d", "includeAdjustedClose": "true"})
    r.raise_for_status()
    res = (r.json().get("chart") or {}).get("result")
    if not res or not res[0].get("timestamp"):
        raise ValueError(f"no prices for {sym} between {start} and {end}")
    j = res[0]
    close = j["indicators"]["quote"][0]["close"]
    adj = ((j["indicators"].get("adjclose") or [{}])[0].get("adjclose")) or close
    rows = []
    for ts, c, a in zip(j["timestamp"], close, adj):
        if c is not None and a is not None:
            rows.append((datetime.fromtimestamp(ts, timezone.utc).date().isoformat(), round(c, 2), a))
    if len(rows) < 2:
        raise ValueError(f"fewer than two trading days for {sym} between {start} and {end}")
    return tuple(rows)


def _pct(a: float, b: float) -> float:
    return round((b - a) / a * 100, 2)


def _month_ends(rows) -> list[dict]:
    last = {}
    for d, c, _ in rows:
        last[d[:7]] = (d, c)
    picks = list(last.values())
    step = 1 if len(picks) <= 15 else 3            # long ranges: quarter-ends, to keep it short
    picks = picks[::-1][::step][::-1]
    return [{"date": d, "close": c} for d, c in picks]


def summary(ticker: str, start: str | None = None, end: str | None = None) -> dict:
    t = ticker.upper()
    filed = filed_date(t)
    start = start or filed
    end = end or date.today().isoformat()
    s, e = date.fromisoformat(start), date.fromisoformat(end)
    if not (date(2000, 1, 1) <= s < e <= date.today()):
        raise ValueError(f"dates must satisfy 2000-01-01 <= start < end <= today; got {start}..{end}")
    rows = _daily(t, start, end)
    bench = _daily(BENCH[0], start, end)
    hi = max(rows, key=lambda r: r[1])
    lo = min(rows, key=lambda r: r[1])
    return {
        "ticker": t, "source": "Yahoo Finance", "10k_filed": filed,
        "start": {"date": rows[0][0], "close": rows[0][1]},
        "end": {"date": rows[-1][0], "close": rows[-1][1]},
        "change_pct": _pct(rows[0][2], rows[-1][2]),            # adjusted: splits + dividends
        "high": {"date": hi[0], "close": hi[1]}, "low": {"date": lo[0], "close": lo[1]},
        "month_end_closes": _month_ends(rows),
        "benchmark": {"name": BENCH[1], "change_pct": _pct(bench[0][2], bench[-1][2])},
        "vs_benchmark_pts": round(_pct(rows[0][2], rows[-1][2]) - _pct(bench[0][2], bench[-1][2]), 2),
        "note": "change_pct uses prices adjusted for splits and dividends; closes are as traded.",
    }


if __name__ == "__main__":
    import sys
    print(json.dumps(summary(*sys.argv[1:]), indent=1))
