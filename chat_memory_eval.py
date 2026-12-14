"""Step 7b eval: three ways to keep a long chat in budget, on the same scripted conversation.

    full     keep every message (the baseline: each turn re-sends everything before it)
    window   past COMPACT_AT tokens, drop the oldest turns, keep the last KEEP_TURNS
    summary  past COMPACT_AT tokens, replace the oldest turns with a Flash-written summary

The script is six turns. The last one points back to turn 1 ("the drinks companies") after
four turns about other things, so it tests what each strategy forgets. It is graded against
the number computed from the official XBRL values, same tolerance as mh_agent.grade.

What it records per turn: the pre-flight token count (Gemini count_tokens, before the call),
what the first call was actually billed, tool calls, cost. The reviewer is off, so the
numbers measure memory only.

Run (from .lc_venv):  python chat_memory_eval.py            -> results/chat_memory_eval.json + .txt
Cost: about $0.50 for the three strategies.
"""
from __future__ import annotations

import json
from pathlib import Path

import mh_agent as base
import mh_chat
import mh_langgraph as g

RESULTS = Path(__file__).parent / "results"
SCRIPT = [
    "Which had the higher operating margin, Coca-Cola or PepsiCo?",
    "What about net margin?",
    "How did each company's revenue change from the prior year?",
    "Now compare Apple and Microsoft on net margin.",
    "Which of those two spent more on research and development?",
    "Back to the drinks companies: by how many points did their operating margins differ?",
]
FINAL = {"kind": "pair_ratio", "unit": "points", "winner": None}   # graded like a pair_ratio question


def official_gap() -> float:
    """KO and PEP operating margin, from the XBRL answer key (not from any model)."""
    def margin(t):
        key = json.loads((base.DATA / t / "answer_key.json").read_text())
        return 100 * key["operating_income"]["value"] / key["revenue"]["value"]
    return abs(margin("KO") - margin("PEP"))


def run(strategy: str) -> dict:
    sid = mh_chat.new_session()
    s = mh_chat.session(sid)
    turns = []
    for i, message in enumerate(SCRIPT, 1):
        row = {"turn": i, "message": message, "tool_calls": 0}
        for ev in g.run_langgraph(message, thread_id=sid, checkpointer=mh_chat.CHECKPOINTER,
                                  seen=s["seen"], strategy=strategy, review=False):
            if ev["type"] == "memory":
                row.update(counted=ev["tokens_after"], before=ev["tokens_before"],
                           dropped=ev["turns_dropped"], summarized=bool(ev.get("summary")))
            elif ev["type"] == "preflight":
                row["billed_first_call"] = ev["billed"]
            elif ev["type"] == "answer":
                row.update(answer=ev.get("answer_text"), number=ev.get("answer_number"))
            elif ev["type"] == "error":
                row["error"] = ev["error"]
            elif ev["type"] == "done":
                row.update(tool_calls=ev["tool_calls"], tokens_in=ev["tokens_in"], usd=ev["usd"])
        turns.append(row)
        print(strategy, i, {k: row.get(k) for k in ("counted", "billed_first_call", "dropped", "tool_calls", "usd")})
    last = turns[-1]
    gap = official_gap()
    graded = base.grade({"answer_number": last.get("number"), "winner_ticker": None},
                        {**FINAL, "answer": round(gap, 4)})
    return {"strategy": strategy, "turns": turns, "final_correct": graded["correct"], "final_why": graded["why"],
            "official_gap": round(gap, 2), "total_usd": round(sum(t.get("usd", 0) for t in turns), 4),
            "total_tokens_in": sum(t.get("tokens_in", 0) for t in turns)}


def report(runs: list[dict]) -> str:
    lines = [f"Chat memory strategies, one {len(SCRIPT)}-turn script (COMPACT_AT={g.COMPACT_AT:,} tokens, "
             f"KEEP_TURNS={g.KEEP_TURNS}, reviewer off)", ""]
    lines.append("Pre-flight tokens per turn (what the first call of each turn would send):")
    lines.append("turn  " + "  ".join(f"{r['strategy']:>9}" for r in runs))
    for i in range(len(SCRIPT)):
        lines.append(f"{i + 1:>4}  " + "  ".join(f"{r['turns'][i].get('counted', 0):>9,}" for r in runs))
    lines.append("")
    for r in runs:
        last = r["turns"][-1]
        lines.append(f"{r['strategy']:>8}: total ${r['total_usd']:.4f}, {r['total_tokens_in']:,} tokens in; "
                     f"last turn {'RIGHT' if r['final_correct'] else 'WRONG'} ({r['final_why']}), "
                     f"{last['tool_calls']} tool calls")
        lines.append(f"          last answer: {(last.get('answer') or last.get('error') or '')[:220]}")
    gaps = [t["billed_first_call"] - t["counted"] for r in runs for t in r["turns"] if t.get("billed_first_call")]
    if gaps:
        pct = [100 * (t["billed_first_call"] - t["counted"]) / t["billed_first_call"]
               for r in runs for t in r["turns"] if t.get("billed_first_call")]
        lines += ["", f"Pre-flight count vs billed (first call of each turn): billed minus counted ranged "
                      f"{min(gaps):+,} to {max(gaps):+,} tokens ({min(pct):+.1f}% to {max(pct):+.1f}%). The count is "
                      "an estimate: it leaves out the tool definitions and counts our text rendering of the "
                      "messages, not LangChain's exact request. Close enough to decide when to trim; not a bill."]
    lines.append(f"Official gap (XBRL): {runs[0]['official_gap']} points")
    return "\n".join(lines)


if __name__ == "__main__":
    runs = [run(s) for s in ("full", "window", "summary")]
    (RESULTS / "chat_memory_eval.json").write_text(json.dumps(runs, indent=1, default=str))
    text = report(runs)
    (RESULTS / "chat_memory_eval.txt").write_text(text, encoding="utf-8")
    print(text)
