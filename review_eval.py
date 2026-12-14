"""Step 9 eval: does the reviewer (Gemini 2.5 Pro, critique -> revise loop) make the
LangGraph agent's answers more often right, and what does it cost?

Runs every multi-step test question (results/mh_questions.json, graded against XBRL) twice
through the same LangGraph agent: reviewer off, reviewer on. Records per question: right or
wrong, score of each review, how many revisions, tool calls, cost.

The interesting rows are the disagreements: wrong -> right means a revision fixed it;
right -> wrong means the reviewer talked the agent out of a right answer. Count both.

Run (from .lc_venv):
    python review_eval.py --limit 10          a quick slice
    python review_eval.py --cap 6             all 42 questions; ~ $4-5, so the daily cap must be raised
Writes results/review_eval.json after every run (re-running resumes) and the report to .txt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mh_agent as base
import mh_langgraph as g

RESULTS = Path(__file__).parent / "results"


def run_one(q: dict, review: bool) -> dict:
    row = {"id": q["id"], "kind": q["kind"], "review": review, "reviews": []}
    for ev in g.run_langgraph(q["question"], review=review):
        if ev["type"] == "review":
            row["reviews"].append({"score": ev.get("score"), "revise": ev.get("revise"), "problems": ev.get("problems")})
        elif ev["type"] == "answer":
            row.update(number=ev.get("answer_number"), winner=ev.get("winner_ticker"), text=ev.get("answer_text"),
                       **base.grade(ev, q))
        elif ev["type"] == "error":
            row["error"] = ev["error"]
        elif ev["type"] == "done":
            row.update(tool_calls=ev["tool_calls"], usd=ev["usd"], seconds=ev["seconds"])
    row.setdefault("correct", False)
    row["revisions"] = sum(1 for r in row["reviews"] if r["revise"])
    return row


def report(rows: list[dict]) -> str:
    off = {r["id"]: r for r in rows if not r["review"]}
    on = {r["id"]: r for r in rows if r["review"]}
    ids = [i for i in off if i in on]
    n = len(ids)
    acc = lambda d: sum(d[i]["correct"] for i in ids)
    usd = lambda d: sum(d[i].get("usd", 0) for i in ids)
    fixed = [i for i in ids if not off[i]["correct"] and on[i]["correct"]]
    broke = [i for i in ids if off[i]["correct"] and not on[i]["correct"]]
    revised = [i for i in ids if on[i]["revisions"]]
    revised_right = [i for i in revised if on[i]["correct"]]
    lines = [f"Reviewer eval: {n} multi-step questions, LangGraph agent, reviewer {g.REVIEW_MODEL} "
             f"(pass >= {g.PASS_SCORE}/10, at most {g.MAX_REVISIONS} revisions)", "",
             f"right, reviewer off: {acc(off)}/{n}   cost ${usd(off):.3f}",
             f"right, reviewer on:  {acc(on)}/{n}   cost ${usd(on):.3f}",
             f"wrong -> right (fixed):  {len(fixed)}  {fixed}",
             f"right -> wrong (broken): {len(broke)}  {broke}",
             f"questions sent back at least once: {len(revised)}, right in the end: {len(revised_right)}",
             "",
             "Caution: the two runs also differ by ordinary run-to-run noise (the agent can pick different",
             "searches each time), so a 1-2 question difference on 42 is not evidence either way."]
    first_scores = [on[i]["reviews"][0]["score"] for i in ids if on[i]["reviews"] and on[i]["reviews"][0]["score"]]
    if first_scores:
        right_s = [on[i]["reviews"][0]["score"] for i in ids if on[i]["reviews"] and on[i]["correct"] and not on[i]["revisions"]]
        wrong_s = [on[i]["reviews"][0]["score"] for i in ids if on[i]["reviews"] and not off[i]["correct"]]
        avg = lambda xs: sum(xs) / len(xs) if xs else float("nan")
        lines.append(f"first-review score: avg {avg(right_s):.1f} on answers that were right, "
                     f"{avg(wrong_s):.1f} where the no-review run was wrong")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--cap", type=float, default=None, help="daily $ cap for this run (default: mh_agent's)")
    args = ap.parse_args()
    if args.cap:
        base.DAILY_CAP_USD = args.cap
    qs = json.loads((RESULTS / "mh_questions.json").read_text())[: args.limit]
    out = RESULTS / "review_eval.json"
    # Saved after every run, so a stopped eval resumes where it left off instead of starting over.
    rows = json.loads(out.read_text()) if out.exists() else []
    done = {(r["id"], r["review"]) for r in rows}
    if done:
        print(f"resuming: {len(done)} runs already saved")
    for q in qs:
        for review in (False, True):
            if (q["id"], review) in done:
                continue
            try:
                r = run_one(q, review)
            except base.OverBudget as e:      # raised before the first event: save what we have
                print(e)
                break
            rows.append(r)
            out.write_text(json.dumps(rows, indent=1, default=str))
            print(q["id"], "review" if review else "plain ", "RIGHT" if r["correct"] else "wrong",
                  [x["score"] for x in r["reviews"]], f"${r.get('usd', 0):.4f}")
        else:
            continue
        break
    text = report(rows)
    (RESULTS / "review_eval.txt").write_text(text, encoding="utf-8")
    print(text)
