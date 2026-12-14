"""Step 10d: does routing keep accuracy while cutting cost and time?

Questions (all graded against official XBRL values):
  multi   all 42 multi-step questions (results/mh_questions.json)
  single  the 88 single-company questions about the 12 companies the router never trained on

Systems:
  routed      router trained on train companies only -> code / light (Flash-Lite) /
              agent. Honest on the single-company set; the 42 multi-step questions are themselves in
              the router's training data (31 in the train split), so their routing is partly in-sample.
             
              agent, cheap paths escalate to the agent when unsure
  agent       the LangGraph agent for everything (reviewer off). For multi-step questions this
              reuses the reviewer-off runs saved by review_eval.py where they exist.
  routed_flash0  single-company only: the same router, light path on Flash with thinking off
  flash_rag   single-company only: today's Ask-box path (LlamaIndex + ranker + Gemini 2.5 Flash).
              The light route is the same path with Flash-Lite, so this isolates the model swap.

Saves after every run and resumes. Runs 4 questions at a time.
Run: SEC_DAILY_CAP=7 python routed_eval.py [--agent-singles 30]
"""
from __future__ import annotations

import argparse
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import llamaindex_rag
import mh_agent as base
import rag
import routed
import router
from rag_eval import correct

RESULTS = Path(__file__).parent / "results"
OUT = RESULTS / "routed_eval.json"
_lock = threading.Lock()
_record = base.record_spend


def _locked_record(usd):                    # the spend file is read-modify-write; threads would race
    with _lock:
        _record(usd)


base.record_spend = _locked_record


def train_only_router() -> dict:
    rows = json.loads((RESULTS / "router_data.json").read_text())
    train, _, hold = router.split(rows)
    X = np.array([router.features(r["question"]) for r in train], dtype=np.float32)
    y = np.array([router.ROUTES.index(r["route"]) for r in train])
    return {"name": "xgb_feat", "model": router.make("xgb_feat").fit(X, y), "routes": router.ROUTES, "hold": hold}


def questions(hold: list[str]) -> list[dict]:
    qs = [{**q, "set": "multi"} for q in json.loads((RESULTS / "mh_questions.json").read_text())]
    qs += [{**q, "set": "single"} for q in json.loads((RESULTS / "questions.json").read_text()) if q["ticker"] in hold]
    return qs


def grade(q: dict, ans: dict) -> bool:
    if q["set"] == "multi":
        return base.grade(ans, q)["correct"]
    v = ans.get("value")
    if v is None and ans.get("answer_number") is not None:       # agent answers in $ millions or raw units
        n = ans["answer_number"]
        return correct(n * 1e6, q["answer"]) or correct(n, q["answer"])
    return correct(v, q["answer"])


def run_events(gen) -> dict:
    out = {"answer": None, "route": None, "escalated": None}
    for ev in gen:
        t = ev["type"]
        if t == "route":
            out["route"] = ev["route"]
            out["p"] = ev["p"]
        elif t == "escalate":
            out["escalated"] = ev["why"]
        elif t == "answer":
            out["answer"] = ev
        elif t == "error":
            out["error"] = ev["error"]
        elif t == "done":
            out["usd"], out["seconds"] = ev.get("usd", 0), ev.get("seconds")
            out["final_route"] = (ev.get("routes_tried") or [None])[-1]
    return out


def run(system: str, q: dict, rmodel: dict) -> dict:
    t0 = time.time()
    if system == "routed":
        r = run_events(routed.run_routed(q["question"], router_model=rmodel, light="lite"))
    elif system == "routed_flash0":       # same router, light path on Flash with thinking off
        r = run_events(routed.run_routed(q["question"], router_model=rmodel, light="flash0"))
    elif system == "agent":
        import mh_langgraph
        r = run_events(mh_langgraph.run_langgraph(q["question"]))
    else:   # flash_rag: the Ask box
        meter = base.Meter()
        hits = llamaindex_rag.search(q["question"], q["ticker"], "li_rank")[:8]
        excerpts = "\n\n".join(f"[page {h['page']}]\n{h['text']}" for h in hits)
        resp = rag.genai_client().models.generate_content(
            model=rag.MODEL, contents=rag.PROMPT.format(company=q["company"], question=q["question"], excerpts=excerpts),
            config=rag.types.GenerateContentConfig(temperature=0, response_mime_type="application/json",
                                                   response_schema=rag.Answer))
        meter.add(resp)
        meter.rank_calls += 1
        a = rag.verify(rag.Answer.model_validate_json(resp.text).model_dump(), hits)
        base.record_spend(meter.usd)
        r = {"answer": {"value": a.get("value") if a["found"] else None, "answer_number": None},
             "usd": meter.usd, "seconds": round(time.time() - t0, 2)}
    ans = r.get("answer") or {}
    r.update(id=q["id"], set=q["set"], system=system, correct=bool(ans) and grade(q, ans),
             seconds=r.get("seconds") or round(time.time() - t0, 2))
    r["answer_text"] = (ans.get("answer_text") or "")[:300]
    return r


def reused_agent_rows() -> list[dict]:
    """Reviewer-off agent runs from review_eval.py: same agent, same settings."""
    path = RESULTS / "review_eval.json"
    rows = []
    for r in json.loads(path.read_text()) if path.exists() else []:
        if not r["review"]:
            rows.append({"id": r["id"], "set": "multi", "system": "agent", "correct": r["correct"],
                         "usd": r.get("usd", 0), "seconds": r.get("seconds"), "reused": "review_eval.json"})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent-singles", type=int, default=30, help="how many single-company questions the agent baseline runs")
    args = ap.parse_args()
    rmodel = train_only_router()
    qs = questions(rmodel["hold"])
    rows = json.loads(OUT.read_text()) if OUT.exists() else reused_agent_rows()
    done = {(r["id"], r["system"]) for r in rows}
    singles = [q for q in qs if q["set"] == "single"]
    agent_singles = {q["id"] for q in random.Random(3).sample(singles, min(args.agent_singles, len(singles)))}
    jobs = [("routed", q) for q in qs]
    jobs += [("agent", q) for q in qs if q["set"] == "multi" or q["id"] in agent_singles]
    jobs += [("flash_rag", q) for q in singles]
    jobs += [("routed_flash0", q) for q in singles]
    jobs = [(s, q) for s, q in jobs if (q["id"], s) not in done]
    print(f"{len(qs)} questions, {len(jobs)} runs to do ({len(done)} saved)")
    base.check_budget()
    routed.model.cache_clear()
    base.companies()      # warm the cache once, before the threads

    def one(job):
        s, q = job
        try:
            r = run(s, q, rmodel)
        except base.OverBudget as e:
            return {"stop": str(e)}
        except Exception as e:  # noqa: BLE001
            r = {"id": q["id"], "set": q["set"], "system": s, "correct": False, "error": f"{type(e).__name__}: {e}"[:300]}
        with _lock:
            rows.append(r)
            OUT.write_text(json.dumps(rows, indent=1, default=str))
        print(s, q["id"], "RIGHT" if r["correct"] else "wrong", r.get("final_route") or "", f"${r.get('usd', 0):.4f}")
        return r

    with ThreadPoolExecutor(max_workers=3) as pool:
        for r in pool.map(one, jobs):
            if "stop" in r:
                print(r["stop"])
                break
    text = report(rows)
    (RESULTS / "routed_eval.txt").write_text(text, encoding="utf-8")
    print(text)


def report(rows: list[dict]) -> str:
    L = []
    by = lambda sys_, set_, ids=None: [r for r in rows if r["system"] == sys_ and r["set"] == set_
                                       and (ids is None or r["id"] in ids)]
    for set_ in ("multi", "single"):
        routed_rows = by("routed", set_)
        if not routed_rows:
            continue
        L.append(f"== {set_}-{'step' if set_ == 'multi' else 'company'} questions")
        for sys_ in ("routed", "routed_flash0", "agent", "flash_rag"):
            rs = by(sys_, set_)
            if not rs:
                continue
            ids = {r["id"] for r in rs}
            secs = [r["seconds"] for r in rs if r.get("seconds")]
            L.append(f"  {sys_:9} {sum(r['correct'] for r in rs):3}/{len(rs):<3} right   ${sum(r.get('usd', 0) for r in rs):.4f} total"
                     f"   ${sum(r.get('usd', 0) for r in rs) / len(rs):.5f}/question   median {np.median(secs) if secs else 0:.1f}s")
            if sys_ not in ("routed", "routed_flash0"):     # the routed system on exactly the same questions, for a fair pair
                same = [r for r in routed_rows if r["id"] in ids]
                if same:
                    L.append(f"  {'routed':9} {sum(r['correct'] for r in same):3}/{len(same):<3} right   "
                             f"${sum(r.get('usd', 0) for r in same):.4f} total   (same {len(same)} questions as {sys_})")
        routes = {}
        for r in routed_rows:
            k = (r.get("route"), r.get("final_route"))
            routes.setdefault(k, []).append(r["correct"])
        L.append("  routed: (router said -> answered by): right/n")
        for (a, b), v in sorted(routes.items(), key=lambda x: str(x)):
            L.append(f"     {a} -> {b}: {sum(v)}/{len(v)}")
        esc = [r for r in routed_rows if r.get("escalated")]
        if esc:
            L.append(f"  escalations ({len(esc)}): " + "; ".join(sorted({r['escalated'][:60] for r in esc}))[:600])
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
