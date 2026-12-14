"""A web page for trying the pipeline by hand: pick a company, see the nine
extracted numbers next to the official XBRL values, ask any question about the
filing and open the cited page of the PDF.

Run:  uvicorn app:app --port 8080      then open http://localhost:8080
"""
import json
import time
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

import llamaindex_rag
import rag
from corpus import HOLDOUT, THIRD, TICKERS
from extract import FIELDS
from rag_eval import correct, rounded_ok
from score import matches

DATA = Path(__file__).parent / "data"
RESULTS = Path(__file__).parent / "results"
SETS = {**{t: "dev" for t in TICKERS}, **{t: "holdout" for t in HOLDOUT}, **{t: "third" for t in THIRD}}
MODES = ["li_rank", "dense_rank", "li_default", "hybrid_rank", "dense", "bm25"]

app = FastAPI(title="SEC doc-intel")


def load(ticker, name):
    path = DATA / ticker / name
    return json.loads(path.read_text()) if path.exists() else None


@lru_cache(maxsize=None)
def company_name(ticker):
    facts = load(ticker, "facts.json")
    return facts["entityName"] if facts else ticker


@lru_cache(maxsize=1)
def questions():
    by = {}
    for q in json.loads((RESULTS / "questions.json").read_text()):
        by.setdefault(q["ticker"], []).append(q)
    return by


def check_ticker(ticker):
    if ticker not in SETS:
        raise HTTPException(404, f"unknown ticker {ticker}")


@app.get("/")
def page():
    return FileResponse(Path(__file__).parent / "web" / "index.html")


@app.get("/api/companies")
def companies():
    out = []
    for t, which in SETS.items():
        meta = load(t, "meta.json") or {}
        out.append({"ticker": t, "name": company_name(t), "set": which,
                    "period_end": meta.get("period_end"), "pages": meta.get("pages")})
    return out


@app.get("/api/company/{ticker}")
def company(ticker: str):
    check_ticker(ticker)
    meta = load(ticker, "meta.json")
    key = load(ticker, "answer_key.json") or {}
    got = (load(ticker, "extracted.json") or {}).get("fields", {})
    route = load(ticker, "route.json") or {}
    rows = []
    for f in FIELDS:
        e = got.get(f) or {}
        official = key.get(f, {}).get("value")
        value = e.get("value")
        if official is None:
            outcome = "no official value"
        elif value is None:
            outcome = "missing"
        else:
            outcome = "correct" if matches(f, value, official) else "wrong"
        rows.append({"field": f, "value": value, "printed": e.get("printed"), "scale": e.get("scale"),
                     "page": e.get("page"), "row_label": e.get("row_label"),
                     "column_header": e.get("column_header"), "flags": e.get("flags", []),
                     "official": official, "outcome": outcome})
    labeled = [{"question": q["question"], "answer": q["answer"]} for q in questions().get(ticker, [])]
    return {"ticker": ticker, "name": company_name(ticker), "set": SETS[ticker], "meta": meta,
            "routed_pages": route.get("pages", []), "fields": rows, "questions": labeled}


class Ask(BaseModel):
    ticker: str
    question: str
    mode: str = "li_rank"      # best on the dev questions (LlamaIndex, page-sized chunks + ranker)
    answer: bool = True        # false = retrieval only, no Gemini call


@app.post("/api/ask")
def ask(req: Ask):
    check_ticker(req.ticker)
    if req.mode not in MODES:
        raise HTTPException(400, f"mode must be one of {MODES}")
    t0 = time.time()
    li = req.mode.startswith("li_")
    hits = (llamaindex_rag.search if li else rag.search)(req.question, req.ticker, req.mode)[:8]
    t1 = time.time()
    out = {"hits": [{"page": h["page"], "text": h["text"]} for h in hits],
           "seconds": {"retrieve": round(t1 - t0, 2)}}
    if req.answer:
        out["answer"] = (llamaindex_rag.answer_from if li else rag.answer_from)(
            req.question, company_name(req.ticker), hits)
        out["seconds"]["answer"] = round(time.time() - t1, 2)
        if not (out["answer"]["found"] and out["answer"]["printed"]):
            out["help"] = suggest(req.question, req.ticker, hits)
    # A question from the labeled set gets graded against its official value.
    known = next((q for q in questions().get(req.ticker, []) if q["question"] == req.question.strip()), None)
    if known:
        out["official"] = known["answer"]
        out["relevant_pages"] = known["relevant_pages"]
        a = out.get("answer")
        if a:  # same buckets as rag_eval.py
            out["grade"] = ("abstained" if a["value"] is None else "correct" if correct(a["value"], known["answer"])
                            else "right at printed precision" if rounded_ok(a, known["answer"]) else "wrong")
    return out


SUGGEST_PROMPT = """A user asked a question about {company}'s 10-K (fiscal year {fy}), and the search
over that filing could not answer it. The system answers questions with a single number
printed in the filing (revenue, margins, cash, debt, R&D, headcount, segment sales...).

User's question: {question}

Excerpts the search found (page: start of text):
{excerpts}

Write:
- reply: 1-2 friendly sentences saying why this can't be answered from this one filing
  (e.g. it asks for an opinion or a prediction, or about a different company, or the number
  simply isn't in these pages). No apology paragraphs.
- suggestions: 3 short questions about {company} that this filing CAN answer with a number,
  as close as possible to what the user seems to want (for "is it trending well?" suggest
  growth in revenue, net income, margins). Use the excerpts for ideas.
Call the company by its everyday name (Microsoft, not MICROSOFT CORPORATION)."""

SUGGEST_SCHEMA = {"type": "object", "properties": {
    "reply": {"type": "string"},
    "suggestions": {"type": "array", "items": {"type": "string"}}},
    "required": ["reply", "suggestions"]}


def suggest(question, ticker, hits):
    """Only when the answer step abstains: one small Gemini call that explains why and offers
    questions this filing can answer, plus a code check for companies the question names that
    are not the one selected (asking about Apple with Microsoft selected)."""
    other = [t for t in mh_agent.detect_tickers(question) if t != ticker]
    c = mh_agent.companies()[ticker]
    out = {"other_tickers": [{"ticker": t, "name": mh_agent.companies()[t]["name"]} for t in other],
           "multi_company": len(set(other) | {ticker}) > 1 and bool(other)}
    try:
        mh_agent.check_budget()
        meter = mh_agent.Meter()
        resp = rag.genai_client().models.generate_content(
            model=mh_agent.MODEL,
            contents=SUGGEST_PROMPT.format(
                company=c["name"], fy=c["fy_end"], question=question,
                excerpts="\n".join(f"p.{h['page']}: {' '.join(h['text'].split())[:300]}" for h in hits)),
            config=rag.types.GenerateContentConfig(
                temperature=0.3, response_mime_type="application/json", response_json_schema=SUGGEST_SCHEMA,
                thinking_config=rag.types.ThinkingConfig(thinking_budget=0)))
        meter.add(resp)
        mh_agent.record_spend(meter.usd)
        out.update(json.loads(resp.text))
        out["suggestions"] = out["suggestions"][:3]
    except Exception as e:  # noqa: BLE001  (the page still shows the plain "not found")
        out.update(reply=None, suggestions=[], error=f"{type(e).__name__}: {e}")
    return out


@app.get("/pdf/{ticker}")
def pdf(ticker: str):
    check_ticker(ticker)
    return FileResponse(DATA / ticker / "10k.pdf", media_type="application/pdf",
                        headers={"Content-Disposition": f'inline; filename="{ticker}-10k.pdf"'})


# ---- step 6: the multi-step agent, live --------------------------------------

import mh_agent  # noqa: E402
from fastapi.responses import StreamingResponse  # noqa: E402


@lru_cache(maxsize=1)
def mh_questions():
    return {q["id"]: q for q in json.loads((RESULTS / "mh_questions.json").read_text())}


@app.get("/agent")
def agent_page():
    return FileResponse(Path(__file__).parent / "web" / "agent.html")


@app.get("/api/mh/questions")
def mh_list():
    return [{"id": q["id"], "kind": q["kind"], "question": q["question"]} for q in mh_questions().values()]


@app.get("/api/mh/status")
def mh_status():
    return {"spent_today": round(mh_agent.spent_today(), 4), "daily_cap": mh_agent.DAILY_CAP_USD,
            "max_tool_calls": mh_agent.MAX_TOOL_CALLS, "companies": len(mh_agent.companies())}


@app.get("/api/mh/stream")
def mh_stream(design: str, q: str, qid: str | None = None, review: int = 0):
    """Server-sent events: one `data:` line per step, as the agent or pipeline takes it.
    A question from the test set (qid) is graded against its official answer at the end."""
    if design not in ("agent", "pipeline", "langgraph", "routed"):
        raise HTTPException(400, "design must be agent, pipeline, langgraph or routed")
    q = q.strip()[:500]
    if not q:
        raise HTTPException(400, "ask a question")
    known = mh_questions().get(qid) if qid else None
    tickers = known["tickers"] if (known and design == "pipeline") else None

    def events():
        try:
            if design == "langgraph":      # needs .lc_venv (LangGraph + LangChain); imported on first use
                import mh_langgraph
                gen = mh_langgraph.run_langgraph(q, review=bool(review))
            elif design == "routed":       # step 10: trained router -> code / light (Flash, thinking off) / agent
                import routed
                gen = routed.run_routed(q)
            else:
                gen = mh_agent.run_agent(q) if design == "agent" else mh_agent.run_pipeline(q, tickers)
            for ev in gen:
                if ev["type"] == "answer" and known:
                    ev["grade"] = mh_agent.grade(ev, known)
                    ev["official"] = {"answer": known["answer"], "unit": known["unit"],
                                      "winner": known["winner"], "inputs": known["inputs"]}
                yield f"data: {json.dumps(ev, default=str)}\n\n"
        except mh_agent.OverBudget as e:
            yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
        except Exception as e:  # noqa: BLE001  (end the stream with a message, not a dropped connection)
            yield f"data: {json.dumps({'type': 'error', 'error': f'{type(e).__name__}: {e}'})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ---- step 7: chat with follow-ups, two designs side by side ----------------------

@app.get("/chat")
def chat_page():
    return FileResponse(Path(__file__).parent / "web" / "chat.html")


@app.post("/api/chat/new")
def chat_new():
    import mh_chat
    return {"sid": mh_chat.new_session()}


@app.get("/api/chat/stream")
def chat_stream(design: str, sid: str, m: str, memory: str = "summary"):
    """One chat turn as server-sent events. Both designs share the session id, so they
    see the same conversation; each keeps its own memory of it (see mh_chat.py)."""
    import mh_chat
    if design not in ("rewrite", "memory"):
        raise HTTPException(400, "design must be rewrite or memory")
    if memory not in ("summary", "window", "full"):
        raise HTTPException(400, "memory must be summary, window or full")
    m = m.strip()[:500]
    if not m or not sid.isalnum():
        raise HTTPException(400, "bad message or session")

    def events():
        try:
            for ev in mh_chat.turn(design, sid, m, memory):
                yield f"data: {json.dumps(ev, default=str)}\n\n"
        except mh_agent.OverBudget as e:
            yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
        except Exception as e:  # noqa: BLE001  (end the stream with a message, not a dropped connection)
            yield f"data: {json.dumps({'type': 'error', 'error': f'{type(e).__name__}: {e}'})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
