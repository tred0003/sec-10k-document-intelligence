"""Step 7: a chat over the filings, two ways side by side, so follow-ups work.

    "Which had the higher operating margin, Coke or Pepsi?"
    "What about net margin?"                 <- same companies, new measure
    "And how did that change from last year?" <- both companies, net margin, two years

A follow-up is not a question on its own; it leans on the turns before it.
The two standard ways to handle that:

  rewrite   (history-aware retrieval, the common production shape)
            One cheap Gemini call reads the recent turns and rewrites the new
            message into a standalone question ("Compare Coca-Cola's and PepsiCo's
            net profit margins...") and names the companies. Then the ordinary
            pipeline runs on that question (since step 10: the trained router picks code,
            a light Flash call or the agent for it). Only the question text and answers are
            remembered, never the passages. Every turn searches from scratch.

  memory    (agent with conversation state)
            The LangGraph agent with a checkpointer: LangGraph saves the whole
            state after every step under a thread id, and the next turn on that
            thread starts from it. The model sees every earlier question, answer
            and tool result, so it can reuse a revenue figure it found two turns
            ago instead of searching again. The price: the history is re-sent on
            every turn, so each turn costs more than the last.

The page shows both, turn by turn, with each turn's cost and the running total.

Long conversations (step 7b): the memory design re-sends the history every turn, so each turn
costs more than the last. Before each turn the graph counts the tokens it is about to send and,
past a threshold, either drops the oldest turns (window) or replaces them with a summary
(summary). See mh_langgraph.py; chat_memory_eval.py measures the three strategies.

Sessions live in this process's memory (a dict and LangGraph's InMemorySaver):
a server restart forgets every conversation. A deployed version would use a
persistent checkpointer (SQLite or Postgres); the graph code would not change.
"""
from __future__ import annotations

import json
import time
import uuid

from google.genai import types
from langgraph.checkpoint.memory import InMemorySaver

import mh_agent as base
import mh_langgraph
import rag

CHECKPOINTER = InMemorySaver()
SESSIONS: dict[str, dict] = {}
HISTORY_TURNS = 6          # how many past turns the rewriter reads

REWRITE_PROMPT = """You turn a chat message into a standalone question for a search system over
companies' 10-K filings. The search system cannot see the conversation, so the question must
make sense on its own.

Companies available (ticker: name, fiscal year of the filing):
{companies}

Conversation so far (oldest first):
{history}

New message: {message}

Rules:
- Resolve every reference to earlier turns: "they", "that", "what about X", "and last year",
  "the other one". Carry over the companies, measures and years the message leaves implied.
- Name the companies in full in the question. Put their tickers in `tickers`, from the list only.
- If the message names a company that is not in the list, put its name in `missing`.
- If the message is a new question that does not depend on the conversation, keep it as is.
- If it is truly ambiguous even with the conversation, set `clarify` to one short question to
  ask the user, and leave `standalone_question` empty.

Return JSON: standalone_question, tickers (list), missing (list), clarify (string or null)."""

REWRITE_SCHEMA = {"type": "object", "properties": {
    "standalone_question": {"type": "string"},
    "tickers": {"type": "array", "items": {"type": "string"}},
    "missing": {"type": "array", "items": {"type": "string"}},
    "clarify": {"type": ["string", "null"]}},
    "required": ["standalone_question", "tickers", "missing", "clarify"]}


def new_session() -> str:
    sid = uuid.uuid4().hex[:12]
    SESSIONS[sid] = {"history": [], "seen": set(), "turn": 0}
    return sid


def session(sid: str) -> dict:
    if sid not in SESSIONS:
        SESSIONS[sid] = {"history": [], "seen": set(), "turn": 0}
    return SESSIONS[sid]


def _history_text(history: list[dict]) -> str:
    if not history:
        return "(none: this is the first message)"
    return "\n".join(f"User: {h['message']}\nAssistant: {h['answer']}" for h in history[-HISTORY_TURNS:])


# ---- design 1: rewrite, then the pipeline ----------------------------------

def rewrite_turn(sid: str, message: str):
    base.check_budget()
    s = session(sid)
    meter, t0 = base.Meter(), time.time()
    yield {"type": "start", "design": "rewrite"}
    answer_text, own_usd, sub_usd = None, 0.0, 0.0
    try:
        resp = rag.genai_client().models.generate_content(
            model=base.MODEL,
            contents=REWRITE_PROMPT.format(companies=base.company_lines(),
                                           history=_history_text(s["history"]), message=message),
            config=types.GenerateContentConfig(
                temperature=0, response_mime_type="application/json",
                response_json_schema=REWRITE_SCHEMA,
                thinking_config=types.ThinkingConfig(thinking_budget=base.THINKING)))
        meter.add(resp)
        own_usd = meter.usd                  # the rewrite call only; the pipeline records its own
        rw = json.loads(resp.text)
        known = base.companies()
        tickers = [t.upper() for t in rw.get("tickers") or [] if t.upper() in known]
        yield {"type": "rewrite", "standalone": rw.get("standalone_question"), "tickers": tickers,
               "missing": rw.get("missing") or [], "clarify": rw.get("clarify"),
               "seconds": round(time.time() - t0, 2)}
        if rw.get("clarify"):
            answer_text = rw["clarify"]
            yield {"type": "answer", "answer_text": answer_text, "answer_number": None, "unit": "other",
                   "winner_ticker": None, "flags": []}
        elif not tickers:
            missing = ", ".join(rw.get("missing") or []) or "the company you mean"
            answer_text = f"I don't have a 10-K for {missing} in this set of 60 companies."
            yield {"type": "answer", "answer_text": answer_text, "answer_number": None, "unit": "other",
                   "winner_ticker": None, "flags": []}
        else:
            # step 10: the standalone question goes to the trained router (code / light / agent)
            # instead of always running the pipeline. routed records its own spend.
            import routed
            for ev in routed.run_routed(rw["standalone_question"]):
                if ev["type"] == "start":
                    continue
                if ev["type"] == "done":         # fold the routed path's tokens and cost into this turn's
                    meter.tokens_in += ev.get("tokens_in", 0)
                    meter.tokens_out += ev.get("tokens_out", 0)
                    meter.rank_calls += ev.get("ranker_calls", 0)
                    sub_usd = ev.get("usd", 0.0)
                    continue
                if ev["type"] == "answer":
                    answer_text = ev.get("answer_text")
                    if rw.get("missing"):
                        ev.setdefault("flags", []).append(f"not in the 60 filings: {', '.join(rw['missing'])}")
                yield ev
    except Exception as e:  # noqa: BLE001
        yield {"type": "error", "error": f"{type(e).__name__}: {e}"}
    finally:
        base.record_spend(own_usd)           # the pipeline already recorded its own part
    s["history"].append({"message": message, "answer": answer_text or "(no answer)"})
    yield {"type": "done", "seconds": round(time.time() - t0, 1),
           **{**meter.summary(), "usd": round(own_usd + sub_usd, 5)}}


# ---- design 2: the LangGraph agent with a checkpointer ---------------------

def memory_turn(sid: str, message: str, strategy: str = "summary"):
    """strategy: how the agent keeps a long conversation in budget (see mh_langgraph's memory
    node): summary (default), window, or full (keep everything, the baseline)."""
    s = session(sid)
    for ev in mh_langgraph.run_langgraph(message, thread_id=sid, checkpointer=CHECKPOINTER, seen=s["seen"],
                                         strategy=strategy):
        if ev["type"] == "start":
            ev["design"] = "memory"
            ev["history_messages"] = len(CHECKPOINTER.get_tuple(
                {"configurable": {"thread_id": sid}}).checkpoint["channel_values"].get("messages", [])) \
                if CHECKPOINTER.get_tuple({"configurable": {"thread_id": sid}}) else 0
        yield ev


def turn(design: str, sid: str, message: str, strategy: str = "summary"):
    gen = rewrite_turn(sid, message) if design == "rewrite" else memory_turn(sid, message, strategy)
    yield from gen
