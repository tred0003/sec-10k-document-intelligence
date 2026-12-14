"""Step 6c: the same agent, rebuilt in LangGraph + LangChain.

Same model (gemini-2.5-flash, thinking capped at 1,024 tokens, temperature 0),
the same four tools (plus stock_price, LangGraph only, step 8), same system prompt, same tool-call
cap and same daily budget as mh_agent.py. Only the loop changes hands: in
mh_agent.py it is a hand-written `for` loop; here it is a LangGraph graph.

The graph, drawn:

                          ┌──────────────────────────────┐
                          ▼                              │
  START ─► memory ─► agent ──(tool calls)──► tools ──────┘
             │        ▲  │
             │        │  ├──(called submit_answer)──► finish ─► review ──(score ≥ 8, or 2 revisions done)──► END
             │        │  │                                         │
             │        │  │                                         └──(score < 8)──┐
             │        └──┼─────────────────────(feedback as a message)──────────────┘
             │           └──(plain text, no tools)──────────────► END
             └──(conversation still too long after trimming)────► END

  memory  step 7b, chat only. Counts the tokens the next model call would send
          (Gemini's count_tokens, BEFORE paying for the call). Past COMPACT_AT
          it shrinks the history, by one of three strategies:
            full     do nothing (the baseline: every turn costs more than the last)
            window   drop the oldest turns, keep the last KEEP_TURNS (cheap, forgets)
            summary  one cheap Flash call rewrites the dropped turns as a short summary
                     (every company, number and citation) inside the system message
          Past MAX_REQUEST_TOKENS even after that, the turn is refused, not sent.
  review  step 9, OFF by default (review_eval.py: on 32 questions it fixed 0 answers, broke 2,
          and cost 2.8x; see results/review_eval.txt). A different model (Gemini 2.5 Pro) checks the submitted answer
          against the tool results: right numbers from the cited pages, right
          arithmetic, right company, answers the question. Structured output
          (a Pydantic model) gives a 1-10 score. Below PASS_SCORE its feedback goes
          back to the agent as a message and the agent revises; MAX_REVISIONS caps
          the loop so it always ends.

  agent   one Gemini call: LangChain's ChatGoogleGenerativeAI with the tools
          bound (bind_tools). Past MAX_TOOL_CALLS it is re-bound with only
          submit_answer and tool_choice forced, so it must answer.
  tools   LangGraph's prebuilt ToolNode: runs every tool call in the last
          message, appends a ToolMessage per call. A tool that raises comes
          back to the model as an error message, not a crash.
  finish  reads submit_answer's arguments into the state as the answer.

State is a TypedDict. `messages` uses the add_messages reducer, so each node
returns only its new messages and LangGraph appends them; `tool_calls` counts
searches + reads + calculator calls for the cap.

Why not create_react_agent (LangGraph's one-line prebuilt agent)? It would
work, but hides the three things worth learning here: the state, the router
and the forced final turn. This file writes them out.

Streaming: graph.stream(..., stream_mode="updates") yields one update per node
as it finishes; to_events() turns those into the same event dicts as
mh_agent.py, so the web page shows all three designs with one renderer.
"""
from __future__ import annotations

import json
import time
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

import mh_agent as base
import prices
import rag
from index import PROJECT

VERTEX = {"vertexai": True, "project": PROJECT, "location": "us-central1", "max_retries": 3}
LLM = ChatGoogleGenerativeAI(model=base.MODEL, temperature=0, thinking_budget=base.THINKING, **VERTEX)

# ---- step 7b: memory (chat only) ----
STRATEGIES = ("summary", "window", "full")
COMPACT_AT = 12_000          # tokens the next call would send; past this the history is shrunk
KEEP_TURNS = 1               # most recent full turns kept word for word
MAX_REQUEST_TOKENS = 60_000  # hard stop: refuse the turn rather than send more than this
SUMMARY_MARK = "\n\nSUMMARY OF EARLIER TURNS"
SUMMARIZER = ChatGoogleGenerativeAI(model=base.MODEL, temperature=0, thinking_budget=0, **VERTEX)

SUMMARY_PROMPT = """You keep the running memory of a conversation between a user and an analyst agent that
answers questions from companies' 10-K filings. The older turns below are about to be deleted
from the agent's context to save tokens. Rewrite them as a short summary the agent can keep using.

Keep, exactly: every company, measure and fiscal year discussed, every number found with its
citation as [TICKER p.N], and every final answer given. Keep what the user seems to be comparing.
Drop: search attempts, passages, reasoning, pleasantries. Plain bullet points, at most 15.

Summary so far (from turns deleted earlier; fold it in):
{previous}

Turns being deleted now:
{turns}"""

# ---- step 9: the reviewer ----
REVIEW_MODEL = "gemini-2.5-pro"
REVIEW_PRICE_IN, REVIEW_PRICE_OUT = 1.25, 10.00     # $ per million tokens, thinking bills as output
PASS_SCORE = 8
MAX_REVISIONS = 2
REVISION_TOOL_CALLS = 4      # extra tool calls a revision may make past the cap
REVIEWER = ChatGoogleGenerativeAI(model=REVIEW_MODEL, temperature=0, thinking_budget=1024, **VERTEX)


class Review(BaseModel):
    """The reviewer's verdict on one submitted answer."""
    score: int = Field(ge=1, le=10, description="10 = every number is in the evidence or correctly computed "
                       "from it, and the answer fully answers the question; 8 = minor wording issues only; "
                       "5 = a number, company or year is wrong or unsupported; 1 = wrong or off-topic.")
    problems: list[str] = Field(description="Each concrete problem, one per item, naming the number or claim. "
                                "Empty if there are none.")
    feedback: str = Field(description="What the writer must do to fix the answer, 1-2 imperative sentences "
                          "(e.g. 'Use total net sales from AAPL p.28, not product sales'). Empty if score >= 8.")


REVIEW_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", """You review answers written by an analyst agent about companies' 10-K filings. You did not
write the answer; your job is to catch its mistakes before a user sees it. Check, using ONLY the
evidence given (search passages, pages read, calculator results, and the conversation summary):
- Every number in the answer appears in the evidence, or is computed correctly from numbers that do.
- Each number belongs to the right company, the right measure and the right fiscal year.
- Citations [TICKER p.N] point at pages where that number appears in the evidence.
- answer_number matches the text, in the stated unit; winner_ticker is right for "which company" questions.
- The answer answers the question that was asked, not a nearby one.
A missing number in the evidence is a problem only if the answer relies on it. Do not reward
style. Be strict: a wrong year or a wrong line item (product sales instead of total sales) is a 5."""),
    ("human", """Question: {question}

Answer submitted:
  answer_text: {answer_text}
  answer_number: {answer_number}  unit: {unit}  winner_ticker: {winner}

Automatic checks (code, not a model): {checks}

Evidence:
{evidence}"""),
])


class State(TypedDict):
    messages: Annotated[list, add_messages]
    tool_calls: int
    answer: dict | None
    revisions: int
    review: dict | None
    memory: dict | None      # this turn's pre-flight count and what was trimmed
    summary: str             # running summary of deleted turns (kept across turns by the checkpointer)


CHAT_RULES = """

This is a conversation. Follow-up questions refer to earlier turns ("what about net margin?"
means the same companies as before). Numbers you already found earlier in this conversation
are still valid: reuse them, with their original citations, instead of searching again.
If a question is truly ambiguous, reply with one short clarifying question in plain text
instead of calling submit_answer. If a company is not in the list, say so."""

PRICE_RULES = """

Stock prices: the stock_price tool returns market prices from Yahoo Finance. The 10-K does not
contain them, and a 10-K does not predict a stock price: it reports the past year's results.
When asked whether a filing "predicted", "explained" or "lined up with" the stock price:
1. stock_price for the price change since the filing date (the default) and the S&P 500 over the same days.
2. Search the filing for what it reported: revenue and net income growth, margins, and any outlook it states.
3. Say whether the stock moved the way those results pointed, and whether it beat the S&P 500.
   Compare sizes too: if the price moved far more (or less) than revenue and earnings grew, say so;
   that gap is about investors' expectations, which the filing does not measure.
Do not say the results "drove", "caused" or "contributed to" the move. Say plainly that one company over one period cannot show the filing caused the move: prices also
react to news, the market and expectations. Cite prices as [Yahoo Finance]. Never give buy/sell advice."""


def is_user(m) -> bool:
    """A question typed by the user. The reviewer's feedback is also a HumanMessage (Gemini
    only has user and model turns), so it carries name='reviewer' to tell them apart."""
    return isinstance(m, HumanMessage) and m.name != "reviewer"


def _calls_by_id(messages) -> dict:
    return {c["id"]: c for m in messages if isinstance(m, AIMessage) for c in m.tool_calls}


def as_text(messages) -> str:
    """Every message as plain text, for count_tokens. The tool definitions that LangChain also
    sends are not in here, so the billed count runs a fixed amount higher; the page shows both."""
    out = []
    for m in messages:
        body = m.content if isinstance(m.content, str) else json.dumps(m.content, default=str)
        if isinstance(m, AIMessage) and m.tool_calls:
            body += " " + json.dumps([{"name": c["name"], "args": c["args"]} for c in m.tool_calls], default=str)
        out.append(f"{m.type}: {body}")
    return "\n".join(out)


def count_tokens(messages) -> int:
    """Pre-flight count: Gemini's own tokenizer, through the API, before the call is paid for.
    (The count call itself is free.)"""
    return rag.genai_client().models.count_tokens(model=base.MODEL, contents=as_text(messages)).total_tokens


def turns_as_text(messages) -> str:
    """The turns about to be deleted, cut down to what a summary needs: the questions, the
    answers given, and calculator results. Passages and reviewer notes are left out."""
    calls, out = _calls_by_id(messages), []
    for m in messages:
        if is_user(m):
            out.append(f"User: {m.content}")
        elif isinstance(m, AIMessage):
            for c in m.tool_calls:
                if c["name"] == "submit_answer":
                    out.append(f"Agent answered: {c['args'].get('answer_text')}")
            if not m.tool_calls and isinstance(m.text, str) and m.text.strip():
                out.append(f"Agent: {m.text.strip()}")
        elif isinstance(m, ToolMessage) and m.name == "calculator":
            expr = calls.get(m.tool_call_id, {}).get("args", {}).get("expression")
            out.append(f"  calculator: {expr} = {m.content}")
    return "\n".join(out)


def evidence_as_text(messages, summary: str | None, limit: int = 120_000) -> str:
    """What the reviewer may check against: every tool result still in the conversation, with
    the call that produced it, plus the summary of deleted turns."""
    calls, out = _calls_by_id(messages), []
    if summary:
        out.append(f"[summary of earlier turns]\n{summary}")
    for m in messages:
        if isinstance(m, ToolMessage) and m.name != "submit_answer":
            c = calls.get(m.tool_call_id, {})
            out.append(f"[{m.name} {json.dumps(c.get('args', {}), default=str)}]\n{m.content}")
    return "\n\n".join(out)[:limit] or "(no tool results)"


REVIEW_CHAIN = REVIEW_TEMPLATE | REVIEWER.with_structured_output(Review, include_raw=True)


def build(meter: base.Meter, seen: set, checkpointer=None, strategy: str = "full", review: bool = True):
    """A fresh graph per question: the tools close over this question's meter and
    the set of pages it has seen (for the citation check)."""
    known = base.companies()

    @tool
    def search_filing(ticker: str, query: str) -> list[str]:
        """Search ONE company's 10-K for passages. Returns the top passages with page numbers.
        Search for one fact at a time (e.g. 'total net sales', 'operating income',
        'research and development expense'), not the whole question."""
        t = ticker.upper()
        if t not in known:
            raise ValueError(f"unknown ticker {t!r}")
        hits = base.search(t, query, base.TOP_K, meter)
        seen.update((t, h["page"]) for h in hits)
        return [f"[{h['ticker']} p.{h['page']}] {base._clip(h['text'])}" for h in hits]

    @tool
    def read_page(ticker: str, page: int) -> str:
        """Read one whole page of a company's 10-K, e.g. to see a full table a passage cut off."""
        t = ticker.upper()
        if t not in known or not 1 <= page <= len(base.pages(t)):
            raise ValueError(f"no page {page} for {t!r}")
        seen.add((t, page))
        return f"[{t} p.{page}] {base._clip(base.pages(t)[page - 1], 6000)}"

    @tool
    def calculator(expression: str) -> float:
        """Exact arithmetic. Numbers and + - * / ** ( ) only, e.g. '(13762 / 47941) * 100'.
        Use it for EVERY calculation; never do math in your head."""
        return base.calculate(expression)

    @tool
    def stock_price(ticker: str, start_date: str | None = None, end_date: str | None = None) -> dict:
        """Stock prices from Yahoo Finance (NOT from the 10-K). Dates as YYYY-MM-DD. Defaults: start =
        the day this company's 10-K was filed, end = the latest trading day. Returns the close on the
        start and end days, % change (adjusted for splits and dividends), high, low, month-end closes,
        and the S&P 500's % change over the same days for comparison."""
        t = ticker.upper()
        if t not in known:
            raise ValueError(f"unknown ticker {t!r}")
        return prices.summary(t, start_date or None, end_date or None)

    @tool
    def submit_answer(answer_text: str, answer_number: float | None, unit: str,
                      winner_ticker: str | None) -> str:
        """Submit the final answer. Call exactly once, at the end.
        answer_text: 1-4 sentences, every number cited as [TICKER p.N].
        answer_number: the single headline number (a percentage as e.g. 12.5, dollars in millions), or null.
        unit: percent | points | usd_millions | usd | other.
        winner_ticker: for 'which company' questions, the ticker of the answer; otherwise null."""
        return "ok"

    work_tools = [search_filing, read_page, calculator, stock_price]
    llm_all = LLM.bind_tools(work_tools + [submit_answer])
    llm_final = LLM.bind_tools([submit_answer], tool_choice="submit_answer")

    def agent(state: State) -> dict:
        llm = llm_final if state["tool_calls"] >= base.MAX_TOOL_CALLS else llm_all
        msg = llm.invoke(state["messages"])
        u = msg.usage_metadata or {}
        meter.tokens_in += u.get("input_tokens", 0)
        meter.tokens_out += u.get("total_tokens", 0) - u.get("input_tokens", 0)   # includes thinking
        return {"messages": [msg]}

    def count_tools(state: State) -> dict:
        """Runs before ToolNode's results land: count this turn's work calls for the cap."""
        last = state["messages"][-1]
        return {"tool_calls": state["tool_calls"] + sum(c["name"] != "submit_answer" for c in last.tool_calls)}

    def finish(state: State) -> dict:
        call = next(c for c in state["messages"][-1].tool_calls if c["name"] == "submit_answer")
        # Gemini rejects a history where a function call has no function response, so the
        # next turn of a conversation would fail without this reply.
        return {"answer": call["args"],
                "messages": [ToolMessage("submitted", tool_call_id=call["id"], name="submit_answer")]}

    def route(state: State) -> str:
        last = state["messages"][-1]
        calls = getattr(last, "tool_calls", None) or []
        if any(c["name"] == "submit_answer" for c in calls):
            return "finish"
        return "count" if calls else END

    def memory(state: State) -> dict:
        """Step 7b. Runs once per turn, before the first model call. Only in a chat: a one-shot
        question has no history to manage."""
        msgs = state["messages"]
        if checkpointer is None:
            return {"memory": None}
        before = count_tokens(msgs)
        info = {"strategy": strategy, "tokens_before": before, "tokens_after": before,
                "turns_dropped": 0, "messages_dropped": 0, "summary": None}
        out = {"memory": info}
        starts = [i for i, m in enumerate(msgs) if is_user(m)]      # the last one is this turn's question
        if strategy != "full" and before > COMPACT_AT and len(starts) > KEEP_TURNS + 1 \
                and isinstance(msgs[0], SystemMessage):
            cut = starts[-(KEEP_TURNS + 1)]                # first message of the oldest turn we keep
            old, system = msgs[1:cut], msgs[0]
            out["messages"] = [RemoveMessage(id=m.id) for m in old]
            kept = [system] + msgs[cut:]
            if strategy == "summary":
                resp = SUMMARIZER.invoke(SUMMARY_PROMPT.format(previous=state.get("summary") or "(none)",
                                                               turns=turns_as_text(old)))
                u = resp.usage_metadata or {}
                meter.tokens_in += u.get("input_tokens", 0)
                meter.tokens_out += u.get("total_tokens", 0) - u.get("input_tokens", 0)
                summary = resp.text.strip()
                # Same id as the old system message, so add_messages replaces it in place.
                new_system = SystemMessage(
                    system.content.split(SUMMARY_MARK)[0] + SUMMARY_MARK
                    + " (older messages were deleted to save tokens; these numbers and citations are still"
                      " valid and you may reuse them):\n" + summary, id=system.id)
                out["messages"].append(new_system)
                kept[0] = new_system
                out["summary"] = info["summary"] = summary
            info.update(turns_dropped=len(starts) - 1 - KEEP_TURNS, messages_dropped=len(old),
                        tokens_after=count_tokens(kept))
        info["over_limit"] = info["tokens_after"] > MAX_REQUEST_TOKENS
        return out

    def after_memory(state: State) -> str:
        return END if (state.get("memory") or {}).get("over_limit") else "agent"

    def reviewer(state: State) -> dict:
        """Step 9. A second, stronger model grades the submitted answer against the evidence.
        Its feedback goes back to the agent as a message; route_review decides whether to loop."""
        a = state["answer"] or {}
        question = next((m.content for m in reversed(state["messages"]) if is_user(m)), "")
        checks = base.check_citations(a.get("answer_text"), seen)
        raw = REVIEW_CHAIN.invoke({
            "question": question, "answer_text": a.get("answer_text"), "answer_number": a.get("answer_number"),
            "unit": a.get("unit"), "winner": a.get("winner_ticker"),
            "checks": "; ".join(checks) if checks else "every citation points at a page the agent retrieved",
            "evidence": evidence_as_text(state["messages"], state.get("summary"))})
        u = raw["raw"].usage_metadata or {}
        cost = (u.get("input_tokens", 0) * REVIEW_PRICE_IN
                + (u.get("total_tokens", 0) - u.get("input_tokens", 0)) * REVIEW_PRICE_OUT) / 1e6
        meter.extra_usd += cost
        r: Review | None = raw["parsed"]
        if r is None:      # a broken review must not block the answer
            v = {"score": None, "passed": True, "revise": False, "problems": [], "feedback": "",
                 "error": f"reviewer output did not parse: {raw.get('parsing_error')}"}
        else:
            passed = r.score >= PASS_SCORE
            v = {"score": r.score, "passed": passed, "revise": not passed and state["revisions"] < MAX_REVISIONS,
                 "problems": r.problems, "feedback": r.feedback}
        v.update(revision=state["revisions"], usd=round(cost, 5), model=REVIEW_MODEL)
        out = {"review": v}
        if v["revise"]:
            problems = "\n".join(f"- {p}" for p in r.problems) or "- (none listed)"
            out["messages"] = [HumanMessage(
                f"A reviewer checked your submitted answer and scored it {r.score}/10.\nProblems:\n{problems}\n"
                f"To fix: {r.feedback}\nCheck the evidence again (search, read a page or recalculate if "
                f"needed), then call submit_answer again with the corrected answer.", name="reviewer")]
            out["revisions"] = state["revisions"] + 1
            out["tool_calls"] = min(state["tool_calls"], base.MAX_TOOL_CALLS - REVISION_TOOL_CALLS)
        return out

    def route_review(state: State) -> str:
        return "agent" if state["review"]["revise"] else END

    g = StateGraph(State)
    g.add_node("memory", memory)
    g.add_node("agent", agent)
    g.add_node("count", count_tools)
    g.add_node("tools", ToolNode(work_tools, handle_tool_errors=True))
    g.add_node("finish", finish)
    g.add_edge(START, "memory")
    g.add_conditional_edges("memory", after_memory, ["agent", END])
    g.add_conditional_edges("agent", route, ["count", "finish", END])
    g.add_edge("count", "tools")
    g.add_edge("tools", "agent")
    if review:
        g.add_node("review", reviewer)
        g.add_edge("finish", "review")
        g.add_conditional_edges("review", route_review, ["agent", END])
    else:
        g.add_edge("finish", END)
    return g.compile(checkpointer=checkpointer)


def run_langgraph(question: str, thread_id: str | None = None, checkpointer=None, seen: set | None = None,
                  strategy: str = "summary", review: bool = False):
    """Same events as mh_agent.run_agent: start, model, tool_call, tool_result, answer, done / error,
    plus memory and preflight (chat only, step 7b) and review (step 9).

    One-shot (thread_id None): a fresh conversation every call.
    Chat (thread_id + checkpointer): LangGraph saves the state after every step under the
    thread id, so the next call on that thread starts from the conversation so far (trimmed or
    summarized by `strategy` once it gets long). `seen` carries the pages retrieved on earlier
    turns, so a citation of a page found three turns ago still checks out."""
    base.check_budget()
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    chat = thread_id is not None
    meter, t0 = base.Meter(), time.time()
    seen = seen if seen is not None else set()
    graph = build(meter, seen, checkpointer, strategy=strategy, review=review)
    # LangGraph's own step guard: ~3 steps per tool call, plus room for the revisions.
    config = {"recursion_limit": 4 * (base.MAX_TOOL_CALLS + MAX_REVISIONS * REVISION_TOOL_CALLS) + 20}
    first = True
    if chat:
        config["configurable"] = {"thread_id": thread_id}
        first = not graph.get_state(config).values.get("messages")
    yield {"type": "start", "design": "langgraph", "max_tool_calls": base.MAX_TOOL_CALLS,
           "review": review, "strategy": strategy if chat else None}
    n, pending, calls_made = 0, {}, 0
    mem, held = None, None          # this turn's memory info; a submitted answer waiting for its review
    new = [HumanMessage(question)]
    if first:
        system = base.AGENT_PROMPT.format(companies=base.company_lines()) + PRICE_RULES + (CHAT_RULES if chat else "")
        new.insert(0, SystemMessage(system))
    # Fields without a reducer are replaced by what we pass, so these reset for this turn;
    # messages has add_messages, so the new ones are appended to the saved history.
    # `summary` is not passed: it carries over from the checkpoint.
    state = {"messages": new, "tool_calls": 0, "answer": None, "revisions": 0, "review": None, "memory": None}

    def answer_event(a: dict, rev: dict | None = None) -> dict:
        ev = {"type": "answer", **{k: a.get(k) for k in ("answer_text", "answer_number", "unit", "winner_ticker")},
              "flags": base.check_citations(a.get("answer_text"), seen)}
        if rev:
            ev["review"] = rev
            if rev.get("score") is not None and not rev["passed"]:
                ev["flags"].append(f"reviewer still scores it {rev['score']}/10 after {rev['revision']} revisions")
        return ev

    try:
        for update in graph.stream(state, stream_mode="updates", config=config):
            for node, delta in update.items():
                if node == "memory":
                    mem = delta.get("memory")
                    if mem:
                        yield {"type": "memory", **mem}
                        if mem.get("over_limit"):
                            yield {"type": "answer", "answer_text": f"This conversation is too long to continue "
                                   f"({mem['tokens_after']:,} tokens; the limit is {MAX_REQUEST_TOKENS:,}). "
                                   "Start a new conversation.", "answer_number": None, "unit": "other",
                                   "winner_ticker": None, "flags": ["refused before sending: over the token limit"]}
                elif node == "review":
                    rev = delta["review"]
                    yield {"type": "review", **rev, "draft_text": (held or {}).get("answer_text"),
                           "draft_number": (held or {}).get("answer_number")}
                    if not rev["revise"] and held:
                        yield answer_event(held, rev)
                        held = None
                elif node == "agent":
                    msg: AIMessage = delta["messages"][-1]
                    if mem and "billed" not in mem:     # first model call of the turn: count vs bill
                        mem["billed"] = (msg.usage_metadata or {}).get("input_tokens", 0)
                        yield {"type": "preflight", "counted": mem["tokens_after"], "billed": mem["billed"]}
                    text = msg.text if isinstance(msg.text, str) else ""
                    if text.strip():
                        yield {"type": "model", "text": text.strip()}
                    for c in msg.tool_calls:
                        if c["name"] == "submit_answer":
                            continue
                        n += 1
                        pending[c["id"]] = (n, c["name"], time.time())
                        yield {"type": "tool_call", "n": n, "tool": c["name"], "args": c["args"]}
                    if not msg.tool_calls:      # in a chat, a plain reply is allowed (a clarifying question)
                        yield {"type": "answer", "answer_text": text or "(no answer)", "answer_number": None,
                               "unit": "other", "winner_ticker": None,
                               "flags": [] if chat else ["model did not call submit_answer"]}
                elif node == "tools":
                    for tm in delta["messages"]:
                        tm: ToolMessage
                        num, name, ts = pending.pop(tm.tool_call_id, (0, tm.name, time.time()))
                        ev = {"type": "tool_result", "n": num, "tool": name, "seconds": round(time.time() - ts, 2)}
                        if tm.status == "error":
                            ev["error"] = str(tm.content)[:300]
                        elif name == "calculator":
                            ev["result"] = float(tm.content)
                        elif name == "stock_price":
                            ev["result"] = json.loads(tm.content) if isinstance(tm.content, str) else tm.content
                        else:
                            items = tm.content
                            if isinstance(items, str) and items.startswith("["):
                                try:                     # ToolNode sends a list back as JSON text
                                    items = json.loads(items)
                                except ValueError:
                                    items = [items]
                            items = items if isinstance(items, list) else [items]
                            ev["result"] = [{"page": int(str(s).split(" p.")[1].split("]")[0]), "text": str(s)[:400]}
                                            for s in items if " p." in str(s)]
                        calls_made += 1
                        yield ev
                elif node == "finish":
                    if review:
                        held = delta["answer"]       # shown after the reviewer passes it (or gives up)
                    else:
                        yield answer_event(delta["answer"])
            if base.spent_today() + meter.usd >= base.DAILY_CAP_USD:
                raise base.OverBudget("daily cap reached mid-question")
    except Exception as e:  # noqa: BLE001
        if held:             # the reviewer failed; the user still gets the unreviewed answer
            ev = answer_event(held)
            ev["flags"].append("not reviewed (reviewer error)")
            yield ev
        yield {"type": "error", "error": f"{type(e).__name__}: {e}"}
    finally:
        base.record_spend(meter.usd)
        if chat:     # cut off after a tool call but before its result? Gemini would reject the thread
            try:
                msgs = graph.get_state(config).values.get("messages", [])
                if msgs and isinstance(msgs[-1], AIMessage) and msgs[-1].tool_calls:
                    graph.update_state(config, {"messages": [
                        ToolMessage("cancelled", tool_call_id=c["id"], name=c["name"]) for c in msgs[-1].tool_calls]})
            except Exception:  # noqa: BLE001
                pass
    yield {"type": "done", "tool_calls": calls_made, "seconds": round(time.time() - t0, 1), **meter.summary()}


if __name__ == "__main__":
    import sys
    for ev in run_langgraph(sys.argv[1]):
        print(json.dumps(ev, default=str)[:300])
