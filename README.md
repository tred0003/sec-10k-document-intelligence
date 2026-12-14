# SEC 10-K Document Intelligence & RAG

Pulls financial-statement numbers out of real 10-K annual reports (PDFs of 77–510 pages) with
**Document AI + Gemini**, then answers free-form questions about the filings with page-cited RAG.
Every step is scored against an answer key the pipeline never sees: the SEC's own **XBRL** data
for the same filing.

How it's measured: each part has a dumb baseline, I tuned on a dev set, and the held-out sets were
scored once with the pipeline frozen.

## Results

**Extraction** — 9 fields (revenue, net income, EPS, total assets, equity, cash, operating
income, ...) per filing, scored against XBRL.

| Set (20 companies each) | Pipeline | Keyword baseline |
|---|---|---|
| Dev (tuned on) | 98.2% | 55.2% |
| Holdout, frozen v1, scored once | 87.0% | 56.8% |
| Third set, frozen v2, scored once | **87.8%** | 62.2% |

On the third set, non-banks scored 95.8% (137/143); banks scored 7/21. Bank filings are
effectively a different document type, and the main remaining gap.

**Question answering** — 434 questions auto-labeled from XBRL facts *outside* the 9 extracted
fields; 271 of them (holdout + third companies) are the test set. Retrieval over 25,552
page-bounded chunks.

| Retrieval mode (test) | hit@5 | MRR@10 |
|---|---|---|
| BM25 (baseline) | 39.9% | 0.292 |
| Dense (text-embedding-005, BigQuery `VECTOR_SEARCH`) | 80.8% | 0.610 |
| Dense + Vertex AI Ranking API | 83.8% | 0.710 |
| Hybrid (BM25 + dense) + ranker | 84.9% | 0.706 |
| **LlamaIndex, default chunking + ranker** | **93.7%** | **0.761** |

| Answers (test, 271 questions) | Correct | Wrong | Abstained |
|---|---|---|---|
| Hand-built dense + ranker | 87.1% | 21 | 14 |
| **LlamaIndex + ranker** | **93.0%** | 10 | 7 |

"Correct" means exact or right at the printed precision ($5.8B for 5,787M). Exact alone: 83.4% and 91.5%.
The LlamaIndex build uses its own page-sized chunks, not the 25,552-chunk index above.

Why LlamaIndex won: when I loaded my own chunks into LlamaIndex (`li_ours`), it scored exactly the
same as my hand-built pipeline. So the gain came from its bigger, roughly page-sized default chunks.

Total cloud cost for the extraction and RAG work: about $10. About $0.003 per question answered.

**Multi-step questions, agents and a trained router** — 42 questions that need more than one
number (margins, year-over-year change, two-company comparisons), graded against XBRL.

| System (42 multi-step questions) | Correct | Cost / question | Median time |
|---|---|---|---|
| LangGraph agent (search, read page, calculator tools) | 39/42 | $0.0108 | 7.2 s |
| **Trained router → code / light model / agent** | **39/42** | **$0.0042** | 4.9 s |

The router sends each question to the cheapest path that can answer it. Plain Python over the
numbers `extract.py` already pulled answered 20 of the 42 for $0 (18 right; both misses were wrong
extracted numbers). It uses the system's own extraction, not the XBRL answer key, so the grading
stays honest. The code path hands a question up when it can't be sure: another year, a growth
question, a variant like gross profit or free cash flow, or a value that was never extracted. The 42
questions are also in the router's training data, so their routing is partly in-sample; the held-out
test is below. Picking the router, on 330 questions about 12 companies held out of training:

| Router | Correct route | Too cheap* | API call? |
|---|---|---|---|
| Keyword rules (baseline) | 89.1% | 8 | no |
| Logistic regression on embeddings | 97.6% | 3 | yes |
| **XGBoost on 16 hand-made features** | **98.8%** | **1** | **no, ~1 ms** |
| XGBoost on embeddings + features | 97.6% | 1 | yes |
| Gemini Flash-Lite asked to pick | 75.1% | 8 | yes |

\*Too cheap = a question that needs the agent sent to a cheaper path, the mistake that costs a
wrong answer. The training set is 476 real questions plus 930 phrased by Gemini from specs whose
route is fixed in code. The real questions are uniformly worded, so 98.8% is likely optimistic for
what people type.

**Two things measured and kept, one measured and turned off:**

- *Chat memory.* The chat agent re-sends its whole history each turn. Before each turn it now counts
  tokens (Gemini `count_tokens`, within a few hundred of the bill) and past 12,000 replaces older
  turns with a summary that keeps every number and citation. On a 6-turn script whose last turn
  refers back to turn 1: keep everything $0.129, drop old turns $0.088 (right, but re-searched
  7 times), **summarize $0.075** (right, 1 tool call).
- *Light model.* On 88 single-company facts: Flash-Lite 77 right at $0.0018, **Flash with thinking
  off 81 at $0.0032** (the router's light path), Flash with thinking 84 at $0.0049.
- *A reviewer loop, off by default.* Gemini 2.5 Pro scored each answer against the evidence and sent
  it back for revision below 8/10. On 32 questions run both ways: 31 right without it, 29 with it
  (a gap within run-to-run noise), it gave the one wrong answer 10/10, and it cost 2.8×. It reads
  the same evidence as the agent, so it shares its blind spots.

## How it works

```
10-K HTML ──headless Chrome──▶ PDF          XBRL companyfacts ──▶ answer key (scoring only)
                                │
              route.py: find statement pages for free (pypdf text layer)
                                │  first 20 filings: 112 of 3,741 pages sent on
              parse.py: Document AI Layout Parser on those pages only
                                │
              extract.py: Gemini copies the printed value, scale, page and row;
                          code converts units and runs the checks
                                │
              score.py: compare to XBRL, plus a keyword baseline
```

Gemini's job is to copy the number it sees. Anything that can be checked in code is checked in code:

- Grounding: the value has to appear on the page Gemini cited.
- Accounting: assets = liabilities + equity (within 3%), and the EPS sign matches net income.
- Columns: the value's column is re-read from the PDF text layer. Layout Parser sometimes merges two
  year columns and scrambles their order, and Gemini then reports the year it was asked for while
  copying the other one. That was the biggest single error on the holdout set, and no consistency
  check catches it, because every number on the page comes from the same wrong column.
- Scale (thousands vs millions) is read off the page.
- Noncontrolling interest is detected by line order, so totals that include it aren't taken as the
  parent company's figure.

A failed check routes the value to a review queue instead of returning it.

**RAG** (`index.py`, `rag.py`, `llamaindex_rag.py`): chunks never cross a page, so every answer
cites exactly one page. Gemini must answer with the page number and a verbatim quote; code
verifies the quote is on that page and contains the number, or the answer is flagged.

**Agents and chat** (`mh_agent.py`, `mh_langgraph.py`, `mh_chat.py`): the same multi-step agent
built twice, as a hand-written tool loop and as a LangGraph `StateGraph` with a forced final answer
and a tool-call cap, plus a one-search-per-company pipeline to compare against. The chat page
runs two designs side by side: rewrite each follow-up into a standalone question (now routed),
or an agent with a LangGraph checkpointer and the memory node above. A `stock_price` tool (Yahoo
Finance) lets the agent compare a filing with the stock's move since it was filed.

**Router** (`router_data.py`, `router.py`, `routed.py`): code path = find the companies and the
measure, look up extracted values, do the math in Python; light path = one search + one Flash call;
both hand the question up to the agent when they can't parse it, a value wasn't extracted, or the
passages don't hold the answer.

## What the checks still miss

- Wrong entity. For Citi, the router picked the "Condensed Parent Company Only" statements. Wrong
  company, but the numbers agree with each other, so no check fires.
- The concept next door. Most wrong RAG answers quote something real, just for the neighbouring
  concept: dividends declared instead of paid, or buybacks from the equity statement instead of the
  cash-flow statement. The citation check confirms the quote exists. It doesn't know it's the wrong one.
- Fixing either needs a new check and a fresh set of companies to score it on. The holdout and third
  sets are used up.

## Files

| File | Step |
|---|---|
| `corpus.py` | Download 10-Ks for 60 companies, print to PDF, build the XBRL answer key |
| `route.py` | Find the financial-statement pages with no API calls |
| `parse.py` | Document AI Layout Parser on routed pages (online, ≤6 pages per request) |
| `extract.py` | Gemini structured extraction + code checks (`--recheck` reruns checks with no model calls) |
| `score.py` | Score against XBRL and the keyword baseline |
| `questions.py` | Auto-label questions from XBRL facts; relevant pages = pages printing the number |
| `index.py` | Chunk, embed, load to BigQuery |
| `rag.py`, `rag_eval.py` | Retrieval modes, cited answers, evaluation |
| `llamaindex_rag.py` | The same Q&A rebuilt in LlamaIndex, scored on the same questions |
| `mh_questions.py`, `mh_agent.py` | 42 multi-step questions; hand-built agent and pipeline, shared tools, cost cap |
| `mh_langgraph.py` | The agent in LangGraph: memory node (token count + summary), optional reviewer node |
| `mh_chat.py`, `prices.py` | Follow-up chat (rewrite vs checkpointer memory); Yahoo Finance prices tool |
| `router_data.py`, `router.py` | Router training data; five routers compared, the winner saved to `models/router.joblib` |
| `routed.py`, `routed_eval.py` | Code / light / agent paths with hand-ups; end-to-end cost and accuracy |
| `chat_memory_eval.py`, `review_eval.py` | The memory-strategy and reviewer experiments |
| `app.py`, `web/` | Local web pages: single filing (`/`), agents vs pipeline vs routed (`/agent`), chat (`/chat`) |
| `results/` | Every score and report quoted above |
| `tests/` | Offline tests of the checks and scoring rules |

## Tests

`pytest` runs 47 offline tests of the code around the model: the column check (a whole prior-year
column that still balances), grounding, the accounting identities, scale, noncontrolling interest,
the RAG quote check, the scoring rules, company detection, and when the router's code path must
hand a question up instead of answering. They need no Google credentials and run on every push.
I checked that they bite: turning off the column check or the quote check fails them.

## Running it

Python 3.12+, a Google Cloud project with Document AI, Vertex AI and BigQuery enabled, and
`gcloud auth application-default login`.

```
pip install -r requirements.txt
set GCP_PROJECT=your-project-id          (PowerShell: $env:GCP_PROJECT="your-project-id")
python corpus.py          # downloads filings into data/ (about 1.6 GB, not in the repo)
python route.py
python parse.py
python extract.py
python score.py third     # dev | holdout | third
python questions.py
python index.py
python rag_eval.py retrieval
python rag_eval.py answers dense_rank
python llamaindex_rag.py build
python llamaindex_rag.py retrieval
python llamaindex_rag.py answers li_rank
python mh_questions.py                   # multi-step questions
python router_data.py                    # router training data (a few cents of Gemini)
python router.py                         # compare routers, save the winner
python routed_eval.py                    # routed vs agent vs Ask box (about $2; set SEC_DAILY_CAP)
python chat_memory_eval.py
uvicorn app:app --port 8080
```

`corpus.py` expects Chrome at the default Windows path; change `CHROME` at the top for other
systems. SEC requests use a generic User-Agent; set your own contact address there for heavier use.

## Tech

Python · Google Document AI (Layout Parser) · Gemini 2.5 Flash · Vertex AI text embeddings ·
Vertex AI Ranking API · BigQuery vector search · LlamaIndex · LangGraph · LangChain ·
XGBoost · scikit-learn · FastAPI · pypdf · rank-bm25

Claude Code wrote most of the code. I wrote the specs, designed the evals and checks, and reviewed the
changes. MIT licensed.
