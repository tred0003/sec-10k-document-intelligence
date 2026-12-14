"""Step 10b: train the router (code / light / agent) and pick it by measurement.

Contenders, all trained on the same rows and scored on the same held-out companies:

  rules        keyword rules written by hand (the dumb baseline: what you'd ship without ML)
  lr_emb       logistic regression on the question's embedding (Vertex text-embedding-005,
               task CLASSIFICATION, 768 numbers that capture meaning)
  xgb_feat     XGBoost on ~20 hand-made features (how many companies named, does it name one of
               the 9 extracted fields, growth / compare / ranking / stock / open-ended words...)
  xgb_both     XGBoost on embedding + features
  llm          Gemini 2.5 Flash-Lite, told the three routes and asked to pick (no training)

Split: 12 of the 60 companies are held out. Every question naming one of them is test; the
rest train. So the test asks about companies the model never saw, and it can't win by
memorizing names. The pick is made by 5-fold cross-validation on train only (folds grouped by
company), then the test is scored once.

Errors are not equal. Sending an agent question to code or light (too cheap) gets a wrong
or missing answer; sending a code question to the agent (too expensive) only costs money.
The report counts "too cheap" separately, and tries a confidence floor: below it, send the
question to the agent.

Run: python router.py           -> models/router.joblib, results/router_eval.txt/.json
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
from google.genai import types
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import mh_agent as base
import rag

HERE = Path(__file__).parent
RESULTS, MODELS = HERE / "results", HERE / "models"
ROUTES = ["code", "light", "agent"]
CHEAPNESS = {"code": 0, "light": 1, "agent": 2}
EMB_CACHE = RESULTS / "router_emb_cache.json"
LITE = "gemini-2.5-flash-lite"

# ---- hand-made features (also the vocabulary of the rules baseline) ----
FIELD_RX = r"\b(revenue|revenues|sales|top line|operating income|operating profit|net income|net profit|profit|earnings per share|eps|cash flow from operations|operating cash flow|cash from operations|total assets|total liabilities|liabilities|shareholders'? equity|stockholders'? equity|equity|cash and cash equivalents|cash)\b"
RATIO_RX = r"\b(margin|margins|return on equity|roe|return on assets|roa|liabilities[- ]to[- ]equity|debt[- ]to[- ]equity|leverage)\b"
OTHER_RX = r"\b(research and development|r&d|tax|taxes|goodwill|buyback|buybacks|repurchas\w*|capital expenditure\w*|capex|inventor\w*|depreciation|amortization|long-term debt|debt|stock-based|share-based|dividend\w*|interest expense|employees|headcount|shares outstanding|advertising|stores|locations|segment|lease\w*|receivable\w*)\b"
GROWTH_RX = r"\b(grow|grew|growth|change[ds]?|increase[ds]?|decrease[ds]?|decline[ds]?|rose|fell|year[- ]over[- ]year|yoy|prior (fiscal )?year|last year|previous year|trend\w*)\b"
COMPARE_RX = r"\b(vs\.?|versus|compare\w*|compared|higher|lower|more|less|bigger|larger|difference|which one|which company|which had|who had|beat)\b"
RANK_RX = r"\b(rank\w*|highest|lowest|top|most|least|order)\b"
STOCK_RX = r"\b(stock|share price|stock price|shares traded|market cap\w*|investors?|s&p)\b"
OPEN_RX = r"\b(why|explain|doing well|healthy|risk\w*|strategy|outlook|summar\w*|drove|drive|driven|think|should)\b"
FEATURES = ["n_tickers", "n_field", "n_ratio", "n_other", "growth", "compare", "rank", "stock", "open",
            "pct_word", "how_much", "what_was", "n_words", "has_year", "n_and", "n_commas"]


def features(q: str) -> list[float]:
    s = q.lower()
    c = lambda rx: len(re.findall(rx, s))
    return [len(base.detect_tickers(q)), c(FIELD_RX), c(RATIO_RX), c(OTHER_RX), c(GROWTH_RX), c(COMPARE_RX),
            c(RANK_RX), c(STOCK_RX), c(OPEN_RX), c(r"\b(percent\w*|%)"), c(r"\bhow (much|many)\b"),
            c(r"\bwhat (was|were|is)\b"), len(s.split()), c(r"\b20\d\d\b"), c(r"\band\b"), s.count(",")]


def rules(q: str) -> str:
    f = dict(zip(FEATURES, features(q)))
    if f["stock"] or f["growth"] or f["open"] or f["n_tickers"] >= 3 or f["rank"] and f["n_tickers"] > 2:
        return "agent"
    if f["n_other"]:
        return "light" if f["n_tickers"] <= 1 and not f["pct_word"] and not f["compare"] else "agent"
    if f["n_field"] or f["n_ratio"]:
        return "code"
    return "light" if f["n_tickers"] == 1 else "agent"


# ---- embeddings, cached by question text ----
def _key(q: str) -> str:
    return hashlib.md5(q.encode()).hexdigest()


def embed(questions: list[str]) -> np.ndarray:
    cache = json.loads(EMB_CACHE.read_text()) if EMB_CACHE.exists() else {}
    todo = [q for q in dict.fromkeys(questions) if _key(q) not in cache]
    for i in range(0, len(todo), 50):
        batch = todo[i:i + 50]
        resp = rag.genai_client().models.embed_content(
            model=rag.EMBED_MODEL, contents=batch, config=types.EmbedContentConfig(task_type="CLASSIFICATION"))
        for q, e in zip(batch, resp.embeddings):
            cache[_key(q)] = e.values
    if todo:
        EMB_CACHE.write_text(json.dumps(cache))
    return np.array([cache[_key(q)] for q in questions], dtype=np.float32)


# ---- the LLM router (no training) ----
LLM_PROMPT = """Route a question about companies' 10-K filings to the cheapest path that can answer it.

code   Every number needed is one of these, for the latest fiscal year only: revenue, operating income,
       net income, diluted EPS, operating cash flow, total assets, total liabilities, stockholders'
       equity, cash. The math is a lookup, a ratio of two of them (margins, return on equity/assets,
       liabilities-to-equity), or comparing companies on one of them.
light  One company, one fact NOT in that list (R&D, taxes, goodwill, buybacks, debt, employees...).
agent  Anything else: change from the prior year, several companies on a fact not in the list,
       ranking 3+ companies, stock prices, a ratio using a fact not in the list, open-ended questions.

Question: {q}"""
LLM_SCHEMA = {"type": "object", "properties": {"route": {"type": "string", "enum": ROUTES}}, "required": ["route"]}


def llm_route(q: str, meter: base.Meter) -> str:
    resp = rag.genai_client().models.generate_content(
        model=LITE, contents=LLM_PROMPT.format(q=q),
        config=types.GenerateContentConfig(temperature=0, response_mime_type="application/json",
                                           response_json_schema=LLM_SCHEMA,
                                           http_options=types.HttpOptions(timeout=60_000)))
    u = resp.usage_metadata
    meter.extra_usd += ((u.prompt_token_count or 0) * 0.10 + (u.candidates_token_count or 0) * 0.40) / 1e6
    return json.loads(resp.text)["route"]


# ---- models ----
def make(name: str):
    if name == "lr_emb":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced"))
    return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.08, subsample=0.9, colsample_bytree=0.8,
                         eval_metric="mlogloss", random_state=0)


def matrix(name: str, X_emb, X_feat):
    return {"lr_emb": X_emb, "xgb_feat": X_feat, "xgb_both": np.hstack([X_emb, X_feat])}[name]


def score(y_true: list[str], y_pred: list[str]) -> dict:
    n = len(y_true)
    too_cheap = sum(CHEAPNESS[p] < CHEAPNESS[t] for t, p in zip(y_true, y_pred))
    too_dear = sum(CHEAPNESS[p] > CHEAPNESS[t] for t, p in zip(y_true, y_pred))
    per = {r: {"recall": round(sum(t == p == r for t, p in zip(y_true, y_pred)) / max(1, y_true.count(r)), 3),
               "precision": round(sum(t == p == r for t, p in zip(y_true, y_pred)) / max(1, y_pred.count(r)), 3)}
           for r in ROUTES}
    return {"n": n, "accuracy": round(sum(t == p for t, p in zip(y_true, y_pred)) / n, 4),
            "too_cheap": too_cheap, "too_expensive": too_dear, "per_route": per,
            "confusion": confusion_matrix(y_true, y_pred, labels=ROUTES).tolist()}


def split(rows: list[dict], n_hold: int = 12, seed: int = 11):
    tickers = sorted(base.companies())
    hold = set(random.Random(seed).sample(tickers, n_hold))
    test = [r for r in rows if set(r["tickers"]) & hold]
    train = [r for r in rows if not set(r["tickers"]) & hold]
    return train, test, sorted(hold)


def main():
    base.check_budget()
    rows = json.loads((RESULTS / "router_data.json").read_text())
    train, test, hold = split(rows)
    qs_tr, qs_te = [r["question"] for r in train], [r["question"] for r in test]
    y_tr = np.array([ROUTES.index(r["route"]) for r in train])
    y_te = [r["route"] for r in test]
    E_tr, E_te = embed(qs_tr), embed(qs_te)
    F_tr = np.array([features(q) for q in qs_tr], dtype=np.float32)
    F_te = np.array([features(q) for q in qs_te], dtype=np.float32)
    groups = [r["tickers"][0] for r in train]

    out = {"held_out_companies": hold, "n_train": len(train), "n_test": len(test),
           "train_routes": {r: int((y_tr == i).sum()) for i, r in enumerate(ROUTES)},
           "test_routes": {r: y_te.count(r) for r in ROUTES}, "cv": {}, "test": {}}

    # 1. pick on train only: grouped 5-fold CV
    for name in ("lr_emb", "xgb_feat", "xgb_both"):
        X = matrix(name, E_tr, F_tr)
        pred = np.zeros(len(y_tr), dtype=int)
        for a, b in GroupKFold(n_splits=5).split(X, y_tr, groups):
            pred[b] = make(name).fit(X[a], y_tr[a]).predict(X[b])
        out["cv"][name] = score([ROUTES[i] for i in y_tr], [ROUTES[i] for i in pred])
    out["cv"]["rules"] = score([ROUTES[i] for i in y_tr], [rules(q) for q in qs_tr])
    best = max(("lr_emb", "xgb_feat", "xgb_both"), key=lambda n: (out["cv"][n]["accuracy"], -out["cv"][n]["too_cheap"]))
    out["picked"] = best

    # 2. score everything once on the held-out companies
    fitted = {}
    for name in ("lr_emb", "xgb_feat", "xgb_both"):
        m = make(name).fit(matrix(name, E_tr, F_tr), y_tr)
        fitted[name] = m
        t0 = time.time()
        prob = m.predict_proba(matrix(name, E_te, F_te))
        out["test"][name] = score(y_te, [ROUTES[i] for i in prob.argmax(1)])
        out["test"][name]["ms_per_question_model_only"] = round(1000 * (time.time() - t0) / len(qs_te), 3)
        if name == best:
            floors = {}
            for floor in (0.5, 0.6, 0.7, 0.8, 0.9):
                p = [ROUTES[i] if prob[k].max() >= floor else "agent" for k, i in enumerate(prob.argmax(1))]
                floors[str(floor)] = score(y_te, p)
            out["test"][name]["confidence_floor"] = floors
    out["test"]["rules"] = score(y_te, [rules(q) for q in qs_te])

    meter, lat = base.Meter(), []

    def one(q):
        t = time.time()
        try:
            r = llm_route(q, meter)
        except Exception:  # noqa: BLE001  (counted as the safe choice)
            r = "agent"
        lat.append(time.time() - t)
        return r
    with ThreadPoolExecutor(max_workers=8) as pool:      # 8 at a time; latency is still per call
        llm_pred = list(pool.map(one, qs_te))
    out["test"]["llm"] = score(y_te, llm_pred)
    out["test"]["llm"].update(usd_total=round(meter.usd, 4), ms_per_question=round(1000 * float(np.median(lat))))
    base.record_spend(meter.usd)

    # misroutes of the picked model, for reading
    prob = fitted[best].predict_proba(matrix(best, E_te, F_te))
    out["misroutes"] = [{"question": q, "true": t, "pred": ROUTES[i], "p": round(float(pr.max()), 2)}
                        for q, t, i, pr in zip(qs_te, y_te, prob.argmax(1), prob) if ROUTES[i] != t]

    # 3. the shipped model: refit on ALL rows (train + test), same settings
    E_all, F_all = np.vstack([E_tr, E_te]), np.vstack([F_tr, F_te])
    y_all = np.concatenate([y_tr, np.array([ROUTES.index(r) for r in y_te])])
    MODELS.mkdir(exist_ok=True)
    joblib.dump({"name": best, "model": make(best).fit(matrix(best, E_all, F_all), y_all),
                 "routes": ROUTES, "features": FEATURES, "embed_model": rag.EMBED_MODEL},
                MODELS / "router.joblib")

    (RESULTS / "router_eval.json").write_text(json.dumps(out, indent=1))
    (RESULTS / "router_eval.txt").write_text(report(out), encoding="utf-8")
    print(report(out))


def report(o: dict) -> str:
    L = [f"Router: {o['n_train']} train / {o['n_test']} test questions; test = every question naming one of "
         f"{len(o['held_out_companies'])} held-out companies ({', '.join(o['held_out_companies'])})",
         f"train routes {o['train_routes']}   test routes {o['test_routes']}", "",
         "Cross-validation on train (5 folds, grouped by company) - used to pick:"]
    for n, s in o["cv"].items():
        L.append(f"  {n:9} accuracy {s['accuracy']:.3f}   too cheap {s['too_cheap']:3}   too expensive {s['too_expensive']:3}")
    L += [f"picked: {o['picked']}", "", "Held-out companies (scored once):"]
    for n, s in o["test"].items():
        extra = f"   ${s['usd_total']} total, median {s['ms_per_question']} ms/question" if n == "llm" else ""
        L.append(f"  {n:9} accuracy {s['accuracy']:.3f}   too cheap {s['too_cheap']:3}   too expensive "
                 f"{s['too_expensive']:3}{extra}")
    b = o["test"][o["picked"]]
    L += ["", f"{o['picked']} per route (recall / precision): " + "; ".join(
        f"{r} {v['recall']:.2f}/{v['precision']:.2f}" for r, v in b["per_route"].items()),
        f"confusion (rows true code/light/agent, cols predicted): {b['confusion']}", "",
        "Confidence floor (below it -> agent):"]
    for f, s in b.get("confidence_floor", {}).items():
        L.append(f"  {f}: accuracy {s['accuracy']:.3f}, too cheap {s['too_cheap']}, too expensive {s['too_expensive']}")
    L += ["", f"Misroutes of {o['picked']} ({len(o['misroutes'])}):"]
    for m in o["misroutes"][:25]:
        L.append(f"  [{m['true']} -> {m['pred']} p={m['p']}] {m['question'][:130]}")
    return "\n".join(L)


if __name__ == "__main__":
    main()
