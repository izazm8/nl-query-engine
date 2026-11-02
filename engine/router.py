"""Module 8, part 2: the router. One question in, one Answer out.

    question
      -> LLM parser (Module 6)        fails?   -> hybrid search, with a note
      -> route = clarify              -> ask the user one question
      -> route = search               -> hybrid search
      -> route = filter
           -> validator (Module 7)    invalid? -> friendly message, no search
           -> compiler -> Elasticsearch
                no exact match and the question had descriptive words?
                -> closest items within the same filters (hybrid search)

Every answer carries an `interpretation` (what we understood) so users can check it.
"""
import time
from dataclasses import dataclass, field

from engine.compiler import compile_query
from engine.dates import resolve, today_in
from engine.search import SOURCE, hybrid_search
from engine.validator import validate


@dataclass
class Answer:
    question: str
    kind: str                       # results | clarify | invalid
    route: str = ""                 # filter | filter+closest | search | search (fallback)
    message: str = ""
    interpretation: list = field(default_factory=list)
    total: int = 0
    items: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    timings_ms: dict = field(default_factory=dict)
    cost_usd: float = 0.0


# ---------------------------------------------------------------------------
# Human-readable interpretation ("chips")
# ---------------------------------------------------------------------------
def _pretty(v):
    return str(v).replace("_", " ").capitalize() if isinstance(v, str) else f"{v:,.0f}"


def describe(q, today=None) -> list[str]:
    today = today or today_in()
    out = []
    for f in q.filters:
        label = f.field.replace("_", " ").capitalize()
        is_date = f.field.endswith("_date")

        def show(v):
            if is_date:
                d = resolve(v, today)
                return "today" if d == today else f"{d:%d %b %Y}"
            return _pretty(v)

        if f.op == "eq":
            out.append(f"{label}: {show(f.value)}")
        elif f.op == "neq":
            out.append(f"{label}: not {show(f.value)}")
        elif f.op == "in":
            out.append(f"{label}: {' or '.join(show(v) for v in f.value)}")
        elif f.op == "between":
            a, b = (show(v) for v in f.value)
            out.append(f"{label}: {a}" if a == b else f"{label}: {a} to {b}")
        else:
            word = {"lt": "before", "lte": "on or before", "gt": "after", "gte": "on or after"} if is_date \
                else {"lt": "under", "lte": "at most", "gt": "over", "gte": "at least"}
            out.append(f"{label}: {word[f.op]} {show(f.value)}")
    if q.text:
        out.append(f"Matching: {q.text!r}")
    return out


# ---------------------------------------------------------------------------
# The router
# ---------------------------------------------------------------------------
def answer(question, account_id, es=None, index=None, today=None, size=10, parser=None) -> Answer:
    from engine.index import INDEX, get_es
    es = es or get_es()
    index = index or INDEX
    today = today or today_in()
    if parser is None:
        from engine.llm_parser import parse as parser

    a = Answer(question=question, kind="results")

    # 1. Understand the question (LLM). If that fails, still help the user.
    t = time.perf_counter()
    try:
        pr = parser(question, today)
    except Exception as e:
        a.timings_ms["parse"] = (time.perf_counter() - t) * 1000
        a.notes.append(f"couldn't interpret the question ({type(e).__name__}); showing search results")
        return _search(a, es, index, question, account_id, size, route="search (fallback)")
    a.timings_ms["parse"] = pr.latency_ms
    a.cost_usd = pr.cost_usd
    a.notes += pr.warnings
    q = pr.query

    # 2. Ambiguous -> ask, don't guess
    if q.route == "clarify":
        a.kind, a.route = "clarify", "clarify"
        a.message = q.clarify_question or "Could you be more specific?"
        return a

    # 3. Lookup -> hybrid search
    if q.route == "search":
        return _search(a, es, index, question, account_id, size, route="search")

    # 4. Filter -> validate first (fail closed, never search with a bad query)
    a.route = "filter"
    a.interpretation = describe(q, today)
    issues = validate(q)
    if issues:
        a.kind = "invalid"
        a.message = " ".join(i.message for i in issues)
        return a

    body = compile_query(q, account_id, today, size=size)
    t = time.perf_counter()
    res = es.search(index=index, _source=SOURCE, **body)
    a.timings_ms["search"] = (time.perf_counter() - t) * 1000
    a.total = res["hits"]["total"]["value"]
    a.items = [h["_source"] for h in res["hits"]["hits"]]

    # 5. Descriptive words matched nothing exactly -> closest items, same filters
    if a.total == 0 and q.text:
        bool_q = body["query"]["bool"]
        filters = bool_q["filter"][1:]                 # [0] is the account filter; search adds its own
        t = time.perf_counter()
        sr = hybrid_search(es, index, q.text, account_id, size=size,
                           filters=filters, must_not=bool_q.get("must_not", ()))
        a.timings_ms["search"] += (time.perf_counter() - t) * 1000
        a.route = "filter+closest"
        a.items, a.total = sr.items, len(sr.items)
        a.notes.append(f"no exact match for {q.text!r}; showing the closest items")
        a.notes += sr.notes
    return a


def _search(a, es, index, question, account_id, size, route):
    t = time.perf_counter()
    sr = hybrid_search(es, index, question, account_id, size=size)
    a.timings_ms["search"] = (time.perf_counter() - t) * 1000
    a.route = route
    a.items, a.total = sr.items, len(sr.items)
    a.notes += sr.notes
    return a
