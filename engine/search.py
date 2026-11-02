"""Module 8, part 1: hybrid search (keyword + vector, merged with RRF).

Used for lookups ("MacBook Pro 14", "AB12-3456") and as the fallback when a
filter query with descriptive words finds no exact match.

Every request is scoped to the caller's account, including the kNN request:
the account filter goes INSIDE knn.filter, so other accounts' vectors can
never take the top-k slots.
"""
import re
from dataclasses import dataclass, field
from functools import lru_cache

from engine.index import EMBED_MODEL
from engine.registry import REGISTRY

SOURCE = ["id", "name", "group", "state", "location", "manufacturer", "serial",
          "checked_out_to", "checkout_due_date", "maintenance_due_date"]


@lru_cache(maxsize=1000)
def embed(text: str) -> tuple:
    """Embed one question (cached, so repeats cost nothing)."""
    from openai import OpenAI
    resp = OpenAI().embeddings.create(model=EMBED_MODEL, input=[text])
    return tuple(resp.data[0].embedding)


def _scope(account_id, filters=(), must_not=()):
    """Account filter first, then any extra filters. Used by both searches."""
    b = {"filter": [{"term": {"account_id": str(account_id)}}, *filters]}
    if must_not:
        b["must_not"] = list(must_not)
    return b


def keyword_search(es, index, question, account_id, size=50, filters=(), must_not=()):
    """BM25: ANY word can match (looser than the compiler's all-words rule), plus exact serials."""
    tokens = [t.upper() for t in re.findall(r"[A-Za-z0-9-]+", question)]
    bool_q = _scope(account_id, filters, must_not)
    bool_q["should"] = [
        {"multi_match": {"query": question, "fields": REGISTRY["asset"]["text_fields"]}},
        {"terms": {"serial": tokens, "boost": 10}},       # "AB12-3456" -> exact serial hit
    ]
    bool_q["minimum_should_match"] = 1
    res = es.search(index=index, query={"bool": bool_q}, size=size, _source=SOURCE)
    return res["hits"]["hits"]


def vector_search(es, index, vector, account_id, k=50, filters=(), must_not=()):
    """kNN on the text_vec field: finds items with similar MEANING, not just similar words."""
    knn = {"field": "text_vec", "query_vector": list(vector), "k": k,
           "num_candidates": max(100, k * 4),
           "filter": {"bool": _scope(account_id, filters, must_not)}}
    res = es.search(index=index, knn=knn, size=k, _source=SOURCE)
    return res["hits"]["hits"]


def rrf(*ranked_id_lists, k=60):
    """Reciprocal rank fusion: reward items that rank high in either list."""
    scores = {}
    for ids in ranked_id_lists:
        for rank, doc_id in enumerate(ids):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


@dataclass
class SearchResult:
    items: list
    notes: list = field(default_factory=list)


def hybrid_search(es, index, question, account_id, size=10, filters=(), must_not=()) -> SearchResult:
    notes, docs = [], {}

    kw_hits = keyword_search(es, index, question, account_id, filters=filters, must_not=must_not)
    for h in kw_hits:
        docs[h["_id"]] = h["_source"]
    lists = [[h["_id"] for h in kw_hits]]

    try:
        vec_hits = vector_search(es, index, embed(question), account_id, filters=filters, must_not=must_not)
        for h in vec_hits:
            docs.setdefault(h["_id"], h["_source"])
        lists.append([h["_id"] for h in vec_hits])
    except Exception as e:                 # no embeddings indexed, no API key, network...
        notes.append(f"vector search unavailable ({type(e).__name__}); keyword results only")

    ranked = rrf(*lists)[:size]
    return SearchResult(items=[docs[i] for i, _ in ranked], notes=notes)
