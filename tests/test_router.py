"""Module 8 tests: router branches + hybrid search. No LLM, no real Elasticsearch.

A FakeES records every request so we can prove the most important property:
EVERY request (filter, keyword AND vector) is scoped to the caller's account.
"""
from datetime import date

import pytest

import engine.search as search
from engine.llm_parser import ParseResult
from engine.registry import build_query_model, load_values_from_data
from engine.router import answer, describe
from engine.search import rrf

load_values_from_data()
AssetQuery = build_query_model("asset")
TODAY = date(2026, 11, 2)


def hit(i, **src):
    return {"_id": str(i), "_source": {"id": i, "name": f"Asset {i}", **src}}


class FakeES:
    """Returns canned hits per request type and remembers every request."""
    def __init__(self, filter_hits=(), keyword_hits=(), knn_hits=(), knn_error=None):
        self.requests = []
        self.filter_hits, self.keyword_hits, self.knn_hits = list(filter_hits), list(keyword_hits), list(knn_hits)
        self.knn_error = knn_error

    def search(self, index, **body):
        self.requests.append(body)
        if "knn" in body:
            if self.knn_error:
                raise self.knn_error
            hits = self.knn_hits
        elif "should" in body["query"]["bool"]:
            hits = self.keyword_hits
        else:
            hits = self.filter_hits
        return {"hits": {"total": {"value": len(hits)}, "hits": hits}}


def scoped_to(req, account):
    """True if this request can only see `account`'s documents."""
    if "knn" in req:
        first = req["knn"]["filter"]["bool"]["filter"][0]
    else:
        first = req["query"]["bool"]["filter"][0]
    return first == {"term": {"account_id": str(account)}}


def parser_returning(expect, warnings=()):
    def _parse(question, today=None):
        q = AssetQuery.model_validate({"entity": "asset", "filters": [], **expect})
        return ParseResult(query=q, latency_ms=5, input_tokens=100, output_tokens=10, warnings=list(warnings))
    return _parse


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch):
    monkeypatch.setattr(search, "embed", lambda text: (0.1,) * 8)


def ask(question, expect, es, account="1", **kw):
    return answer(question, account, es=es, index="test", today=TODAY,
                  parser=parser_returning(expect, **kw))


# ---------- filter route ----------
def test_filter_route_runs_compiled_query():
    es = FakeES(filter_hits=[hit(1, state="in_maintenance"), hit(2, state="in_maintenance")])
    a = ask("overdue maintenance", {"route": "filter", "filters": [
        {"field": "state", "op": "eq", "value": "in_maintenance"},
        {"field": "maintenance_due_date", "op": "lt", "value": "@today"}]}, es)
    assert (a.kind, a.route, a.total) == ("results", "filter", 2)
    assert a.interpretation == ["State: In maintenance", "Maintenance due date: before today"]
    assert len(es.requests) == 1 and scoped_to(es.requests[0], "1")


def test_no_exact_text_match_falls_back_to_closest_within_filters():
    es = FakeES(filter_hits=[], keyword_hits=[hit(5)], knn_hits=[hit(6), hit(5)])
    a = ask("red lehengas size M", {"route": "filter", "text": "red lehengas size M",
                                     "filters": [{"field": "group", "op": "eq", "value": "Clothing"}]}, es)
    assert a.route == "filter+closest"
    assert [i["id"] for i in a.items] == [5, 6]          # 5 is in both lists, so it ranks first
    assert any("closest" in n for n in a.notes)
    # all 3 requests scoped, and the fallback kept the Clothing filter
    assert all(scoped_to(r, "1") for r in es.requests)
    assert {"term": {"group": "Clothing"}} in es.requests[2]["knn"]["filter"]["bool"]["filter"]


# ---------- other routes ----------
def test_clarify_asks_and_never_searches():
    es = FakeES()
    a = ask("overdue items", {"route": "clarify", "clarify_question": "Checkouts or maintenance?"}, es)
    assert (a.kind, a.message) == ("clarify", "Checkouts or maintenance?")
    assert es.requests == []


def test_invalid_value_shows_message_and_never_searches():
    es = FakeES()
    a = ask("assets in Peshawar", {"route": "filter",
                                  "filters": [{"field": "location", "op": "eq", "value": "Peshawar"}]}, es)
    assert a.kind == "invalid" and "No location named 'Peshawar'" in a.message
    assert es.requests == []


def test_search_route_uses_keyword_and_vector_both_scoped():
    es = FakeES(keyword_hits=[hit(1), hit(2)], knn_hits=[hit(2), hit(3)])
    a = ask("MacBook Pro 14", {"route": "search"}, es, account="2")
    assert a.route == "search" and [i["id"] for i in a.items] == [2, 1, 3]
    assert len(es.requests) == 2 and all(scoped_to(r, "2") for r in es.requests)


def test_parser_failure_falls_back_to_search():
    def broken(question, today=None):
        raise TimeoutError("LLM slow")
    es = FakeES(keyword_hits=[hit(1)], knn_hits=[hit(1)])
    a = answer("MacBook", "1", es=es, index="test", today=TODAY, parser=broken)
    assert a.route == "search (fallback)" and a.total == 1
    assert any("couldn't interpret" in n for n in a.notes)
    assert all(scoped_to(r, "1") for r in es.requests)


def test_vector_failure_keeps_keyword_results():
    es = FakeES(keyword_hits=[hit(1)], knn_error=RuntimeError("no text_vec"))
    a = ask("MacBook", {"route": "search"}, es)
    assert a.total == 1 and any("vector search unavailable" in n for n in a.notes)


def test_parser_warnings_are_shown():
    es = FakeES(filter_hits=[hit(1)])
    a = ask("ICU ward", {"route": "filter", "text": "ICU ward",
                        "filters": [{"field": "group", "op": "eq", "value": "Medical Equipment"}]},
            es, warnings=["dropped invented filter location eq 'Islamabad'"])
    assert "dropped invented filter location eq 'Islamabad'" in a.notes


# ---------- helpers ----------
def test_rrf_rewards_items_in_both_lists():
    assert [i for i, _ in rrf(["a", "b", "c"], ["c", "a"])] == ["a", "c", "b"]


def test_describe_reads_like_english():
    q = AssetQuery.model_validate({"route": "filter", "entity": "asset", "text": "zardozi", "filters": [
        {"field": "location", "op": "in", "value": ["Karachi", "Lahore"]},
        {"field": "state", "op": "neq", "value": "checked_out"},
        {"field": "cost", "op": "gt", "value": 1500},
        {"field": "checkout_due_date", "op": "between", "value": ["@today", "@today+7d"]}]})
    assert describe(q, TODAY) == [
        "Location: Karachi or Lahore", "State: not Checked out", "Cost: over 1,500",
        "Checkout due date: today to 09 Nov 2026", "Matching: 'zardozi'"]
