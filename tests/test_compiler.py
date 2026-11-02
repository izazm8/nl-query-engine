"""Module 7 unit tests: validator + compiler. No LLM, no Elasticsearch needed.

Run from the project root:
    pytest -q
"""
from datetime import date

import pytest

from engine.compiler import InvalidQuery, compile_query
from engine.registry import build_query_model, load_values_from_data
from engine.validator import validate

load_values_from_data()
AssetQuery = build_query_model("asset")
TODAY = date(2026, 11, 2)            # a Monday; fixed so the tests never depend on the real date


def q(*filters, text=None, route="filter"):
    return AssetQuery.model_validate({
        "route": route, "entity": "asset", "text": text,
        "filters": [{"field": f, "op": o, "value": v} for f, o, v in filters]})


def body(query, account="1"):
    return compile_query(query, account, TODAY)


def filters_of(b):
    return b["query"]["bool"]["filter"]


# ---------- operators ----------
def test_eq_becomes_term():
    assert {"term": {"state": "in_maintenance"}} in filters_of(body(q(("state", "eq", "in_maintenance"))))


def test_in_becomes_terms():
    b = body(q(("location", "in", ["Karachi", "Islamabad"])))
    assert {"terms": {"location": ["Karachi", "Islamabad"]}} in filters_of(b)


def test_neq_goes_to_must_not():
    b = body(q(("state", "neq", "retired")))
    assert b["query"]["bool"]["must_not"] == [{"term": {"state": "retired"}}]
    assert {"term": {"state": "retired"}} not in filters_of(b)


def test_number_range():
    assert {"range": {"cost": {"gt": 10000}}} in filters_of(body(q(("cost", "gt", 10000))))


# ---------- dates ----------
@pytest.mark.parametrize("token,expected", [
    ("@today", "2026-11-02"),
    ("@today-7d", "2026-10-26"),
    ("@today+1d", "2026-11-03"),
    ("2024-01-01", "2024-01-01"),
])
def test_date_tokens_resolve(token, expected):
    b = body(q(("purchase_date", "lt", token)))
    assert {"range": {"purchase_date": {"lt": expected}}} in filters_of(b)


def test_between_is_inclusive_and_resolves_week():
    b = body(q(("maintenance_due_date", "between", ["@start_of_week", "@end_of_week"])))
    assert {"range": {"maintenance_due_date": {"gte": "2026-11-02", "lte": "2026-11-08"}}} in filters_of(b)


def test_overdue_maintenance_full_query():
    b = body(q(("state", "eq", "in_maintenance"), ("maintenance_due_date", "lt", "@today")))
    assert b["query"]["bool"] == {"filter": [
        {"term": {"account_id": "1"}},
        {"term": {"state": "in_maintenance"}},
        {"range": {"maintenance_due_date": {"lt": "2026-11-02"}}},
    ]}
    assert b["sort"][0] == {"maintenance_due_date": {"order": "asc"}}   # most overdue first


# ---------- text ----------
def test_text_requires_all_words_across_fields():
    b = body(q(("group", "eq", "Clothing"), text="red lehenga size M"))
    mm = b["query"]["bool"]["must"][0]["multi_match"]
    assert mm["type"] == "cross_fields" and mm["operator"] == "and"
    assert b["sort"][0] == "_score"


def test_text_only_query_is_allowed():
    assert validate(q(text="ICU ward")) == []


# ---------- safety ----------
@pytest.mark.parametrize("query", [
    q(("state", "eq", "available")),
    q(("state", "neq", "retired")),
    q(("group", "eq", "Clothing"), text="lehenga"),
])
def test_account_filter_always_first(query):
    assert filters_of(body(query, account="7"))[0] == {"term": {"account_id": "7"}}


def test_missing_account_is_refused():
    with pytest.raises(ValueError):
        compile_query(q(("state", "eq", "available")), None, TODAY)


def test_account_id_cannot_be_a_filter():
    with pytest.raises(Exception):     # not in the registry, so the schema itself rejects it
        AssetQuery.model_validate({"route": "filter", "entity": "asset",
                                   "filters": [{"field": "account_id", "op": "eq", "value": "2"}]})


def test_only_filter_routes_compile():
    with pytest.raises(ValueError):
        compile_query(q(route="search"), "1", TODAY)


# ---------- validator rejects bad input (fail closed) ----------
@pytest.mark.parametrize("query,code", [
    (q(("location", "eq", "Peshawar")), "unknown_value"),
    (q(("state", "eq", "broken")), "unknown_value"),
    (q(("cost", "in", [1, 2])), "bad_op"),
    (q(("state", "lt", "available")), "bad_op"),
    (q(("purchase_date", "lt", "last tuesday")), "bad_date"),
    (q(("purchase_date", "lt", "2024-13-45")), "bad_date"),
    (q(("cost", "gt", "lots")), "bad_number"),
    (q(("purchase_date", "between", ["@today"])), "bad_arity"),
    (q(("location", "in", "Lahore")), "bad_arity"),
    (q(("purchase_date", "between", ["@today", "@today-7d"])), "bad_range"),
    (q(), "empty_query"),
])
def test_validator_rejects(query, code):
    issues = validate(query)
    assert issues and issues[0].code == code
    with pytest.raises(InvalidQuery):
        compile_query(query, "1", TODAY)


def test_unknown_value_message_is_friendly():
    msg = validate(q(("location", "eq", "Lahor")))[0].message
    assert "No location named 'Lahor'" in msg and "Did you mean Lahore?" in msg
