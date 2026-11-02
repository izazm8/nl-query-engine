"""Module 7, part 2: the compiler (the translator).

Turns a VALIDATED StructuredQuery into an Elasticsearch search body.
Pure Python, no LLM. The account filter is always added here, from the
caller's session, never from the LLM.

Run from the project root:
    python -m engine.compiler --show q049     # compile a golden answer and print the ES body
    python -m engine.compiler --check         # compile every golden answer, run it on ES, and
                                              # compare with a pure-Python filter over assets.jsonl
"""
import argparse
import json
import re

from engine.dates import resolve, today_in
from engine.registry import REGISTRY
from engine.validator import validate


class InvalidQuery(ValueError):
    def __init__(self, issues):
        self.issues = issues
        super().__init__("; ".join(i.message for i in issues))


def _value(v, t, today):
    """Convert one structured value into what Elasticsearch expects."""
    if t == "date":
        return resolve(v, today).isoformat()
    return v


def _clause(f, t, today):
    """One structured filter -> one ES clause (positive form; neq is placed in must_not)."""
    if f.op in ("eq", "neq"):
        if isinstance(f.value, list):
            return {"terms": {f.field: [_value(v, t, today) for v in f.value]}}
        return {"term": {f.field: _value(f.value, t, today)}}
    if f.op == "in":
        return {"terms": {f.field: [_value(v, t, today) for v in f.value]}}
    if f.op == "between":
        lo, hi = (_value(v, t, today) for v in f.value)
        return {"range": {f.field: {"gte": lo, "lte": hi}}}          # both ends included
    return {"range": {f.field: {f.op: _value(f.value, t, today)}}}   # lt, lte, gt, gte


def _sort(q, fields):
    """Text -> best match first. Date filter -> earliest (most overdue) first. Else by name."""
    if q.text:
        return ["_score", {"id": "asc"}]
    for f in q.filters:
        if fields[f.field]["type"] == "date":
            return [{f.field: {"order": "asc"}}, {"id": "asc"}]
    return [{"name.raw": {"order": "asc"}}, {"id": "asc"}]


def compile_query(q, account_id, today=None, size=20) -> dict:
    """Validate, then build the ES search body. Raises InvalidQuery if not allowed."""
    if q.route != "filter":
        raise ValueError(f"only 'filter' routes are compiled (got {q.route!r})")
    issues = validate(q)
    if issues:
        raise InvalidQuery(issues)
    if account_id is None or str(account_id).strip() == "":
        raise ValueError("account_id is required")          # never run an unscoped query

    today = today or today_in()
    spec = REGISTRY[q.entity]
    fields = spec["fields"]

    # 1. Account scope first, always, from the caller (not the LLM)
    filt = [{"term": {"account_id": str(account_id)}}]
    must, must_not = [], []

    # 2. Structured filters: yes/no checks, no scoring, cacheable
    for f in q.filters:
        clause = _clause(f, fields[f.field]["type"], today)
        (must_not if f.op == "neq" else filt).append(clause)

    # 3. Leftover text: every word must appear, possibly spread across fields
    #    (cross_fields), e.g. "red" in description + "lehenga" in name
    if q.text and q.text.strip():
        must.append({"multi_match": {"query": q.text, "fields": spec["text_fields"],
                                     "type": "cross_fields", "operator": "and"}})

    bool_q = {"filter": filt}
    if must:
        bool_q["must"] = must
    if must_not:
        bool_q["must_not"] = must_not

    return {"query": {"bool": bool_q}, "sort": _sort(q, fields), "size": size,
            "track_total_hits": True}


# ---------------------------------------------------------------------------
# Cross-check: Elasticsearch vs a pure-Python filter over assets.jsonl
# ---------------------------------------------------------------------------
_TOKEN = re.compile(r"\w+")


def _tokens(s):
    return set(_TOKEN.findall((s or "").lower()))


def python_matches(asset, q, account_id, today) -> bool:
    """Reference implementation: the same meaning as the ES query, written plainly."""
    if str(asset["account_id"]) != str(account_id):
        return False
    fields = REGISTRY[q.entity]["fields"]
    for f in q.filters:
        t = fields[f.field]["type"]
        have = asset.get(f.field)
        conv = (lambda v: resolve(v, today).isoformat()) if t == "date" else (lambda v: v)
        if f.op == "eq":
            ok = have == conv(f.value)
        elif f.op == "neq":
            ok = have != conv(f.value)                     # missing field counts as "not equal"
        elif f.op == "in":
            ok = have in [conv(v) for v in f.value]
        elif have is None:
            ok = False                                     # ranges never match a missing field
        elif f.op == "between":
            lo, hi = (conv(v) for v in f.value)
            ok = lo <= have <= hi
        else:
            target = conv(f.value)
            ok = {"lt": have < target, "lte": have <= target,
                  "gt": have > target, "gte": have >= target}[f.op]
        if not ok:
            return False
    if q.text and q.text.strip():
        words = _tokens(" ".join(str(asset.get(k, "")) for k in ("name", "model", "description")))
        if not _tokens(q.text) <= words:
            return False
    return True


def run_ids(es, index, body):
    body = dict(body, size=10_000, _source=False)
    return {int(h["_id"]) for h in es.search(index=index, **body)["hits"]["hits"]}


def check_against_data():
    import yaml
    from engine.index import DATA, INDEX, get_es
    from engine.registry import ROOT, build_query_model, load_values_from_data

    load_values_from_data()
    AssetQuery = build_query_model("asset")
    assets = [json.loads(line) for line in DATA.open()]
    cases = yaml.safe_load((ROOT / "evals" / "golden.yaml").open())
    es, today = get_es(), today_in()

    ok = bad = 0
    for c in cases:
        if c["expect"]["route"] != "filter":
            continue
        q = AssetQuery.model_validate(c["expect"])
        for account in (1, 2):
            es_ids = run_ids(es, INDEX, compile_query(q, account, today))
            py_ids = {a["id"] for a in assets if python_matches(a, q, account, today)}
            if es_ids == py_ids:
                ok += 1
            else:
                bad += 1
                print(f"DIFF {c['id']} {c['q']!r} account {account}: ES {len(es_ids)} vs Python {len(py_ids)}"
                      f" | only ES {sorted(es_ids - py_ids)[:5]} | only Python {sorted(py_ids - es_ids)[:5]}")
        if c["id"] in ("q001", "q043", "q046", "q049", "q069"):
            print(f"  {c['id']} {c['q']!r}: account 1 -> {len(py_ids)} assets")
    print(f"\n{ok} matched, {bad} differed (each filter case checked for both accounts)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", metavar="GOLDEN_ID", help="print the ES body for a golden answer")
    ap.add_argument("--check", action="store_true", help="compare ES with Python over assets.jsonl")
    ap.add_argument("--account", default="1")
    args = ap.parse_args()

    if args.check:
        check_against_data()
    elif args.show:
        import yaml
        from engine.registry import ROOT, build_query_model, load_values_from_data
        load_values_from_data()
        case = next(c for c in yaml.safe_load((ROOT / "evals" / "golden.yaml").open())
                    if c["id"] == args.show)
        q = build_query_model("asset").model_validate(case["expect"])
        print(f"{case['q']!r}  (account {args.account}, today {today_in()})\n")
        print(json.dumps(compile_query(q, args.account), indent=2))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
