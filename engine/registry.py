"""Module 4: the schema registry, the single source of truth for queryable fields.

Everything else is generated from REGISTRY:
  - the Pydantic model the LLM must fill   -> build_query_model()
  - the field list shown in the LLM prompt  -> field_docs()
  - the whitelist checks                    -> static_check()  (reused by validator.py)
  - the allowed values for keyword fields   -> load_values_from_data() / load_values_from_es()

Run from the project root:
    python -m engine.registry            # print fields + JSON schema, check golden.yaml
    python -m engine.registry --schema   # also print the full JSON schema
"""
import json
import re
import sys
from pathlib import Path
from typing import Literal, Optional, Union

from pydantic import BaseModel, Field, ValidationError, create_model

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# 1. The registry
# ---------------------------------------------------------------------------
STATES = ["available", "checked_out", "in_maintenance", "retired", "lost"]
GROUPS = [
    "Laptops", "Monitors", "Phones", "Tablets", "Networking", "Servers", "Printers",
    "Projectors", "Cameras", "Audio", "Heavy Equipment", "Forklifts", "Vehicles",
    "Generators", "Tools", "Clothing", "Furniture", "Medical Equipment", "Event Equipment",
]

REGISTRY = {
    "asset": {
        "index": "nlq_assets",
        # text fields for the free-text part of a query (^N = boost)
        "text_fields": ["name^3", "model^2", "description"],
        "fields": {
            "state": {
                "type": "enum", "values": STATES,
                "help": "available = free to use or book; checked_out = currently with a person; "
                        "in_maintenance = under repair or servicing; retired = no longer in use; "
                        "lost = missing",
            },
            "group": {
                "type": "enum", "values": GROUPS,
                "help": "asset category. Lehengas, sherwanis, sarees, gharara, waistcoats = Clothing; "
                        "bulldozers, excavators, backhoes, loaders = Heavy Equipment; "
                        "tents, tables, stage lights = Event Equipment; drills, saws, grinders = Tools; "
                        "patient monitors, ultrasound, wheelchairs, defibrillators and anything in a "
                        "hospital ward (ICU, emergency, cardiology) = Medical Equipment",
            },
            "location": {
                "type": "keyword", "values": None,   # filled from data or ES at startup
                "help": "city where the asset is kept",
            },
            "manufacturer": {
                "type": "keyword", "values": None,
                "help": "brand, e.g. Dell, Toyota, Caterpillar",
            },
            "checkout_due_date": {
                "type": "date",
                "help": "date a checked-out asset must be returned; past = overdue for return",
            },
            "maintenance_due_date": {
                "type": "date",
                "help": "date maintenance should finish; past = overdue from maintenance",
            },
            "purchase_date": {"type": "date", "help": "date the asset was bought"},
            "cost": {"type": "number", "help": "purchase cost in USD"},
        },
    },
}

# Which operators each field type allows
OPS = {
    "enum":    ["eq", "neq", "in"],
    "keyword": ["eq", "neq", "in"],
    "date":    ["lt", "lte", "gt", "gte", "between"],
    "number":  ["lt", "lte", "gt", "gte", "eq", "between"],
}
ALL_OPS = ("eq", "neq", "in", "lt", "lte", "gt", "gte", "between")

# Relative date tokens the LLM may use (engine/dates.py resolves them)
NAMED_DATE_TOKENS = [
    "@today", "@start_of_week", "@end_of_week", "@start_of_month", "@end_of_month",
    "@start_of_last_year", "@end_of_last_year",
]
DATE_TOKEN_RE = re.compile(r"^@today[+-]\d+d$")      # @today+7d, @today-180d
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")      # 2024-01-01


def is_date_value(v) -> bool:
    return isinstance(v, str) and (v in NAMED_DATE_TOKENS or bool(DATE_TOKEN_RE.match(v))
                                   or bool(ISO_DATE_RE.match(v)))


# ---------------------------------------------------------------------------
# 2. Allowed values for open-ended keyword fields
# ---------------------------------------------------------------------------
def load_values_from_data(path: Path = ROOT / "data" / "assets.jsonl", entity: str = "asset"):
    """Fill keyword values from the generated data file (no ES needed)."""
    fields = REGISTRY[entity]["fields"]
    keyword_fields = [f for f, spec in fields.items() if spec["type"] == "keyword"]
    seen = {f: set() for f in keyword_fields}
    with path.open() as fh:
        for line in fh:
            row = json.loads(line)
            for f in keyword_fields:
                if row.get(f):
                    seen[f].add(row[f])
    for f in keyword_fields:
        fields[f]["values"] = sorted(seen[f])


def load_values_from_es(es, entity: str = "asset", size: int = 500):
    """Same thing from Elasticsearch, the way production will do it."""
    spec = REGISTRY[entity]
    for f, fspec in spec["fields"].items():
        if fspec["type"] != "keyword":
            continue
        res = es.search(index=spec["index"], size=0,
                        aggs={"v": {"terms": {"field": f, "size": size}}})
        fspec["values"] = sorted(b["key"] for b in res["aggregations"]["v"]["buckets"])


# ---------------------------------------------------------------------------
# 3. Pydantic models
# ---------------------------------------------------------------------------
Value = Union[str, float, list[Union[str, float]]]


class Filter(BaseModel):
    field: str
    op: Literal[ALL_OPS]
    value: Value


class StructuredQuery(BaseModel):
    route: Literal["filter", "search", "clarify"]
    entity: Optional[Literal["asset"]] = None
    filters: list[Filter] = Field(default_factory=list)
    text: Optional[str] = Field(None, description="leftover words for text search, e.g. 'zardozi lehenga'")
    clarify_question: Optional[str] = None


def build_query_model(entity: str = "asset"):
    """A stricter model for one entity: `field` may only be one of its registry fields."""
    field_names = tuple(REGISTRY[entity]["fields"].keys())
    EntityFilter = create_model(
        f"{entity.title()}Filter",
        __base__=Filter,
        field=(Literal[field_names], ...),
    )
    return create_model(
        f"{entity.title()}Query",
        __base__=StructuredQuery,
        filters=(list[EntityFilter], Field(default_factory=list)),
    )


# ---------------------------------------------------------------------------
# 4. Field docs for the LLM prompt (used in Module 6)
# ---------------------------------------------------------------------------
def field_docs(entity: str = "asset") -> str:
    lines = []
    for name, spec in REGISTRY[entity]["fields"].items():
        line = f"- {name} ({spec['type']}; ops: {', '.join(OPS[spec['type']])})"
        if spec.get("values"):
            line += f"; values: {', '.join(map(str, spec['values']))}"
        if spec.get("help"):
            line += f". {spec['help']}"
        lines.append(line)
    lines.append("Date values: " + ", ".join(NAMED_DATE_TOKENS)
                 + ", @today+Nd, @today-Nd, or an ISO date like 2024-01-01")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 5. Whitelist checks (the validator in Module 7 builds on this)
# ---------------------------------------------------------------------------
def static_check(q: StructuredQuery) -> list[str]:
    """Return a list of problems; empty list = the query only uses allowed things."""
    problems = []
    if q.route != "filter":
        return problems
    if q.entity not in REGISTRY:
        return [f"unknown entity {q.entity!r}"]
    fields = REGISTRY[q.entity]["fields"]
    for f in q.filters:
        spec = fields.get(f.field)
        if spec is None:
            problems.append(f"unknown field {f.field!r}")
            continue
        t = spec["type"]
        if f.op not in OPS[t]:
            problems.append(f"op {f.op!r} not allowed on {t} field {f.field!r}")
            continue
        values = f.value if isinstance(f.value, list) else [f.value]
        if f.op == "between" and len(values) != 2:
            problems.append(f"{f.field}: between needs exactly 2 values")
        if f.op == "in" and not isinstance(f.value, list):
            problems.append(f"{f.field}: 'in' needs a list")
        for v in values:
            if t in ("enum", "keyword") and spec.get("values") and v not in spec["values"]:
                problems.append(f"{f.field}: {v!r} is not an allowed value")
            if t == "date" and not is_date_value(v):
                problems.append(f"{f.field}: {v!r} is not a date token or ISO date")
            if t == "number" and not isinstance(v, (int, float)):
                problems.append(f"{f.field}: {v!r} is not a number")
    return problems


# ---------------------------------------------------------------------------
# 6. Self-check: every golden case must fit the registry
# ---------------------------------------------------------------------------
def check_golden(path: Path = ROOT / "evals" / "golden.yaml") -> int:
    import yaml
    AssetQuery = build_query_model("asset")
    cases = yaml.safe_load(path.open())
    bad = 0
    for c in cases:
        try:
            q = AssetQuery.model_validate(c["expect"])
        except ValidationError as e:
            bad += 1
            first = e.errors()[0]
            print(f"  {c['id']} {c['q']!r}: schema error at {first['loc']}: {first['msg']}")
            continue
        for p in static_check(q):
            bad += 1
            print(f"  {c['id']} {c['q']!r}: {p}")
    print(f"golden.yaml: {len(cases)} cases, {bad} problems")
    return bad


def main():
    load_values_from_data()
    print("Fields the LLM will see:\n")
    print(field_docs("asset"))
    if "--schema" in sys.argv:
        print("\nJSON schema:\n")
        print(json.dumps(build_query_model("asset").model_json_schema(), indent=2))
    print()
    sys.exit(1 if check_golden() else 0)


if __name__ == "__main__":
    main()
