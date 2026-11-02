"""Module 7, part 1: the validator (the gatekeeper).

Decides whether a StructuredQuery is allowed BEFORE anything runs.
It never fixes anything silently: it returns a list of Issues, each with a
message you can show the user. Empty list = safe to compile.

Fail closed: anything not explicitly allowed by the registry is rejected.
"""
from dataclasses import dataclass

from rapidfuzz import fuzz, process

from engine.dates import resolve
from engine.registry import OPS, REGISTRY, is_date_value


@dataclass
class Issue:
    code: str          # machine-readable: unknown_value, bad_op, bad_date, ...
    message: str       # human-readable, safe to show the user
    field: str | None = None
    value: object = None


def _label(field: str) -> str:
    return field.replace("_", " ")


def _did_you_mean(value, allowed):
    if not isinstance(value, str) or not allowed:
        return ""
    hit = process.extractOne(value, allowed, scorer=fuzz.WRatio, score_cutoff=60)
    return f" Did you mean {hit[0]}?" if hit else ""


def validate(q) -> list[Issue]:
    """Check a parsed query against the registry. Only 'filter' routes are compiled."""
    if q.route != "filter":
        return []

    if q.entity not in REGISTRY:
        return [Issue("unknown_entity", f"Unknown item type {q.entity!r}.", value=q.entity)]

    if not q.filters and not (q.text and q.text.strip()):
        return [Issue("empty_query", "Please describe what you're looking for, "
                                     "e.g. a status, category, city or date.")]

    issues = []
    fields = REGISTRY[q.entity]["fields"]
    for f in q.filters:
        spec = fields.get(f.field)
        if spec is None:
            issues.append(Issue("unknown_field", f"Can't filter by {_label(f.field)}.", f.field))
            continue

        t = spec["type"]
        if f.op not in OPS[t]:
            issues.append(Issue("bad_op", f"'{f.op}' doesn't work on {_label(f.field)}.", f.field, f.op))
            continue

        is_list = isinstance(f.value, list)
        if f.op == "in" and not is_list:
            issues.append(Issue("bad_arity", f"'in' needs a list of values for {_label(f.field)}.", f.field))
            continue
        if f.op == "between" and (not is_list or len(f.value) != 2):
            issues.append(Issue("bad_arity", f"A range on {_label(f.field)} needs exactly two values.", f.field))
            continue
        if f.op not in ("in", "between") and is_list:
            issues.append(Issue("bad_arity", f"'{f.op}' needs a single value for {_label(f.field)}.", f.field))
            continue

        values = f.value if is_list else [f.value]
        for v in values:
            if t in ("enum", "keyword"):
                allowed = spec.get("values") or []
                if allowed and v not in allowed:
                    issues.append(Issue("unknown_value",
                                        f"No {_label(f.field)} named {v!r}.{_did_you_mean(v, allowed)}",
                                        f.field, v))
            elif t == "date":
                try:
                    if not is_date_value(v):
                        raise ValueError
                    resolve(v)                 # also catches impossible dates like 2024-13-45
                except ValueError:
                    issues.append(Issue("bad_date", f"Couldn't understand the date {v!r}.", f.field, v))
            elif t == "number":
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    issues.append(Issue("bad_number", f"{v!r} isn't a number for {_label(f.field)}.", f.field, v))

        # A backwards range (from > to) can never match anything
        if f.op == "between" and not any(i.field == f.field for i in issues):
            lo, hi = f.value
            if t == "date":
                lo, hi = resolve(lo), resolve(hi)
            if lo > hi:
                issues.append(Issue("bad_range", f"The range on {_label(f.field)} is backwards.", f.field))

    return issues
