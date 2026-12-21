"""Conservative comparison of structured point measurements, not text extraction."""
from decimal import Decimal, InvalidOperation
import operator

UNITS = {
    "dark_current": {"A": 0, "mA": -3, "uA": -6, "nA": -9, "pA": -12},
    "wavelength": {"m": 0, "mm": -3, "um": -6, "nm": -9},
    "response_time": {"s": 0, "ms": -3, "us": -6, "ns": -9, "ps": -12},
}
OPS = {"<": operator.lt, "<=": operator.le, "=": operator.eq,
       ">=": operator.ge, ">": operator.gt}


def quantity(metric, value, unit):
    unit = unit.strip().replace("μ", "u").replace("µ", "u")
    number = Decimal(str(value))
    if not number.is_finite():
        raise ValueError("non-finite value")
    return number.scaleb(UNITS[metric][unit])


def judge(constraint, records, system):
    """Conditions must be canonicalized by caller. Compare within one system only."""
    if not system:
        raise ValueError("system identifier required")
    metric = constraint["property"]
    compare = OPS[constraint["operator"]]
    target = quantity(metric, constraint["value"], constraint["unit"])
    votes = set()
    found = False
    for row in records:
        if row.get("system") != system or row.get("property") != metric:
            continue
        found = True
        if not row.get("doi") or not row.get("source_span"):
            continue
        if any(row.get("conditions", {}).get(k) != v
               for k, v in constraint.get("conditions", {}).items()):
            continue
        try:
            value = quantity(metric, row["value"], row["unit"])
        except (KeyError, InvalidOperation, ValueError, AttributeError):
            continue
        votes.add(compare(value, target))
    if not votes:
        return "incomparable" if found else "missing"
    if len(votes) > 1:
        return "conflict"
    return "satisfied" if True in votes else "violated"
