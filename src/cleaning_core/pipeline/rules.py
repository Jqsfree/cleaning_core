"""Configurable row predicates and auditable prefiltering."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd


def _null(value):
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def evaluate(row, expr):
    if not isinstance(expr, dict) or len(expr) != 1:
        raise ValueError("rule expression must have exactly one operator")
    op, arg = next(iter(expr.items()))
    if op == "and":
        return all(evaluate(row, item) for item in arg)
    if op == "or":
        return any(evaluate(row, item) for item in arg)
    if op == "not":
        return not evaluate(row, arg)
    if not isinstance(arg, dict) or "field" not in arg:
        raise ValueError(f"{op} requires a field")
    field = arg["field"]
    if field not in row.index:
        if op == "field_exists":
            return False
        raise ValueError(f"Rule references absent field: {field}")
    value = row[field]
    null = _null(value)
    if op == "field_exists": return True
    if op == "is_null": return null
    if op == "not_null": return not null
    if op == "empty": return null or (isinstance(value, str) and not value.strip())
    if op == "not_empty": return not (null or (isinstance(value, str) and not value.strip()))
    if null: return False
    if op == "numeric_range":
        try: number = float(value)
        except (TypeError, ValueError): return False
        return ("min" not in arg or number >= arg["min"]) and ("max" not in arg or number <= arg["max"])
    if op == "exact": return value == arg.get("value")
    if op == "contains": return str(arg.get("value", "")) in str(value)
    if op == "regex": return re.search(arg["pattern"], str(value)) is not None
    raise ValueError(f"Unsupported rule operator: {op}")


def evaluate_series(frame, expr):
    """Evaluate a rule over columns with vectorized masks rather than row iteration."""
    if not isinstance(expr, dict) or len(expr) != 1:
        raise ValueError("rule expression must have exactly one operator")
    op, arg = next(iter(expr.items()))
    if op == "and":
        if not isinstance(arg, list): raise ValueError("and requires a list")
        result = pd.Series(True, index=frame.index)
        for child in arg: result &= evaluate_series(frame, child)
        return result
    if op == "or":
        if not isinstance(arg, list): raise ValueError("or requires a list")
        result = pd.Series(False, index=frame.index)
        for child in arg: result |= evaluate_series(frame, child)
        return result
    if op == "not": return ~evaluate_series(frame, arg)
    if not isinstance(arg, dict) or "field" not in arg:
        raise ValueError(f"{op} requires a field")
    field = arg["field"]
    if field not in frame.columns:
        if op == "field_exists": return pd.Series(False, index=frame.index)
        raise ValueError(f"Rule references absent field: {field}")
    values = frame[field]
    null = values.isna()
    if op == "field_exists": return pd.Series(True, index=frame.index)
    if op == "is_null": return null
    if op == "not_null": return ~null
    if op in ("empty", "not_empty"):
        empty = null | (values.map(lambda item: isinstance(item, str) and not item.strip()))
        return empty if op == "empty" else ~empty
    if op == "numeric_range":
        numeric = pd.to_numeric(values, errors="coerce")
        result = numeric.notna()
        if "min" in arg: result &= numeric >= arg["min"]
        if "max" in arg: result &= numeric <= arg["max"]
        return result & ~null
    if op == "exact":
        try: return values.eq(arg.get("value")).fillna(False) & ~null
        except (TypeError, ValueError): return values.map(lambda item: False if _null(item) else item == arg.get("value"))
    if op in ("contains", "regex"):
        # Rules are validated with Python re. Pandas 3 may infer Arrow strings,
        # whose regex engine rejects valid Python escapes such as \u200b.
        text = values.astype(str).astype(object)
        if op == "contains": result = text.str.contains(re.escape(str(arg.get("value", ""))), regex=True, na=False)
        else: result = text.str.contains(arg["pattern"], regex=True, na=False)
        return result & ~null
    raise ValueError(f"Unsupported rule operator: {op}")


def validate_rules(columns, config):
    """Validate rule syntax and referenced fields without evaluating row outcomes."""
    available = set(columns)

    def validate(expr):
        if not isinstance(expr, dict) or len(expr) != 1:
            raise ValueError("rule expression must have exactly one operator")
        op, arg = next(iter(expr.items()))
        if op in ("and", "or"):
            if not isinstance(arg, list) or not arg:
                raise ValueError(f"{op} requires a nonempty list")
            for child in arg:
                validate(child)
            return
        if op == "not":
            validate(arg)
            return
        supported = {"field_exists", "is_null", "not_null", "empty", "not_empty",
                     "numeric_range", "exact", "contains", "regex"}
        if op not in supported or not isinstance(arg, dict) or not isinstance(arg.get("field"), str):
            raise ValueError(f"Invalid rule operator or field: {op}")
        field = arg["field"]
        if op == "field_exists" and field not in available:
            return
        if field not in available:
            raise ValueError(f"Rule references absent field: {field}")
        if op == "numeric_range":
            if not any(key in arg for key in ("min", "max")):
                raise ValueError("numeric_range requires min and/or max")
            for key in ("min", "max"):
                if key in arg and (isinstance(arg[key], bool) or not isinstance(arg[key], (int, float))):
                    raise ValueError(f"numeric_range {key} must be numeric")
            if "min" in arg and "max" in arg and arg["min"] > arg["max"]:
                raise ValueError("numeric_range min must not exceed max")
        if op == "regex":
            try:
                re.compile(arg["pattern"])
            except (KeyError, TypeError, re.error) as exc:
                raise ValueError(f"Invalid regex rule for {field}: {exc}") from exc

    rules = [rule for rule in config.get("rules", []) if rule.get("enabled", True)]
    ids = [rule.get("id") for rule in rules]
    if any(not isinstance(value, str) or not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("Enabled prefilter rules require unique nonempty IDs")
    for rule in rules:
        validate(rule.get("when"))
    if config.get("whitelist") is not None:
        validate(config["whitelist"])


def prefilter(frame, config):
    if "filter_reasons" in frame.columns:
        raise ValueError("Input already contains reserved pipeline field: filter_reasons")
    rules = [rule for rule in config.get("rules", []) if rule.get("enabled", True)]
    ids = [rule.get("id") for rule in rules]
    if any(not isinstance(value, str) or not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("Enabled prefilter rules require unique nonempty IDs")
    whitelist = config.get("whitelist")
    hit = {rule["id"]: evaluate_series(frame, rule["when"]).to_numpy(dtype=bool)
           for rule in rules}
    exempted = (evaluate_series(frame, whitelist).to_numpy(dtype=bool)
                if whitelist else [False] * len(frame))
    bypass = pd.Series(exempted, index=frame.index, dtype=bool)
    any_hit = (pd.Series(False, index=frame.index, dtype=bool) if not rules else
               pd.Series(np.logical_or.reduce(list(hit.values())), index=frame.index))
    drops = any_hit & ~bypass
    dropped_positions = np.flatnonzero(drops.to_numpy())
    dropped_reasons = [";".join(key for key, values in hit.items() if values[position])
                       for position in dropped_positions]
    dropped = frame.loc[drops].copy()
    dropped["filter_reasons"] = dropped_reasons
    kept = frame.loc[~drops].copy()
    counts = {key: int(values.sum()) for key, values in hit.items()}
    union = int(drops.sum())
    incremental = {}
    covered = np.zeros(len(frame), dtype=bool)
    for key, values in hit.items():
        matches = values & ~np.asarray(exempted, dtype=bool)
        incremental[key] = int((matches & ~covered).sum())
        covered |= matches
    overlap = {}
    ids = list(hit)
    for i, left in enumerate(ids):
        for right in ids[i + 1:]:
            overlap[f"{left}&{right}"] = int((hit[left] & hit[right]).sum())
    return kept, dropped, {"input_count": len(frame), "rule_hits": counts,
                           "incremental_filtered": incremental, "rule_overlaps": overlap,
                           "filtered_count": union, "whitelist_exempt_count": int(bypass.sum()),
                           "retained_count": len(kept)}
