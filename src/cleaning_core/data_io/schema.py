"""Small, explicit dataframe schema checks for configured cleaning tasks."""
from __future__ import annotations

import pandas as pd


_TYPES = {"string", "integer", "number", "boolean"}


def validate_frame(frame, schema):
    """Raise ValueError when required columns, nullability, or declared types disagree.

    Schema format: ``{"columns": {"id": {"type": "string", "required": true}}}``.
    CSV readers may preserve lexical values as strings; numeric types are therefore
    validated by parseability, without rewriting or coercing the source frame.
    """
    if not isinstance(schema, dict) or not isinstance(schema.get("columns"), dict):
        raise ValueError("schema.columns must be a mapping")
    errors = []
    for name, spec in schema["columns"].items():
        if not isinstance(spec, dict):
            raise ValueError(f"Schema for {name} must be a mapping")
        expected = spec.get("type")
        if expected not in _TYPES:
            raise ValueError(f"Unsupported schema type for {name}: {expected}")
        required = spec.get("required", True)
        nullable = spec.get("nullable", False)
        if not isinstance(required, bool) or not isinstance(nullable, bool):
            raise ValueError(f"Schema required/nullable flags must be booleans: {name}")
        if name not in frame.columns:
            if required:
                errors.append(f"missing column {name}")
            continue
        values = frame[name]
        null = values.isna()
        if not nullable:
            errors.extend(f"null in {name} at row {index}" for index in values.index[null][:5])
        checked = values.loc[~null]
        if expected == "string":
            bad = checked.map(lambda value: not isinstance(value, str))
        elif expected in ("integer", "number"):
            numeric = pd.to_numeric(checked, errors="coerce")
            bad = numeric.isna()
            if expected == "integer":
                bad = bad | ((numeric % 1) != 0)
        else:
            bad = ~checked.map(lambda value: isinstance(value, bool) or str(value).lower() in ("true", "false", "0", "1"))
        errors.extend(f"invalid {expected} in {name} at row {index}" for index in checked.index[bad][:5])
    if errors:
        raise ValueError("Schema validation failed: " + "; ".join(errors))
    return {"valid": True, "row_count": int(len(frame)), "column_count": int(len(frame.columns))}
