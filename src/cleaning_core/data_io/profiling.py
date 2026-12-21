"""Dataframe profiling that reports structure without exposing cell contents."""
from __future__ import annotations

import pandas as pd


def _profile_key(value):
    import pickle
    value = value.item() if hasattr(value, "item") else value
    # pandas considers signed floating zeros equal, including across batches.
    if isinstance(value, float) and value == 0:
        value = 0.0
    return pickle.dumps(value, protocol=4)


class StreamingProfile:
    """Exact cardinalities backed by a caller-owned SQLite scratch connection."""
    def __init__(self, db):
        self.db = db
        self.count = 0
        self.columns = {}
        db.execute("CREATE TABLE profile_values (name TEXT, value BLOB, PRIMARY KEY(name,value)) WITHOUT ROWID")

    def add(self, frame):
        self.count += len(frame)
        for name in frame.columns:
            values = frame[name]
            null_count = int(values.isna().sum())
            if values.dtype == object or pd.api.types.is_string_dtype(values.dtype):
                null_count += sum(isinstance(v, str) and not v.strip() for v in values)
            entry = self.columns.setdefault(str(name), {"dtype": str(values.dtype), "null_or_empty_count": 0})
            entry["null_or_empty_count"] += null_count
            # Serialization is only an equality key, never deserialized/executed.
            unique = values.dropna().unique()
            self.db.executemany("INSERT OR IGNORE INTO profile_values VALUES(?,?)",
                                ((str(name), _profile_key(v)) for v in unique))
        self.db.commit()

    def result(self):
        counts = dict(self.db.execute("SELECT name,COUNT(*) FROM profile_values GROUP BY name"))
        return {"record_count": self.count, "column_count": len(self.columns),
                "columns": {name: {**stats, "distinct_count": counts.get(name, 0)}
                            for name, stats in self.columns.items()}}


def profile_frame(frame):
    columns = {}
    for name in frame.columns:
        values = frame[name]
        null_count = int(values.isna().sum())
        if values.dtype == object or pd.api.types.is_string_dtype(values.dtype):
            null_count += sum(isinstance(value, str) and not value.strip() for value in values)
        columns[str(name)] = {
            "dtype": str(values.dtype),
            "null_or_empty_count": null_count,
            "distinct_count": int(values.nunique(dropna=True)),
        }
    return {"record_count": int(len(frame)), "column_count": int(len(frame.columns)),
            "columns": columns}
