"""Exact-ID merge across sources with explicit policy and conflict reporting.

One merge implementation for all callers. Source order in ``sources`` is the
priority order; a winner is selected only through an explicit ``policy``
(``first``, ``last``, ``priority`` or ``deterministic``). Source identity and
every (id, category) membership are carried forward, conflicting metadata and
labels are reported, and no label column is guessed: callers declare which
columns hold human labels via ``label_columns``. Business roles (yes/no pool,
acceptance) are not part of this implementation.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def _read_source(source):
    """Accept a DataFrame or a CSV/Parquet path; IDs stay exact strings."""
    if isinstance(source, pd.DataFrame):
        return source.copy()
    path = Path(source)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, dtype=object, keep_default_na=False, encoding="utf-8-sig")
    if path.suffix.lower() in (".parquet", ".pq"):
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported merge source format: {path.suffix}")


def _signature(row, columns):
    import hashlib
    digest = hashlib.sha256()
    for name in columns:
        digest.update(str(name).encode("utf-8"))
        digest.update(b"\x00")
        digest.update(str(row.get(name, "")).encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


def merge_frames(sources, *, id_column, category_columns=(), label_columns=(),
                 policy=None, output_columns=None, membership_frames=()):
    """Merge sources on exact string IDs, one output row per ID.

    - ``sources``: ordered DataFrames or file paths; earlier wins under
      ``priority`` and ``first``.
    - ``policy``: required only to pick a winner for repeated IDs; ``None``
      keeps every conflicting ID reported and raises instead of choosing.
    - ``category_columns``: membership columns; all distinct memberships of an
      ID are carried forward regardless of which metadata row wins.
    - ``label_columns``: caller-declared label columns; conflicts there are
      reported (never silently resolved) and, without a policy, refuse the merge.
    - ``output_columns``: explicit output schema; default is the union of the
      source columns plus ``_sources``.
    - ``membership_frames``: explicit per-source membership ledgers (frames with
      ``id_column``/``category_column``/``category``), each optionally bound to a
      source rank. A dedup main row can only carry one category value, so the
      ledger is the lossless carrier; it is validated (parent IDs subset,
      declared columns) and UNIONED into the membership output. Sibling files
      are never guessed.
    """
    if not isinstance(id_column, str) or not id_column:
        raise ValueError("id_column must be a nonempty string")
    if not sources:
        raise ValueError("merge requires at least one source")
    frames = []
    for rank, source in enumerate(sources):
        frame = _read_source(source)
        if id_column not in frame.columns:
            raise ValueError(f"Merge source {rank} lacks ID column {id_column}")
        ids = frame[id_column].astype(str)
        if ids.isna().any() or (ids.str.strip() == "").any():
            raise ValueError(f"Merge source {rank} contains empty IDs")
        if ids.duplicated().any():
            raise ValueError(f"Merge source {rank} contains duplicate IDs; dedup first")
        frame = frame.copy()
        frame[id_column] = ids
        frame["__src_rank"] = rank
        frames.append(frame)
    all_columns = list(dict.fromkeys(
        name for frame in frames for name in frame.columns if name != "__src_rank"))
    if output_columns is None:
        output_columns = all_columns + ["_sources"]
    missing = [name for name in (id_column, *category_columns, *label_columns)
               if name not in all_columns]
    if missing:
        raise ValueError(f"Merge sources lack declared columns: {missing}")
    combined = pd.concat(frames, ignore_index=True, sort=False)
    total = len(combined)
    conflicts = []
    labels_conflict = False
    rows = []
    memberships = []
    for id_value, group in combined.groupby(id_column, sort=False, dropna=False):
        candidates = group.sort_values("__src_rank", kind="stable")
        winner = candidates.iloc[0]
        if len(candidates) > 1:
            if policy is None:
                raise ValueError(f"Conflicting rows for ID {id_value!r}; supply an explicit policy")
            kind = policy.get("kind") if isinstance(policy, dict) else policy
            if kind in ("first", "priority"):
                pass
            elif kind == "last":
                winner = candidates.iloc[-1]
            elif kind == "deterministic":
                signatures = [_signature(row, [c for c in all_columns if c != id_column])
                              for _, row in candidates.iterrows()]
                winner = candidates.iloc[signatures.index(min(signatures))]
            else:
                raise ValueError(f"Unsupported merge policy: {kind!r}")
            for column in all_columns:
                if column == id_column:
                    continue
                values = candidates[column].astype(str)
                distinct = {value for value, nonempty in zip(values, values.str.strip().ne(""))
                            if nonempty}
                if len(distinct) > 1:
                    entry = {"id": id_value, "column": column,
                             "kept_source": int(winner["__src_rank"]),
                             "kept_value": str(winner.get(column, "")),
                             "sources": sorted({int(r) for r in candidates["__src_rank"]})}
                    conflicts.append(entry)
                    if column in label_columns:
                        labels_conflict = True
        row = {name: winner.get(name) for name in output_columns if name != "_sources"}
        row["_sources"] = sorted({int(r) for r in candidates["__src_rank"]})
        rows.append(row)
        for column in category_columns:
            for value in pd.unique(candidates[column].dropna().astype(str)):
                if value.strip():
                    memberships.append({id_column: id_value, "category_column": column,
                                        "category": value})
    if labels_conflict:
        raise ValueError("Conflicting human labels across sources; resolve them before merging")
    merged = pd.DataFrame(rows, columns=output_columns)
    # Explicit membership ledgers: validate and union; they are required for
    # lossless categories when a main row carries only one of an ID's values.
    seen_membership = {(m[id_column], m["category_column"], m["category"])
                       for m in memberships}
    for rank, (bound_source, ledger) in enumerate(membership_frames):
        missing_cols = [c for c in (id_column, "category_column", "category")
                        if c not in ledger.columns]
        if missing_cols:
            raise ValueError(f"Membership ledger {rank} lacks columns: {missing_cols}")
        if bound_source is None or not (0 <= bound_source < len(sources)):
            raise ValueError(f"Membership ledger {rank} must be bound to an existing "
                             "source index")
        # A bound ledger is validated against ITS OWN source's IDs, not the
        # union: an association for another source's ID is a mismatched binding.
        source_ids = set(frames[bound_source][id_column].astype(str))
        ledger_ids = ledger[id_column].astype(str)
        if (ledger_ids == "").any() or ledger_ids.isna().any():
            raise ValueError(f"Membership ledger {rank} contains empty IDs")
        unknown = sorted(set(ledger_ids) - source_ids)
        if unknown:
            raise ValueError(f"Membership ledger {rank} has IDs outside its bound "
                             f"source {bound_source}: {unknown[:5]}")
        undeclared = sorted(set(ledger["category_column"].astype(str)) -
                            set(category_columns)) if category_columns else []
        if undeclared:
            raise ValueError(f"Membership ledger {rank} uses undeclared category "
                             f"columns: {undeclared}")
        for _, mrow in ledger.iterrows():
            key = (str(mrow[id_column]), str(mrow["category_column"]),
                   str(mrow["category"]))
            if key not in seen_membership:
                seen_membership.add(key)
                memberships.append({id_column: key[0], "category_column": key[1],
                                    "category": key[2]})
    membership_frame = pd.DataFrame(memberships,
                                    columns=[id_column, "category_column", "category"])
    stats = {"input_rows": total, "merged_ids": len(merged),
             "membership_rows": len(membership_frame), "conflicting_fields": len(conflicts),
             "source_rows": [len(frame) for frame in frames],
             "policy": None if policy is None else (policy.get("kind") if isinstance(policy, dict) else policy)}
    return merged, membership_frame, conflicts, stats
