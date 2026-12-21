"""Stable exact ID de-duplication against explicit reference inputs."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from cleaning_core.data_io.external_dedup import read_csv_string_ids
from cleaning_core.data_io.references import iter_reference_ids  # Preserve the original public import path.


def reference_sources(config, base_dir):
    """Resolve explicit reference files without loading their ID population.

    Every reference must be a plain CSV/Parquet path (absolute or relative to
    ``base_dir``); absent optional references are skipped only when explicitly
    marked ``required: false``.
    """
    paths, provenance = [], []
    for item in config.get("references", []):
        raw = item["path"] if isinstance(item, dict) else item
        path = Path(raw)
        if not path.is_absolute(): path = Path(base_dir) / path
        required = item.get("required", True) if isinstance(item, dict) else True
        if not path.exists() and not required:
            continue
        if not path.is_file():
            raise FileNotFoundError(f"Required dedup reference missing: {path}")
        paths.append((path, False))
        provenance.append(str(path))
    return paths, provenance


class SQLiteDedup:
    """Disk-backed exact membership; caller commits seen IDs with its chunk ledger."""
    def __init__(self, connection):
        self.db = connection
        self.db.execute("CREATE TABLE IF NOT EXISTS historical_ids (value TEXT PRIMARY KEY) WITHOUT ROWID")
        self.db.execute("CREATE TABLE IF NOT EXISTS seen_ids (value TEXT PRIMARY KEY) WITHOUT ROWID")
        self.db.execute("CREATE TABLE IF NOT EXISTS deterministic_winners (value TEXT PRIMARY KEY, sig TEXT) WITHOUT ROWID")
        self.db.execute("CREATE TABLE IF NOT EXISTS dup_value_sigs (value TEXT, sig TEXT, PRIMARY KEY(value, sig)) WITHOUT ROWID")
        self.db.execute("CREATE TEMP TABLE IF NOT EXISTS batch_ids (position INTEGER PRIMARY KEY, value TEXT NOT NULL)")

    def plan_winners(self, frame, column, exclude=()):
        """Pre-scan one chunk: record the smallest content signature seen for each ID.

        Called for every chunk of the whole input before processing, so
        ``keep="deterministic"`` picks the same main record regardless of input order,
        including IDs whose repeats span chunk boundaries.
        """
        rows = [(str(frame.iloc[i][column]), _row_signature(frame, i, exclude))
                for i in range(len(frame))]
        self.db.executemany(
            "INSERT INTO deterministic_winners VALUES(?, ?) "
            "ON CONFLICT(value) DO UPDATE SET sig=excluded.sig WHERE excluded.sig < deterministic_winners.sig",
            rows)

    def load(self, sources, column, chunk_size=10000):
        from itertools import islice
        for path, nonempty in sources:
            values = iter_reference_ids(path, column, require_nonempty=nonempty, chunk_size=chunk_size)
            while True:
                batch = list(islice(values, chunk_size))
                if not batch: break
                self.db.executemany("INSERT OR IGNORE INTO historical_ids VALUES(?)", ((v,) for v in batch))

    def filter(self, frame, column, keep="first", exclude=(), record_conflicts=False,
               category_columns=()):
        """Split a chunk into kept and dropped rows; every dropped row keeps its values.

        ``keep`` selects the row retained for an ID seen more than once:
        ``first`` keeps the first occurrence in input order (historical default,
        order-dependent within the chunk);
        ``deterministic`` keeps the row whose content signature over all columns equals
        the globally smallest signature recorded by :meth:`plan_winners` over the whole
        eligible population (a full pre-pass, not a per-chunk scan), so neither the
        collection-file order nor the chunk size decides which source's values become
        the main record. Groups whose rows carry differing values are counted in
        ``duplicate_groups_conflicting_values`` as an explicit ambiguity report.

        ``category_columns``: every distinct (id, value) membership across kept and
        dropped rows is returned in ``stats["memberships"]`` (a DataFrame), so dedup
        never loses many-to-many category associations when only one metadata row
        survives per ID. Rows dropped as ``historical_reference`` contribute no
        membership: a referenced ID is excluded, not re-admitted through a category.
        """
        if keep not in ("first", "deterministic"):
            raise ValueError(f"keep must be 'first' or 'deterministic', got {keep!r}")
        if "dedup_reason" in frame.columns:
            raise ValueError("Input already contains reserved pipeline field: dedup_reason")
        if column not in frame or frame[column].isna().any() or (frame[column].astype(str).str.strip() == "").any():
            raise ValueError(f"Input contains missing or empty IDs in {column}")
        self.db.execute("DELETE FROM batch_ids")
        self.db.executemany("INSERT INTO batch_ids VALUES(?,?)", enumerate(frame[column].astype(str)))
        rows = self.db.execute("""SELECT b.position,
                h.value IS NOT NULL AS historical, s.value IS NOT NULL AS seen,
                position <> MIN(position) OVER (PARTITION BY b.value) AS repeated,
                w.sig AS winner_sig
            FROM batch_ids b
            LEFT JOIN historical_ids h ON h.value=b.value
            LEFT JOIN seen_ids s ON s.value=b.value
            LEFT JOIN deterministic_winners w ON w.value=b.value
            ORDER BY b.position""").fetchall()
        if keep == "deterministic":
            # Only IDs whose winning row was actually kept are committed, so a winner
            # appearing in a later chunk is still kept instead of dropped as seen.
            pass  # committed after the reasons below are known
        else:
            self.db.execute("""INSERT OR IGNORE INTO seen_ids SELECT b.value FROM batch_ids b
                WHERE NOT EXISTS (SELECT 1 FROM historical_ids h WHERE h.value=b.value)""")
        reasons = []
        signatures = {}
        conflicting_groups = 0
        value_positions = {}
        for i, value in enumerate(frame[column].astype(str)):
            value_positions.setdefault(value, []).append(i)
            signatures[i] = _row_signature(frame, i, exclude)
        # Deterministic mode: within one chunk, only the first row matching the
        # globally winning signature is kept; later matches are duplicates even
        # though the seen-ledger is committed only after the chunk.
        first_winner_position = {}
        if keep == "deterministic":
            winner_by_value = {}
            for _position, _historical, _seen, _repeated, row_winner_sig in rows:
                if not _historical and row_winner_sig is not None:
                    winner_by_value[str(frame.iloc[_position][column])] = row_winner_sig
            for value, positions in value_positions.items():
                winner_sig = winner_by_value.get(value)
                if winner_sig is not None:
                    match = [p for p in positions if signatures[p] == winner_sig]
                    if match:
                        first_winner_position[value] = match[0]
        for position, historical, seen, repeated, winner_sig in rows:
            if historical:
                reasons.append("historical_reference")
            elif keep == "deterministic":
                if seen or (winner_sig is not None and signatures[position] != winner_sig) \
                        or first_winner_position.get(str(frame.iloc[position][column])) != position:
                    reasons.append("duplicate_in_batch")
                else:
                    reasons.append("")
            elif seen or repeated:
                reasons.append("duplicate_in_batch")
            else:
                reasons.append("")
        # Ambiguity report for every repeated ID whose rows differ in content; in
        # deterministic mode a cross-chunk repeat is reported when its signature
        # disagrees with the globally recorded winner.
        within_conflicted = set()
        for value, positions in value_positions.items():
            if len(positions) >= 2 and len({signatures[i] for i in positions}) > 1:
                conflicting_groups += 1
                within_conflicted.add(value)
        if keep == "deterministic":
            conflicted = {str(frame.iloc[position][column])
                          for position, historical, seen, repeated, winner_sig in rows
                          if not historical and winner_sig is not None
                          and signatures[position] != winner_sig}
            conflicting_groups += len(conflicted - within_conflicted)
        ambiguous_ids = 0
        if record_conflicts:
            # Cross-chunk ambiguity ledger for runs without an explicit keep policy:
            # one row per distinct (value, signature); a value with two signatures is
            # ambiguous no matter which chunk saw which row.
            self.db.executemany("INSERT OR IGNORE INTO dup_value_sigs VALUES(?, ?)",
                                [(str(frame.iloc[i][column]), signatures[i]) for i in range(len(frame))])
            ambiguous_ids = self.db.execute(
                "SELECT COUNT(*) FROM (SELECT value FROM dup_value_sigs GROUP BY value HAVING COUNT(*) > 1)"
            ).fetchone()[0]
        if keep == "deterministic":
            # Only IDs whose winning row was actually kept are committed, so a winner
            # appearing in a later chunk is still kept instead of dropped as seen.
            self.db.executemany("INSERT OR IGNORE INTO seen_ids VALUES(?)",
                                ((str(frame.iloc[i][column]),) for i, r in enumerate(reasons) if r == ""))
        kept = frame.iloc[[i for i, reason in enumerate(reasons) if not reason]].copy()
        dropped = frame.iloc[[i for i, reason in enumerate(reasons) if reason]].copy()
        dropped["dedup_reason"] = [reason for reason in reasons if reason]
        # Membership is lossless across kept and duplicate-dropped rows, but a
        # row excluded because its ID is in a reference set contributes nothing.
        eligible = [i for i, reason in enumerate(reasons)
                    if reason != "historical_reference"]
        memberships = _collect_memberships(frame, column, category_columns,
                                           rows=eligible)
        return kept, dropped, {"input_count": len(frame), "retained_count": len(kept),
            "removed_count": len(dropped), "batch_duplicate_count": reasons.count("duplicate_in_batch"),
            "historical_reference_count": reasons.count("historical_reference"),
            "duplicate_groups_conflicting_values": conflicting_groups,
            "ambiguous_ids_without_policy": ambiguous_ids,
            "memberships": memberships}


def _collect_memberships(frame, column, category_columns, rows=None):
    """Distinct (id, category_column, category) rows over the given frame rows.

    Membership is lossless: it covers kept and dropped rows alike, because a
    dropped duplicate row can still be the only row carrying a category."""
    if not category_columns:
        return None
    import pandas as pd
    out = []
    seen = set()
    for i in (range(len(frame)) if rows is None else rows):
        id_value = str(frame.iloc[i][column])
        for name in category_columns:
            if name not in frame.columns:
                raise ValueError(f"Membership column missing from data: {name}")
            value = frame.iloc[i][name]
            if pd.isna(value):
                continue
            text = str(value).strip()
            if not text:
                continue
            key = (id_value, name, text)
            if key not in seen:
                seen.add(key)
                out.append({column: id_value, "category_column": name, "category": text})
    return pd.DataFrame(out, columns=[column, "category_column", "category"])


def _row_signature(frame, index, exclude=()):
    """Stable content signature over the data columns; input position is not part of it."""
    import hashlib
    h = hashlib.sha256()
    for name in frame.columns:
        if name in exclude:
            continue
        h.update(str(name).encode("utf-8"))
        h.update(b"\x00")
        h.update(str(frame.iloc[index][name]).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def _read_reference(path, id_column):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Required dedup reference missing: {path}")
    if path.suffix.lower() == ".csv":
        return read_csv_string_ids([path], column=id_column)
    return set(iter_reference_ids(path, id_column))


def read_frame(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, dtype=object, keep_default_na=False, encoding="utf-8-sig")
    if path.suffix.lower() in (".parquet", ".pq"):
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported data format: {path.suffix}")


def deduplicate(frame, config, base_dir):
    if "dedup_reason" in frame.columns:
        raise ValueError("Input already contains reserved pipeline field: dedup_reason")
    if not isinstance(config.get("references"), list):
        raise ValueError("dedup requires explicit references or an explicit empty list")
    column = config["id_column"]
    category_columns = config.get("category_columns", ())
    if column not in frame:
        raise ValueError(f"Missing dedup ID column: {column}")
    if frame[column].isna().any() or (frame[column].astype(str).str.strip() == "").any():
        raise ValueError(f"Input contains empty IDs in {column}")
    refs, reference_paths = load_references(config, base_dir, id_column=column)
    values = frame[column].astype(str)
    seen = set()
    reasons = []
    keep = []
    for value in values:
        if value in refs:
            reasons.append("historical_reference")
            keep.append(False)
        elif value in seen:
            reasons.append("duplicate_in_batch")
            keep.append(False)
        else:
            seen.add(value); reasons.append(""); keep.append(True)
    kept = frame.loc[keep].copy()
    dropped = frame.loc[[not x for x in keep]].copy()
    dropped["dedup_reason"] = [reason for reason, retained in zip(reasons, keep) if not retained]
    stats = {"input_count": len(frame), "retained_count": len(kept), "removed_count": len(dropped),
             "batch_duplicate_count": reasons.count("duplicate_in_batch"),
             "historical_reference_count": reasons.count("historical_reference"),
             "references": reference_paths,
             "memberships": _collect_memberships(
                 frame, column, category_columns,
                 rows=[i for i, reason in enumerate(reasons)
                       if reason != "historical_reference"])}
    return kept, dropped, stats


def load_references(config, base_dir, *, id_column="id"):
    refs = set()
    reference_paths = []
    for item in config.get("references", []):
        raw = item["path"] if isinstance(item, dict) else item
        path = Path(raw)
        if not path.is_absolute(): path = base_dir / path
        # Required by default. An explicitly optional reference can be absent.
        required = item.get("required", True) if isinstance(item, dict) else True
        if not path.exists() and not required:
            continue
        refs |= _read_reference(path, id_column)
        reference_paths.append(str(path))
    return refs, reference_paths


def validate_references(config, base_dir, *, id_column="id"):
    """Load every required reference and fail before a task creates output."""
    return load_references(config, base_dir, id_column=id_column)
