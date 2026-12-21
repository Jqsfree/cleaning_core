"""Multi-category batch orchestration for ONE business.

One trusted launch (one root + owner) processes an explicit binding list of
categories over explicit sources. Routing happens before any dedup that could
remove membership context: a shared scan dispatches chunks of each declared
source to the categories that declared it, keeping exact string IDs; a source
already deduplicated contributes rows recovered from its verified registered
membership ledger, and a prefilter rule on the ledger category evaluates the
selected membership (the winning metadata row is preserved separately and
never decides the predicate). Per-category source order is preserved
(partition per category×source, concatenated in the item's declared order).
Each category is processed by an ordinary child run (own manifest, lock,
atomic publication, recovery) under ``workbench/runs/`` with a safe opaque
run ID, with per-item validated references passed to the ordinary dedup
engine.

State is minimal and recoverable: after a validated plan, before the first
child dispatch, an immutable batch identity and per-child dispositions are
published atomically under ``workbench/batches/<safe-batch-id>/`` and updated
as each child settles, so a hard exit leaves a discoverable partial state that
resume reconciles against the verified child manifests. The exclusive lock is
the per-batch state directory itself (``workbench/batches/<id>/.batch.lock``):
ONE lock identity per authorized workspace and batch, stable across changes
of ``HOME``, ``TMPDIR`` and ``CLEANING_BATCH_SCRATCH_ROOT``, never inside the
disposable scratch and never removed while held. It is held through routing,
scheduling, revalidation, final atomic state publication and scratch cleanup.
Scratch stays outside both trees and independent of ``TMPDIR`` (keyed by batch
id and workspace root); on completion only files this batch created are
removed, while the lock is held — unknown files are left byte-identical.
Fresh input/reference/rule/ledger/grant evidence is revalidated under the
lock before any success is published; a mismatch fails nonzero without
publishing completed state. Plan, status and structural refusal create
nothing; a rejected plan leaves no job state. No permanent combined pool, no
task database, no new dependency.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..common.hashing import file_hash

RESERVED_COLUMNS = ("_batch_category", "_batch_order")
MEMBERSHIP_COLUMN = "_batch_category"


def _opaque_run_id(batch_id, category, kind):
    """Safe opaque child run id; raw category names never reach paths."""
    digest = hashlib.sha256(f"{batch_id}|{kind}|{category}".encode("utf-8")).hexdigest()[:16]
    return f"b-{digest}"


class _LedgerMembershipIndex:
    """Disk-backed membership lookup: (column, category, id) triples in one
    sqlite table per verified ledger. Population-sized membership stays on
    disk; a lookup is an indexed point query, never a set in memory."""

    def __init__(self, path, ledger_path, pairs, *, id_column):
        self.path = Path(path)
        self.pairs = set(pairs)
        self.id_column = id_column
        self._db = sqlite3.connect(str(self.path))
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS m (col TEXT, cat TEXT, id TEXT)")
        self._db.execute("CREATE INDEX IF NOT EXISTS m_key ON m (col, cat, id)")
        needed = set(pairs)
        with Path(ledger_path).open(encoding="utf-8-sig", newline="") as fh:
            self._db.executemany(
                "INSERT INTO m VALUES (?,?,?)",
                ((row.get("category_column"), row.get("category"),
                  row.get(id_column))
                 for row in csv.DictReader(fh, strict=True)
                 if (row.get("category_column"), row.get("category")) in needed))
        self._db.commit()

    def contains(self, pair, exact_id):
        if pair not in self.pairs:
            return False
        return self._db.execute(
            "SELECT 1 FROM m WHERE col=? AND cat=? AND id=? LIMIT 1",
            (pair[0], pair[1], exact_id)).fetchone() is not None

    def close(self):
        if self._db is not None:
            self._db.close()
            self._db = None


# Simultaneous staged-writer cap, independent of the category count; sized to
# stay far below a soft descriptor limit together with the other open files.
_MAX_OPEN_WRITERS = 16
_PART_BUFFER_ROWS = 2000


class _RoutedPart:
    """Staged rows of one (category, source): a single CSV file, or an
    ordered list of Parquet segments (Parquet cannot append, so an evicted
    writer finalizes its segment and the partition continues in a new one).
    Names are unique to this routing attempt, so files left by an earlier
    attempt are never appended to or overwritten; the CSV file is created
    exclusively on first open. Every created file is registered as
    batch-owned scratch."""

    def __init__(self, scratch, base, owned, attempt):
        self.scratch = scratch
        self.base = base
        self.owned = owned
        self.attempt = attempt
        self.kind = None            # "csv" | "parquet", set on first writer
        self.schema = None          # source arrow schema (parquet parts)
        self.csv_path = scratch / f"{base}.{attempt}.csv"
        self.attempt_created = False  # csv file created by THIS attempt
        self.segments = []          # ordered parquet segment paths
        self.row_count = 0

    def writer(self, arrow_schema, columns):
        if arrow_schema is not None:
            self.kind = "parquet"
            if self.schema is None:
                self.schema = arrow_schema
            return _ParquetPartWriter(self, arrow_schema)
        self.kind = "csv"
        return _CsvPartWriter(self, columns)

    def _register(self, path):
        self.owned.add(path)
        return path

    def next_segment(self):
        path = self._register(self.scratch /
                              f"{self.base}.{self.attempt}"
                              f".s{len(self.segments)}.parquet")
        self.segments.append(path)
        return path

    def discard(self):
        if self.kind == "csv" or self.csv_path.exists():
            self.csv_path.unlink(missing_ok=True)
            self.owned.discard(self.csv_path)
        for segment in self.segments:
            segment.unlink(missing_ok=True)
            self.owned.discard(segment)


class _CsvPartWriter:
    """Appendable CSV staged writer; the header is written exactly once.
    The part file is created exclusively on first open: only a file created
    by this routing attempt is ever appended to (after writer eviction).
    A pre-existing file at that path is foreign stale scratch and is refused
    without taking ownership of it."""

    def __init__(self, part, columns):
        self.part = part
        self.columns = [*columns, MEMBERSHIP_COLUMN]
        self.handle = None
        self.writer = None

    def _ensure(self):
        if self.handle is None:
            if not self.part.attempt_created:
                try:
                    fd = os.open(self.part.csv_path,
                                 os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                except FileExistsError as exc:
                    raise ValueError(
                        "stale scratch part file from another attempt exists; "
                        f"refusing to take ownership of {self.part.csv_path}"
                    ) from exc
                self.handle = os.fdopen(fd, "w", encoding="utf-8-sig",
                                        newline="")
                self.writer = csv.DictWriter(self.handle,
                                             fieldnames=self.columns)
                self.writer.writeheader()
                self.part.attempt_created = True
                return
            self.handle = self.part.csv_path.open(
                "a", encoding="utf-8-sig", newline="")
            self.writer = csv.DictWriter(self.handle, fieldnames=self.columns)

    def write(self, row, category):
        self._ensure()
        self.writer.writerow({**row, MEMBERSHIP_COLUMN: category})
        self.part.row_count += 1

    def close(self):
        if self.handle is not None:
            try:
                self.handle.flush()
            finally:
                self.handle.close()
            self.handle = None
            self.writer = None


class _ParquetPartWriter:
    """Buffered Parquet segment writer; native values and nulls are kept,
    never collapsed through CSV text."""

    def __init__(self, part, source_schema):
        import pyarrow as pa
        self.part = part
        self.schema = source_schema.append(
            pa.field(MEMBERSHIP_COLUMN, pa.string()))
        self._names = [f.name for f in self.schema]
        self._buffer = {name: [] for name in self._names}
        self._writer = None

    def _ensure(self):
        if self._writer is None:
            import pyarrow.parquet as pq
            self._writer = pq.ParquetWriter(
                self.part.next_segment(), self.schema)

    def write(self, row, category):
        self._ensure()
        for name in self._names:
            self._buffer[name].append(
                category if name == MEMBERSHIP_COLUMN else row.get(name))
        self.part.row_count += 1
        if self.part.row_count % _PART_BUFFER_ROWS == 0:
            self._flush()

    def _flush(self):
        import pyarrow as pa
        if not self._buffer[MEMBERSHIP_COLUMN]:
            return
        self._writer.write_table(
            pa.Table.from_pydict(self._buffer, schema=self.schema))
        self._buffer = {name: [] for name in self._names}

    def close(self):
        if self._writer is not None:
            self._flush()
            self._writer.close()
            self._writer = None


def _concatenate_partition(partition, columns, parts, source_formats):
    """Concatenate the ordered parts of one category into ONE Parquet file
    with a single header. Column types stay native when every contributing
    part is Parquet; any CSV contribution forces the lexical string type (CSV
    staging has no nulls, so a string type is the only faithful common one).
    Returns the total partition row count."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    schemas = []
    for part, (_order, is_parquet) in zip(parts, source_formats):
        if is_parquet and part.schema is not None:
            schemas.append(part.schema)
    if schemas:
        fields = {name: schemas[0].field(name).type for name in schemas[0].names}
    else:
        fields = {name: pa.string() for name in columns}
    fields[MEMBERSHIP_COLUMN] = pa.string()
    for part, (_order, is_parquet) in zip(parts, source_formats):
        if not is_parquet:
            # CSV contributes plain strings.
            for name in columns:
                if name in fields and fields[name] != pa.string():
                    fields[name] = pa.string()
        elif part.schema is not None:
            for name in part.schema.names:
                if name in fields and fields[name] != part.schema.field(name).type:
                    fields[name] = pa.string()
    target = pa.schema([pa.field(name, fields.get(name, pa.string()))
                        for name in columns])
    writer = pq.ParquetWriter(partition, target)
    try:
        for part in parts:
            if part.kind == "parquet":
                for segment in part.segments:
                    reader = pq.ParquetFile(segment)
                    try:
                        for batch in reader.iter_batches(
                                batch_size=_PART_BUFFER_ROWS):
                            arrays = []
                            for name in columns:
                                column = batch.column(
                                    batch.schema.get_field_index(name))
                                arrays.append(column.cast(fields[name])
                                              if not column.type.equals(fields[name])
                                              else column)
                            writer.write_batch(pa.RecordBatch.from_arrays(
                                arrays, schema=target))
                    finally:
                        reader.close()
            elif part.csv_path.is_file():
                with part.csv_path.open(encoding="utf-8-sig", newline="") as fh:
                    reader = csv.reader(fh)
                    next(reader, None)  # single header; part headers are skipped
                    buffer: list[list[str]] = []
                    for record in reader:
                        buffer.append(record)
                        if len(buffer) >= _PART_BUFFER_ROWS:
                            _write_csv_buffer(writer, buffer, columns, fields, target)
                            buffer = []
                    if buffer:
                        _write_csv_buffer(writer, buffer, columns, fields, target)
    finally:
        writer.close()
    return sum(part.row_count for part in parts)


def _write_csv_buffer(writer, records, columns, fields, target):
    import pyarrow as pa
    arrays = []
    for position, name in enumerate(columns):
        values = [record[position] for record in records]
        arrays.append(pa.array(values, type=fields.get(name, pa.string())))
    writer.write_batch(pa.RecordBatch.from_arrays(arrays, schema=target))


def parse_items(items_text, *, workspace_root, allowed_children=()):
    """Parse and structurally validate the explicit binding list (JSONL)."""
    if items_text is None or not items_text.strip():
        raise ValueError("--items - requires one JSON object per line on stdin")
    items = []
    seen_categories = set()
    for lineno, line in enumerate(items_text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            raw = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"items line {lineno} is not JSON: {exc}")
        if not isinstance(raw, dict):
            raise ValueError(f"items line {lineno} is not an object")
        category = raw.get("category")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"items line {lineno}: category key is required")
        if category in seen_categories:
            raise ValueError(f"items line {lineno}: duplicate category {category!r}")
        seen_categories.add(category)
        sources = raw.get("sources")
        if not isinstance(sources, list) or not sources:
            raise ValueError(f"items line {lineno}: sources must be a nonempty list")
        parsed_sources = []
        seen_paths = set()
        for position, source in enumerate(sources):
            if not isinstance(source, dict):
                raise ValueError(f"items line {lineno}: source {position} is not "
                                 f"an object")
            path = source.get("path")
            version = source.get("version")
            select = source.get("select")
            if not isinstance(path, str) or not path.strip():
                raise ValueError(f"items line {lineno}: source {position} needs a path")
            if not isinstance(version, str) or not version.strip():
                raise ValueError(f"items line {lineno}: source {position} needs an "
                                 f"explicit version")
            if path in seen_paths:
                # A repeated identical assignment inside one category is never
                # meaningful: it would double-count rows or hide an ordering
                # mistake, so it is refused rather than silently deduplicated.
                raise ValueError(f"items line {lineno}: source {position} repeats "
                                 f"the assignment of {path!r} in category "
                                 f"{category!r}; declare each source once")
            seen_paths.add(path)
            parsed_sources.append({"path": path, "version": version,
                                   "select": _parse_select(select, lineno, position)})
        references = raw.get("references")
        if not isinstance(references, list) or \
                not all(isinstance(x, str) and x.strip() for x in references):
            raise ValueError(f"items line {lineno}: references must be an explicit "
                             f"list of paths ([] when no references are intended)")
        if len(set(references)) != len(references):
            raise ValueError(f"items line {lineno}: references repeat a path; "
                             f"declare each reference once")
        rule_file = raw.get("rule_file")
        if rule_file is not None and (not isinstance(rule_file, str)
                                      or not rule_file.strip()):
            raise ValueError(f"items line {lineno}: rule_file must be a path or null")
        for key in raw:
            if key not in ("category", "sources", "references", "rule_file"):
                raise ValueError(f"items line {lineno}: unknown field {key!r}")
        items.append({"category": category, "sources": parsed_sources,
                      "references": references, "rule_file": rule_file})
    return items


def _parse_select(select, lineno, position):
    if select == "all":
        return {"kind": "all"}
    if isinstance(select, dict):
        field = select.get("field")
        value = select.get("value")
        if isinstance(field, str) and field.strip() and "value" in select:
            return {"kind": "field", "field": field, "value": value}
        column = select.get("ledger_column")
        category = select.get("ledger_category")
        if isinstance(column, str) and column.strip() and isinstance(category, str):
            return {"kind": "ledger", "column": column, "category": category}
    raise ValueError(f"items line {lineno}: source {position} select must be \"all\", "
                     f"{{field,value}} or {{ledger_column,ledger_category}}")


def _code_digest():
    """Identity of the actually executing code: a digest over every installed
    ``cleaning_core`` module file, so a changed wheel can never silently reuse
    recorded batch state."""
    import cleaning_core
    root = Path(cleaning_core.__file__).resolve().parent
    parts = [f"{p.relative_to(root).as_posix()}:{file_hash(p)}"
             for p in sorted(root.rglob("*.py"))]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


class Batch:
    """One batch over one bound workspace: plan, run, resume, status."""

    def __init__(self, workspace, *, batch_id, id_column, stages, chunk_size,
                 jobs, on_error, dedup_keep=None, items,
                 unrouted="reject", resume=False):
        self.workspace = workspace
        self.batch_id = batch_id
        self.id_column = id_column
        self.stages = list(stages)
        self.chunk_size = chunk_size
        self.jobs = jobs
        self.on_error = on_error
        self.dedup_keep = dedup_keep
        self.items = items
        self.unrouted = unrouted
        self.resume = resume
        self.state_dir = workspace.batch_state_dir(batch_id)
        # Scratch lives in ONE stable directory OUTSIDE both trees and
        # independent of TMPDIR, keyed by batch id and workspace so resume
        # finds compatible partitions again. The exclusive LOCK does NOT live
        # here: it is anchored in the per-batch state directory inside the
        # authorized workspace (see run), so contenders with a different
        # CLEANING_BATCH_SCRATCH_ROOT, HOME or TMPDIR meet the same lock.
        key = hashlib.sha256(f"{batch_id}|{workspace.root}".encode("utf-8")).hexdigest()[:16]
        base = os.environ.get("CLEANING_BATCH_SCRATCH_ROOT") \
            or str(Path.home() / ".cache")
        self.scratch = Path(base) / f"cleaning-batch-{key}"
        self.lock_path = self.state_dir / ".batch.lock"
        self.state_path = self.state_dir / "batch.json"
        # Per-process caches: each distinct source identity is validated,
        # hashed and header-read once per pass, never once per category.
        self._sha_cache = {}
        self._header_cache = {}
        self._ledger_cache = {}
        self._orphans_cache = {}
        self._ledger_index_cache = {}
        self._temp_index_dir = None
        # Files this batch created inside scratch; cleanup removes exactly
        # these while the lock is held and leaves everything else untouched.
        self._owned_scratch: set[Path] = set()
        # Unique per routing attempt: staged parts, partitions and indexes of
        # an earlier attempt (e.g. after a hard exit before state publication)
        # are never reopened, appended to or overwritten by a later one.
        self._attempt = os.urandom(6).hex()
        self._excluded = {}
        self._input_rows = {}
        self._completed = False
        self._route_failed = False

    # ------------------------------------------------------------- read helpers

    def _resolve_input(self, source):
        """Workspace-guarded resolution of one declared source (read-only)."""
        path = source["path"]
        nested = getattr(self.workspace, "_batch_children", ())
        parts = Path(path).parts
        if any(parts[:len(child.split("/"))] == tuple(child.split("/"))
               for child in nested):
            return self.workspace.validate_batch_input(path)
        return self.workspace.input(path)

    def _resolve_support(self, path, label):
        nested = getattr(self.workspace, "_batch_children", ())
        parts = Path(path).parts
        if any(parts[:len(child.split("/"))] == tuple(child.split("/"))
               for child in nested):
            return self.workspace.validate_batch_input(path)
        if label == "rule":
            return self.workspace.asset("rules", path)
        return self.workspace.validate("reference", path)

    def _identity_hash(self, resolved):
        key = str(resolved)
        if key not in self._sha_cache:
            self._sha_cache[key] = file_hash(resolved) \
                if Path(resolved).is_file() else None
        return self._sha_cache[key]

    def _source_header(self, declared_path):
        """Column names of a declared source (format-aware, read-only)."""
        if declared_path in self._header_cache:
            return self._header_cache[declared_path]
        resolved = self._resolve_input({"path": declared_path})
        if resolved.suffix.lower() in (".parquet", ".pq"):
            import pyarrow.parquet as pq
            value = pq.read_schema(resolved).names, resolved, True
        else:
            with resolved.open(encoding="utf-8-sig", newline="") as fh:
                value = next(csv.reader(fh), []), resolved, False
        self._header_cache[declared_path] = value
        return value

    def _validated_ledger(self, resolved):
        key = str(resolved)
        if key not in self._ledger_cache:
            self._ledger_cache[key] = \
                self.workspace.registered_membership_ledger(resolved,
                                                            id_column=self.id_column)
        return self._ledger_cache[key]

    def _ledger_orphans(self, resolved):
        key = str(resolved)
        if key not in self._orphans_cache:
            validated = self._validated_ledger(resolved)
            self._orphans_cache[key] = None if validated is None else \
                self.workspace.membership_ledger_orphans(
                    resolved, validated["path"], id_column=self.id_column)
        return self._orphans_cache[key]

    def _index_location(self, name):
        """Disk location for a shared index. During execution it lives in the
        private scratch (tracked as owned for cleanup); read-only planning
        must create nothing in any workspace or persistent cache, so it uses
        a private temporary directory instead."""
        if self.scratch.is_dir():
            path = self.scratch / name
            self._owned_scratch.add(path)
            return path
        if self._temp_index_dir is None:
            import tempfile
            self._temp_index_dir = tempfile.mkdtemp(prefix="cleaning-batch-index-")
        return Path(self._temp_index_dir) / name

    def _ledger_index(self, resolved, routings):
        """One streaming pass over a verified ledger builds a shared disk-backed
        membership index for every (column, category) routing of this source;
        lookups are bounded sqlite queries instead of population-sized ID sets
        in memory, and the index is shared across categories instead of
        re-reading the ledger per category."""
        key = str(resolved)
        needed = sorted({(s["column"], s["category"]) for _, _, s in routings
                         if s["kind"] == "ledger"})
        index = self._ledger_index_cache.get(key)
        if index is None:
            validated = self._validated_ledger(resolved)
            if validated is None:
                raise ValueError(
                    f"source {Path(resolved).name!r} declares a ledger selection "
                    f"but carries no verified registered memberships ledger")
            index = _LedgerMembershipIndex(
                self._index_location(
                    "ledger-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
                    + "-" + self._attempt + ".sqlite3"),
                Path(validated["path"]), needed, id_column=self.id_column)
            self._ledger_index_cache[key] = index
        return index

    def _close_ledger_indexes(self):
        for index in self._ledger_index_cache.values():
            index.close()
        self._ledger_index_cache.clear()
        if self._temp_index_dir is not None:
            shutil.rmtree(self._temp_index_dir, ignore_errors=True)
            self._temp_index_dir = None

    # ------------------------------------------------------------------ planning

    def plan(self):
        """Read-only plan: inputs, assignments, identities, outputs, blockers.

        Schema, selector fields, rules, references, versions, duplicate
        assignments, ambiguous routing (unrouted rows without explicit
        exclusion), ID types, reserved-column and output collisions are all
        validated before any child starts. Nothing is created.
        """
        blockers = []
        planned = []
        seen_outputs = {}
        declared = {}
        for item in self.items:
            category = item["category"]
            sources_out = []
            for source in item["sources"]:
                key = source["path"]
                declared.setdefault(key, []).append((category, source["version"]))
                if len(declared[key]) > 1 and declared[key][-1][1] != declared[key][0][1]:
                    blockers.append(
                        f"category {category!r}: source {key!r} declared with version "
                        f"{source['version']!r} but earlier as {declared[key][0][1]!r}; "
                        f"conflicting versions need explicit disambiguation")
                header = resolved = None
                is_parquet = False
                try:
                    header, resolved, is_parquet = self._source_header(key)
                except (OSError, ValueError) as exc:
                    blockers.append(f"category {category!r}: source {key!r}: {exc}")
                if header is not None:
                    if not resolved.is_file():
                        blockers.append(f"category {category!r}: source {key!r} "
                                        f"does not exist")
                    reserved = [c for c in RESERVED_COLUMNS if c in header]
                    if reserved:
                        blockers.append(f"category {category!r}: source {key!r} uses "
                                        f"reserved output column(s) {reserved}")
                    select = source["select"]
                    if select["kind"] == "field" and select["field"] not in header:
                        blockers.append(
                            f"category {category!r}: selector field "
                            f"{select['field']!r} is absent from source {key!r} "
                            f"columns {header}; a missing field is never an empty "
                            f"selection")
                    if select["kind"] == "ledger":
                        try:
                            validated = self._validated_ledger(resolved)
                            if validated is None:
                                blockers.append(
                                    f"category {category!r}: source {key!r} declares a "
                                    f"ledger selection but carries no verified "
                                    f"registered memberships ledger")
                            else:
                                orphans = self._ledger_orphans(resolved)
                                if orphans:
                                    blockers.append(
                                        f"category {category!r}: source {key!r} ledger "
                                        f"names ID(s) absent from the source "
                                        f"(e.g. {orphans})")
                        except (OSError, ValueError) as exc:
                            blockers.append(f"category {category!r}: source {key!r} "
                                            f"ledger: {exc}")
                    if is_parquet:
                        try:
                            import pyarrow.parquet as pq
                            import pyarrow as pa
                            schema = pq.read_schema(resolved)
                            id_type = schema.field(self.id_column).type
                            if not (pa.types.is_string(id_type)
                                    or pa.types.is_large_string(id_type)
                                    or pa.types.is_binary(id_type)):
                                blockers.append(
                                    f"category {category!r}: source {key!r} has a "
                                    f"non-string Parquet ID column {self.id_column!r}; "
                                    f"exact string identities are required")
                        except (OSError, ValueError, KeyError) as exc:
                            blockers.append(f"category {category!r}: source {key!r} "
                                            f"Parquet schema: {exc}")
                rule = None
                if item["rule_file"]:
                    try:
                        rule_path = self._resolve_support(item["rule_file"], "rule")
                        digest = file_hash(rule_path) if rule_path.is_file() else None
                        if digest is None:
                            blockers.append(f"category {category!r}: rule file "
                                            f"{item['rule_file']!r} does not exist")
                        else:
                            import yaml
                            value = yaml.safe_load(rule_path.read_text(encoding="utf-8"))
                            if not isinstance(value, dict) or \
                                    not isinstance(value.get("prefilter"), dict) or \
                                    not value["prefilter"].get("rules"):
                                blockers.append(
                                    f"category {category!r}: rule asset "
                                    f"{item['rule_file']!r} needs prefilter.rules")
                        rule = {"path": str(rule_path), "sha256": digest}
                    except (OSError, ValueError) as exc:
                        blockers.append(f"category {category!r}: rule file: {exc}")
                references = []
                for reference in item["references"]:
                    try:
                        ref_path = self._resolve_support(reference, "reference")
                        if not ref_path.is_file():
                            blockers.append(f"category {category!r}: reference "
                                            f"{reference!r} does not exist")
                        references.append({"path": str(ref_path),
                                           "sha256": file_hash(ref_path)
                                           if ref_path.is_file() else None})
                    except (OSError, ValueError) as exc:
                        blockers.append(f"category {category!r}: reference "
                                        f"{reference!r}: {exc}")
                sources_out.append({
                    "path": str(resolved) if resolved else source["path"],
                    "declared_path": key, "version": source["version"],
                    "select": source["select"],
                    "sha256": self._identity_hash(resolved)
                    if resolved is not None and resolved.is_file() else None})
            run_id = _opaque_run_id(self.batch_id, category, "run")
            output = str(self.workspace.root / "workbench" / "runs" / run_id /
                         "result.csv")
            if output in seen_outputs:
                blockers.append(f"output collision for category {category!r}")
            seen_outputs[output] = category
            effective = [s for s in ("prefilter", "dedup") if s in self.stages]
            if not item["rule_file"] and "prefilter" in effective:
                effective = [s for s in effective if s != "prefilter"]
            if not effective:
                effective = ["copy"]
            planned.append({"category": category, "sources": sources_out,
                            "references": item["references"],
                            "reference_identities": self._reference_identities(item),
                            "rule_file": item["rule_file"], "rule": rule,
                            "run_id": run_id, "output": output,
                            "effective_stages": effective})
        unsupported = [stage for stage in self.stages
                       if stage not in ("copy", "prefilter", "dedup")]
        if unsupported:
            blockers.append(f"unsupported stages: {unsupported}")
        if "dedup" in self.stages and "copy" in self.stages:
            blockers.append("accidental implicit copy alongside dedup; copy is "
                            "implied and must not be requested together")
        if "dedup" in self.stages and not self.dedup_keep:
            blockers.append("dedup requires an explicit --dedup-keep")
        if not isinstance(self.chunk_size, int) or isinstance(self.chunk_size, bool) \
                or self.chunk_size < 1 or not isinstance(self.jobs, int) \
                or self.jobs < 1:
            blockers.append("chunk-size and jobs must be positive integers")
        if self.on_error not in ("stop", "continue"):
            blockers.append("on-error must be stop or continue")
        # Plan and execution must agree: the same routing ambiguity the run
        # refuses is a blocker here, computed from the same shared scan.
        try:
            excluded = self._scan_excluded()
        except (OSError, ValueError) as exc:
            blockers.append(f"routing scan: {exc}")
            excluded = {}
        if excluded and self.unrouted != "exclude":
            blockers.append(
                f"unrouted input rows {excluded}: unknown routing values require "
                f"an explicit counted exclusion (--unrouted exclude)")
        identity = {"batch_id": self.batch_id, "owner": self.workspace.owner,
                    "id_column": self.id_column, "stages": self.stages,
                    "chunk_size": self.chunk_size, "jobs": self.jobs,
                    "on_error": self.on_error, "dedup_keep": self.dedup_keep,
                    "unrouted": self.unrouted,
                    "grants": sorted(getattr(self.workspace, "_batch_children", ())),
                    "code": _code_digest(),
                    "assets": {entry["category"]:
                               {"references": entry["reference_identities"],
                                "rule": entry["rule"]}
                               for entry in planned},
                    "ledgers": self._ledger_identities(planned),
                    "inputs": {source["declared_path"]: source["sha256"]
                               for entry in planned for source in entry["sources"]},
                    "items_sha256": hashlib.sha256(json.dumps(
                        self.items, sort_keys=True, ensure_ascii=False)
                        .encode("utf-8")).hexdigest()}
        return {"command": "batch", "owner": self.workspace.owner,
                "batch_id": self.batch_id, "items": planned,
                "stages": self.stages, "jobs": self.jobs,
                "chunk_size": self.chunk_size, "on_error": self.on_error,
                "unrouted": self.unrouted, "identity": identity,
                "state_dir": str(self.state_dir),
                "blockers": blockers, "executable": not blockers}

    def _ledger_identities(self, planned):
        """Producer/ledger identities for every ledger-selected source: the
        verified registration's ledger digest and producer digest are bound
        into the batch identity, so a re-registered or rewritten ledger can
        never silently pass resume or publication revalidation."""
        identities = {}
        for entry in planned:
            for source in entry["sources"]:
                if source["select"]["kind"] != "ledger" or not source["sha256"]:
                    continue
                try:
                    validated = self.workspace.registered_membership_ledger(
                        Path(source["path"]), id_column=self.id_column)
                except (OSError, ValueError):
                    validated = None
                identities[source["path"]] = {
                    "sha256": source["sha256"],
                    "ledger_sha256": (validated or {}).get("sha256"),
                    "producer_kind": (validated or {}).get("producer_kind"),
                    "producer_sha256": (validated or {}).get("producer_sha256"),
                }
        return identities

    def _reference_identities(self, item):
        identities = []
        for reference in item["references"]:
            try:
                ref_path = self._resolve_support(reference, "reference")
                identities.append({"path": str(ref_path),
                                   "sha256": file_hash(ref_path)
                                   if ref_path.is_file() else None})
            except (OSError, ValueError):
                continue
        return identities

    def _scan_excluded(self):
        """Count rows of every declared source that no declared routing select
        matches (read-only; shared caches make this one pass per source)."""
        excluded = {}
        try:
            for declared_path, routings in self._assignments().items():
                if any(select["kind"] == "all" for _, _, select in routings):
                    continue
                resolved = self._resolve_input({"path": declared_path})
                ledger_index = None
                if any(select["kind"] == "ledger" for _, _, select in routings):
                    ledger_index = self._ledger_index(resolved, routings)
                count = 0
                for row, exact_id in self._iter_rows(resolved, declared_path):
                    if not self._row_matched(row, exact_id, routings, ledger_index):
                        count += 1
                if count:
                    excluded[declared_path] = count
        finally:
            self._close_ledger_indexes()
        return excluded

    def _assignments(self):
        assignments = {}
        for item in self.items:
            for order_index, source in enumerate(item["sources"]):
                assignments.setdefault(source["path"], []).append(
                    (item["category"], order_index, source["select"]))
        return assignments

    @staticmethod
    def _row_matched(row, exact_id, routings, ledger_index):
        for category, _order, select in routings:
            if select["kind"] == "all" \
                    or (select["kind"] == "field" and
                        str(row.get(select["field"], "")) == str(select["value"])) \
                    or (select["kind"] == "ledger" and
                        ledger_index is not None and
                        ledger_index.contains(
                            (select["column"], select["category"]), exact_id)):
                return True
        return False

    def _iter_rows(self, resolved, declared_path):
        """Stream a source as ({column: value}, exact_id) pairs; Parquet is
        streamed row-group by row-group with native values and nulls kept,
        never loaded whole."""
        if Path(resolved).suffix.lower() in (".parquet", ".pq"):
            import pyarrow.parquet as pq
            reader = pq.ParquetFile(resolved)
            names = reader.schema_arrow.names
            for batch in reader.iter_batches(
                    batch_size=max(1000, self.chunk_size)):
                columns = {name: batch.column(i).to_pylist()
                           for i, name in enumerate(names)}
                for position in range(batch.num_rows):
                    row = {name: columns[name][position] for name in names}
                    yield row, row.get(self.id_column)
            return
        with Path(resolved).open(encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh, strict=True):
                yield row, row.get(self.id_column)

    # ------------------------------------------------------------------ routing

    def _route_partitions(self):
        """Shared scan: one pass per declared source; chunks dispatched to the
        categories that declared it; per-category source order preserved by
        per-(category, source) parts concatenated in declared order.

        Simultaneous open writers are bounded by ``_MAX_OPEN_WRITERS``
        regardless of category count: opening beyond the cap closes the least
        recently used writer (CSV reopens in append mode; Parquet finalizes a
        segment and continues in a new one), so exact per-part order is kept
        and an empty part still yields a well-formed empty partition. Parquet
        sources are staged as Parquet so nulls stay distinct from empty
        strings and native field types survive routing into rule evaluation;
        CSV sources stage as CSV (strings, no nulls, unchanged semantics).
        The final per-category partition is always Parquet with one header.
        Membership lookups go through the shared disk-backed ledger index."""
        self._excluded = {}
        self._input_rows = {}
        assignments = self._assignments()
        parts = {}
        for item in self.items:
            for order_index, _source in enumerate(item["sources"]):
                base = hashlib.sha256(
                    f"{item['category']}|{order_index}".encode("utf-8")).hexdigest()[:16]
                parts[(item["category"], order_index)] = \
                    _RoutedPart(self.scratch, base, self._owned_scratch,
                                self._attempt)
        from collections import OrderedDict
        writers: "OrderedDict[tuple, object]" = OrderedDict()
        header = None
        try:
            for declared_path, routings in assignments.items():
                resolved = self._resolve_input({"path": declared_path})
                ledger_index = None
                if any(select["kind"] == "ledger" for _, _, select in routings):
                    validated = self._validated_ledger(resolved)
                    if validated is None:
                        raise ValueError(
                            f"source {declared_path!r} declares a ledger selection but "
                            f"carries no verified registered memberships ledger")
                    orphans = self._ledger_orphans(resolved)
                    if orphans:
                        raise ValueError(
                            f"source {declared_path!r} registered ledger names ID(s) "
                            f"absent from the source (e.g. {orphans})")
                    ledger_index = self._ledger_index(resolved, routings)
                source_header, _resolved, is_parquet = \
                    self._source_header(declared_path)
                if header is None:
                    header = source_header
                elif source_header != header:
                    raise ValueError(
                        f"source {declared_path!r} columns {source_header} differ "
                        f"from the batch input columns {header}; conflicting source "
                        f"metadata is rejected before any dedup")
                arrow_schema = None
                if is_parquet:
                    import pyarrow.parquet as pq
                    arrow_schema = pq.read_schema(resolved)

                def writer_for(category, order_index):
                    writer = writers.get((category, order_index))
                    if writer is None:
                        writer = parts[(category, order_index)].writer(
                            arrow_schema, header or [])
                        writers[(category, order_index)] = writer
                        # Bound simultaneous writers independently of the
                        # number of categories: close the least recently used.
                        while len(writers) > _MAX_OPEN_WRITERS:
                            _lru, victim = writers.popitem(last=False)
                            victim.close()
                    writers.move_to_end((category, order_index))
                    return writer

                try:
                    for row, exact_id in self._iter_rows(resolved, declared_path):
                        if exact_id is None or \
                                (isinstance(exact_id, str) and not exact_id.strip()) \
                                or not isinstance(exact_id, str):
                            raise ValueError(
                                f"source {declared_path!r} row lacks a usable "
                                f"exact string ID in column {self.id_column!r}")
                        matched = False
                        for category, order_index, select in routings:
                            if select["kind"] == "all" \
                                    or (select["kind"] == "field" and
                                        str(row.get(select["field"], "")) ==
                                        str(select["value"])) \
                                    or (select["kind"] == "ledger" and
                                        ledger_index is not None and
                                        ledger_index.contains(
                                            (select["column"], select["category"]),
                                            exact_id)):
                                writer_for(category, order_index).write(
                                    row, category)
                                self._input_rows[(category, order_index)] = \
                                    self._input_rows.get((category, order_index), 0) + 1
                                matched = True
                        if not matched:
                            self._excluded[declared_path] = \
                                self._excluded.get(declared_path, 0) + 1
                finally:
                    # Writers are closed with their source: open count is
                    # bounded by one source's routings (and the global cap),
                    # not by the category count.
                    for key in [(c, o) for c, o, _ in routings]:
                        writer = writers.pop(key, None)
                        if writer is not None:
                            writer.close()
        finally:
            for writer in writers.values():
                try:
                    writer.close()
                except Exception:
                    pass
        if self._excluded and self.unrouted != "exclude":
            # Unknown routing values need an explicit, counted exclusion choice.
            raise ValueError(
                f"unrouted input rows {self._excluded}: unknown routing values "
                f"require an explicit counted exclusion (--unrouted exclude)")
        # Concatenate per category in the item's declared source order into
        # ONE Parquet partition (one header), then drop the per-source parts
        # (self-created scratch, no longer needed).
        partitions = {}
        columns = [*(header or []), MEMBERSHIP_COLUMN]
        for item in self.items:
            category = item["category"]
            partition = self.scratch / ("p-" + hashlib.sha256(
                category.encode("utf-8")).hexdigest()[:16]
                + "-" + self._attempt + ".parquet")
            self._owned_scratch.add(partition)
            rows = _concatenate_partition(
                partition, columns,
                [parts[(category, i)] for i in range(len(item["sources"]))],
                [(i, self._source_header(s["path"])[2])
                 for i, s in enumerate(item["sources"])])
            self._input_rows[("partition", category)] = rows
            partitions[category] = partition
        for part in parts.values():
            part.discard()
        return partitions

    def _remove_scratch(self):
        """Remove only the files this batch created, while the exclusive lock
        is held. The directory itself and any file this batch did not create
        (unrelated fixtures, other batches' state) are left byte-identical —
        a predictable scratch directory is never recursively removed."""
        # Close index databases first so owned files are not open on Windows.
        self._close_ledger_indexes()
        for path in list(self._owned_scratch):
            try:
                if path.is_file():
                    path.unlink()
            except OSError:
                pass
            self._owned_scratch.discard(path)

    def _revalidate(self, plan):
        """Fresh, cache-independent evidence under the lock: original input
        bytes, references, rules, producer/ledger identities and layout
        grants are re-derived from the actual files and compared against the
        validated plan. Returns mismatch descriptions; any mismatch forbids
        publishing success or rebinding recorded outputs."""
        identity = plan["identity"]
        problems = []
        grants = sorted(getattr(self.workspace, "_batch_children", ()))
        if grants != (identity.get("grants") or []):
            problems.append(f"layout grants changed: {grants} "
                            f"!= {identity.get('grants')}")
        if self.workspace.owner != identity.get("owner"):
            problems.append("workspace owner changed")
        for entry in plan["items"]:

            def _changed(label, path, recorded):
                fresh = file_hash(Path(path)) if Path(path).is_file() else None
                if fresh != recorded:
                    problems.append(f"{label} {path} changed since validation")
                    return True
                return False

            for source in entry["sources"]:
                _changed("source", source["path"], source["sha256"])
                if source["select"]["kind"] == "ledger":
                    try:
                        validated = self.workspace.registered_membership_ledger(
                            Path(source["path"]), id_column=self.id_column)
                    except (OSError, ValueError) as exc:
                        problems.append(
                            f"ledger for source {source['declared_path']!r}: {exc}")
                        continue
                    if validated is None:
                        problems.append(
                            f"source {source['declared_path']!r} lost its "
                            f"registered memberships ledger")
                    else:
                        recorded = (identity.get("ledgers") or {}).get(
                            source["path"]) or {}
                        fresh = {
                            "ledger_sha256": validated.get("sha256"),
                            "producer_kind": validated.get("producer_kind"),
                            "producer_sha256": validated.get("producer_sha256"),
                        }
                        for key, value in fresh.items():
                            if value != recorded.get(key):
                                problems.append(
                                    f"ledger identity {key} changed for source "
                                    f"{source['declared_path']!r}")
            for reference in entry["reference_identities"]:
                _changed("reference", reference["path"], reference["sha256"])
            if entry["rule"]:
                _changed("rule", entry["rule"]["path"], entry["rule"]["sha256"])
        return problems

    # ------------------------------------------------------------------ children

    def _child_config(self, category, input_path):
        import yaml
        item = next(x for x in self.items if x["category"] == category)
        stages = [s for s in ("prefilter", "dedup") if s in self.stages]
        if "prefilter" in stages and not item["rule_file"]:
            stages = [s for s in stages if s != "prefilter"]
        if not stages:
            stages = ["copy"]
        config = {"run_id": _opaque_run_id(self.batch_id, category, "run"),
                  "workspace_root": str(self.workspace.root),
                  "owner": self.workspace.owner,
                  "batch_input_dir": str(self.scratch),
                  "input": {"path": str(input_path), "id_column": self.id_column},
                  # The staged partition may be Parquet (native nulls and
                  # types); the child's final export stays the documented CSV.
                  "output": {"path": "result.csv"},
                  "stages": stages,
                  "execution": {"chunk_size": self.chunk_size}}
        if "prefilter" in stages and item["rule_file"]:
            rule_resolved = self._resolve_support(item["rule_file"], "rule")
            value = yaml.safe_load(rule_resolved.read_text(encoding="utf-8"))
            prefilter = {**value["prefilter"], "enabled": True}
            # A rule on the ledger category evaluates the SELECTED membership,
            # never the winning metadata row: fields named by a ledger select
            # column read the routed membership column instead.
            ledger_columns = sorted({s["select"]["column"]
                                     for s in item["sources"]
                                     if s["select"]["kind"] == "ledger"})
            if ledger_columns:
                prefilter["membership_columns"] = {
                    column: MEMBERSHIP_COLUMN for column in ledger_columns}
            config["prefilter"] = prefilter
        if "dedup" in stages:
            # Per-item validated references go to the ordinary dedup engine
            # with their file identities recorded.
            config["dedup"] = {"enabled": True, "id_column": self.id_column,
                               "references": [ref["path"] for ref in
                                              self._reference_identities(item)],
                               "keep": self.dedup_keep,
                               "category_columns": [MEMBERSHIP_COLUMN]}
        return config

    def _run_child(self, category, input_path, resume=False):
        from .runner import Pipeline
        pipeline = Pipeline(self._child_config(category, input_path),
                            base_dir=str(self.workspace.root),
                            trusted_scratch=self.scratch)
        return pipeline, pipeline.execute(resume=resume)

    # --------------------------------------------------------------------- run

    def run(self):
        """Execute (or resume) the batch. A blocked plan refuses without
        creating anything; a duplicate submission refuses under the same lock
        that decides execution. The exclusive lock is anchored in the
        per-batch state directory of the authorized workspace, so it is
        stable across changes of HOME, TMPDIR and CLEANING_BATCH_SCRATCH_ROOT
        and is never inside the disposable scratch it governs."""
        plan = self.plan()
        if not plan["executable"]:
            return {**plan, "status": "blocked", "categories": [],
                    "business_distinct_ids": 0, "partial": False,
                    "failed": {}, "executable": False}
        self._completed = False
        self._route_failed = False
        self.scratch.mkdir(parents=True, exist_ok=True)
        from ..common.atomic import file_lock
        try:
            with file_lock(self.lock_path, blocking=False):
                # State decisions, recovery, dispatch, publication and
                # cleanup all happen under this one lock.
                prior = self._load_state()
                try:
                    if prior is not None:
                        if not self.resume:
                            raise ValueError(
                                f"batch {self.batch_id!r} already exists; pass --resume "
                                f"to verify and reuse it (refusing to rewrite)")
                        result = self._verified_resume(prior, plan)
                    else:
                        result = self._execute(plan)
                finally:
                    # Owned-file cleanup happens while the lock is still
                    # held; unknown files are left byte-identical and the
                    # lock itself lives outside the scratch, never removed.
                    if self._completed or self._route_failed:
                        self._remove_scratch()
                return result
        finally:
            self._close_ledger_indexes()

    def _execute(self, plan):
        self.workspace.authorize_batch_inputs(self.scratch)
        try:
            partitions = self._route_partitions()
        except BaseException:
            self._route_failed = True
            raise
        children = {item["category"]: {"disposition": "pending"}
                    for item in self.items}
        self._publish_state("running", plan, children)
        results = {}
        failures = {}
        ordered = list(self.items)
        stop = False

        def job(category):
            pipeline = __import__("cleaning_core.pipeline.runner",
                                  fromlist=["Pipeline"]).Pipeline(
                self._child_config(category, partitions[category]),
                base_dir=str(self.workspace.root),
                trusted_scratch=self.scratch)
            return pipeline.execute()

        index = 0
        with ThreadPoolExecutor(max_workers=max(1, min(self.jobs, len(ordered)))) \
                as pool:
            pending = {}

            def submit_next():
                nonlocal index
                # Lazy scheduling: after a stop, no new task is queued.
                while index < len(ordered) and len(pending) < max(1, self.jobs) \
                        and not stop:
                    category = ordered[index]["category"]
                    pending[pool.submit(job, category)] = category
                    index += 1

            submit_next()
            while pending:
                done = None
                for future in list(pending):
                    if future.done():
                        done = future
                        break
                if done is None:
                    import time
                    time.sleep(0.01)
                    continue
                category = pending.pop(done)
                try:
                    manifest = done.result()
                    if manifest.get("status") != "completed":
                        failures[category] = ("child run status: "
                                              + str(manifest.get("status")))
                        if self.on_error == "stop":
                            stop = True
                    else:
                        results[category] = manifest
                except Exception as exc:  # noqa: BLE001 - reported per job
                    failures[category] = f"{type(exc).__name__}: {exc}"
                    if self.on_error == "stop":
                        stop = True
                children[category] = self._child_disposition(category, results,
                                                             failures)
                # Each settled child updates the recoverable state atomically:
                # a hard exit after child A leaves A's disposition recorded.
                self._publish_state("running", plan, children,
                                    excluded=self._excluded)
                if not stop:
                    submit_next()
        # Fresh evidence under the lock before any success is published: the
        # original inputs, references, rules, producer/ledger identities and
        # grants must still match the validated plan. A mismatch fails the
        # batch nonzero without publishing completed state, overwriting
        # completed work or rebinding recorded outputs to changed bytes.
        drift = self._revalidate(plan)
        if drift:
            failures["validation"] = "; ".join(drift)
        summary = self._aggregate(results, failures, partitions, plan)
        if summary["status"] == "completed":
            self._publish_state("completed", plan, children,
                                excluded=self._excluded, summary=summary)
            self._completed = True
        return summary

    def _child_disposition(self, category, results, failures):
        if category in results:
            manifest = results[category]
            artifact = (manifest.get("artifacts") or {}).get("result") or {}
            return {"disposition": "completed", "output": artifact.get("path"),
                    "sha256": artifact.get("sha256"), "failed": None}
        return {"disposition": "failed", "output": None, "sha256": None,
                "failed": failures.get(category)}

    def _load_state(self):
        if not self.state_path.is_file():
            return None
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            # Corrupt state is never treated as absent: reuse would run
            # children under an unverified identity.
            raise ValueError(
                f"batch {self.batch_id!r} state at {self.state_path} is corrupt "
                f"({exc}); it is never treated as absent — resolve or remove it "
                f"explicitly before running")

    def _verify_child(self, category, entry, child_state):
        """Verify one recorded child against its manifest and artifacts.
        Returns the verified manifest, or (None, reason)."""
        manifest_path = (self.workspace.root / "workbench" / "runs" /
                         entry["run_id"] / ".state" / "manifest.json")
        if not manifest_path.is_file():
            return None, "no child manifest"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return None, f"unreadable child manifest: {exc}"
        if manifest.get("status") != "completed":
            return None, None  # not a verdict: may be resumable
        artifacts = manifest.get("artifacts") or {}
        result = artifacts.get("result") or {}
        for artifact in artifacts.values():
            path = Path(artifact.get("path") or "")
            if not path.is_file() or file_hash(path) != artifact.get("sha256"):
                return None, "recorded output changed"
        if child_state and child_state.get("sha256") and \
                child_state.get("sha256") != result.get("sha256"):
            return None, "recorded output changed"
        return manifest, None

    def _verified_resume(self, prior, plan):
        """Verify the persisted identity under the lock; reuse verified work
        byte- and mtime-identically; reconcile completed children the parent
        missed; resume only compatible interrupted children."""
        identity = prior.get("identity") or {}
        current = plan["identity"]
        mismatches = [key for key in current
                      if key != "batch_id" and identity.get(key) != current[key]]
        if mismatches:
            # Changed identities are refused with no writes; the plan is never
            # re-run at publish time to bless changed input.
            return {**plan, "status": "blocked", "categories": [],
                    "business_distinct_ids": 0, "partial": True,
                    "failed": {"resume": "identity changed: "
                               + ", ".join(sorted(mismatches))},
                    "executable": False}
        recorded = prior.get("children") or {}
        if prior.get("status") == "completed":
            failures = {}
            for entry in plan["items"]:
                category = entry["category"]
                manifest, reason = self._verify_child(
                    category, entry, recorded.get(category) or {})
                if manifest is None:
                    failures[category] = reason or "child unverifiable"
            if failures:
                return {**plan, "status": "blocked", "categories": [],
                        "business_distinct_ids": 0, "partial": True,
                        "failed": failures, "executable": False}
            drift = self._revalidate(plan)
            if drift:
                return {**plan, "status": "blocked", "categories": [],
                        "business_distinct_ids": 0, "partial": True,
                        "failed": {"resume": "; ".join(drift)},
                        "executable": False}
            # A verified completed resume is a validated no-op: the recorded
            # summary (counts and exclusions included) is returned untouched,
            # so contents and modification times are preserved exactly.
            self._completed = True
            return prior.get("summary") or prior
        # Running or failed prior state: reconcile from verified child
        # manifests, reuse completed work, resume compatible interrupted
        # children, start untouched children normally.
        results = {}
        failures = {}
        needs_work = []
        for entry in plan["items"]:
            category = entry["category"]
            child_state = recorded.get(category) or {}
            manifest, reason = self._verify_child(category, entry, child_state)
            if manifest is not None:
                results[category] = manifest
                continue
            if reason:
                # A recorded-completed child without a verifiable manifest is
                # a refusal; a never-started child starts normally.
                if child_state.get("disposition") != "completed" \
                        and reason == "no child manifest":
                    needs_work.append((category, "fresh"))
                else:
                    failures[category] = reason
                continue
            manifest_path = (self.workspace.root / "workbench" / "runs" /
                             entry["run_id"] / ".state" / "manifest.json")
            if manifest_path.is_file():
                needs_work.append((category, "resume"))
            else:
                needs_work.append((category, "fresh"))
        excluded = prior.get("excluded_unrouted_rows") or {}
        if not needs_work:
            # The parent missed only the final publication: every child is
            # verified complete, so finish from the recorded observations.
            drift = self._revalidate(plan)
            if drift:
                return {**plan, "status": "blocked", "categories": [],
                        "business_distinct_ids": 0, "partial": True,
                        "failed": {"resume": "; ".join(drift)},
                        "executable": False}
            self._excluded = dict(excluded)
            partitions = {entry["category"]: None for entry in plan["items"]}
            summary = self._aggregate(results, failures, partitions, plan,
                                      from_state=prior)
            if summary["status"] == "completed":
                self._publish_state("completed", plan,
                                    {entry["category"]: self._child_disposition(
                                        entry["category"], results, failures)
                                     for entry in plan["items"]},
                                    excluded=excluded, summary=summary)
                self._completed = True
            return summary
        self.workspace.authorize_batch_inputs(self.scratch)
        try:
            partitions = self._route_partitions()
        except BaseException:
            self._route_failed = True
            raise
        self._excluded = dict(self._excluded) or dict(excluded)
        children = dict(recorded)
        for category, mode in needs_work:
            entry = next(x for x in plan["items"] if x["category"] == category)
            partition = partitions[category]
            manifest_path = (self.workspace.root / "workbench" / "runs" /
                             entry["run_id"] / ".state" / "manifest.json")
            try:
                if mode == "resume":
                    recorded_input = json.loads(manifest_path.read_text(
                        encoding="utf-8")).get("input") or {}
                    expected = recorded_input.get("sha256")
                    actual = file_hash(partition) if partition is not None \
                        and Path(partition).is_file() else None
                    if actual is None or (expected is not None
                                          and actual != expected):
                        failures[category] = ("child input changed or missing; "
                                              "incompatible resume")
                        children[category] = {"disposition": "failed",
                                              "output": None, "sha256": None,
                                              "failed": failures[category]}
                        continue
                    _pipeline, manifest = self._run_child(category, partition,
                                                          resume=True)
                else:
                    _pipeline, manifest = self._run_child(category, partition)
            except Exception as exc:  # noqa: BLE001 - reported per category
                manifest = {"status": f"{type(exc).__name__}: {exc}"}
            if manifest.get("status") == "completed":
                results[category] = manifest
                failures.pop(category, None)
            else:
                failures[category] = ("child run status: "
                                      + str(manifest.get("status")))
            children[category] = self._child_disposition(category, results,
                                                         failures)
            self._publish_state("running", plan, children,
                                excluded=self._excluded)
        drift = self._revalidate(plan)
        if drift:
            failures["validation"] = "; ".join(drift)
        summary = self._aggregate(results, failures, partitions, plan)
        if summary["status"] == "completed":
            self._publish_state("completed", plan, children,
                                excluded=self._excluded, summary=summary)
            self._completed = True
        return summary

    # --------------------------------------------------------------- aggregation

    def _aggregate(self, results, failures, partitions, plan, from_state=None):
        """Overlap-aware summary derived from actual final output rows, with
        distinct counting disk-backed (sqlite in the private scratch), so
        memory stays bounded for whole-population outputs. Only verified
        artifacts are ever counted."""
        categories = []
        db_path = self.scratch / "aggregate-distinct.sqlite3"
        if db_path.exists():
            db_path.unlink()
        db = sqlite3.connect(str(db_path))
        try:
            db.execute("CREATE TABLE pairs (id TEXT, category TEXT)")
            for item in self.items:
                category = item["category"]
                entry = {"category": category,
                         "effective_stages":
                             next((p["effective_stages"] for p in plan["items"]
                                   if p["category"] == category), None),
                         "input_rows": self._input_rows.get(("partition", category)),
                         "retained": 0, "unique_ids": 0,
                         "memberships": 0, "output": None, "failed": None}
                manifest = results.get(category)
                if manifest is not None:
                    entry["output"] = str(Path(manifest["artifacts"]["result"]["path"]))
                elif from_state is not None:
                    child = (from_state.get("children") or {}).get(category) or {}
                    entry["output"] = child.get("output")
                output_path = Path(entry["output"]) if entry["output"] else None
                verified = False
                if manifest is not None:
                    artifact = (manifest.get("artifacts") or {}).get("result") or {}
                    verified = output_path is not None and output_path.is_file() \
                        and file_hash(output_path) == artifact.get("sha256")
                    if not verified:
                        entry["failed"] = entry["failed"] or \
                            "output artifact missing or altered; not counted"
                elif from_state is not None:
                    child = (from_state.get("children") or {}).get(category) or {}
                    recorded_sha = child.get("sha256")
                    verified = output_path is not None and output_path.is_file() \
                        and (not recorded_sha
                             or file_hash(output_path) == recorded_sha)
                if verified and output_path.stat().st_size > 0:
                    rows = 0

                    def pair_rows(path=output_path, name=category):
                        nonlocal rows
                        with path.open(encoding="utf-8-sig", newline="") as fh:
                            for row in csv.DictReader(fh):
                                rows += 1
                                yield (row.get(self.id_column), name)

                    db.executemany("INSERT INTO pairs VALUES (?,?)", pair_rows())
                    entry["retained"] = rows
                    entry["unique_ids"] = db.execute(
                        "SELECT COUNT(DISTINCT id) FROM pairs WHERE category=?",
                        (category,)).fetchone()[0]
                    entry["memberships"] = entry["unique_ids"]
                entry["failed"] = failures.get(category) or entry["failed"]
                if entry["failed"] is None and results.get(category) is None \
                        and from_state is not None:
                    child = (from_state.get("children") or {}).get(category) or {}
                    if child.get("failed"):
                        entry["failed"] = child["failed"]
                categories.append(entry)
            business_ids = db.execute(
                "SELECT COUNT(DISTINCT id) FROM pairs").fetchone()[0]
        finally:
            db.close()
            db_path.unlink(missing_ok=True)
        complete = not failures and all(c["failed"] is None for c in categories)
        return {"command": "batch", "owner": self.workspace.owner,
                "batch_id": self.batch_id,
                "status": "completed" if complete else "failed",
                "stages": self.stages, "categories": categories,
                "business_distinct_ids": business_ids,
                "excluded_unrouted_rows": dict(
                    getattr(self, "_excluded", {}) or {}),
                "failed": dict(failures), "partial": not complete,
                "executable": plan["executable"]}

    def _publish_state(self, status, plan, children, *, excluded=None,
                       summary=None):
        """Atomic, recoverable state: an immutable identity, per-child
        disposition and output references, published after successful
        validation and before dispatch, updated as each child settles."""
        self.state_dir.mkdir(parents=True, exist_ok=True)
        state = {"batch_id": self.batch_id, "owner": self.workspace.owner,
                 "identity": plan["identity"], "status": status,
                 "sources": [{"path": s["path"], "sha256": s["sha256"],
                              "version": s["version"]}
                             for entry in plan["items"]
                             for s in entry["sources"]],
                 "children": children,
                 "excluded_unrouted_rows": dict(excluded or {}),
                 "input_rows": {item["category"]: self._input_rows.get(
                     ("partition", item["category"])) for item in self.items},
                 "summary": summary}
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        os.replace(tmp, self.state_path)

    def status(self):
        """Read-only status from the minimal batch record; creates nothing.
        Corrupt state is reported, never treated as not started."""
        if not self.state_path.is_file():
            return {"command": "batch-status", "batch_id": self.batch_id,
                    "owner": self.workspace.owner, "status": "not_started"}
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return {"command": "batch-status", "batch_id": self.batch_id,
                    "owner": self.workspace.owner, "status": "state_unreadable",
                    "error": str(exc)}
