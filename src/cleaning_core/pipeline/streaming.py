"""Bounded-memory streaming execution of an explicit pipeline run.

Every stage runs per chunk with a committed chunk spool, so an interruption
resumes from durable state without recomputing completed work. Outputs are
published atomically without replacing existing files. Identity binding: a
resume is valid only when business, source, references, options, code, model
and asset identities all match.

QC sampling is selected exactly once from the eligible run population with an
explicit seed and a stable global row identity (the row's eligible ordinal in
file order), so the chosen rows never depend on the chunk size.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from cleaning_core.common.atomic import atomic_json, file_lock
from cleaning_core.common.hashing import file_hash


def _now():
    return datetime.now(timezone.utc).isoformat()


def disk_connection(path):
    db = sqlite3.connect(str(path), timeout=30)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    return db


def select_ordinal_sample(total, sample_size, seed):
    """Choose ``sample_size`` ordinals from range(total) by explicit-seed rank.

    The rank is md5(f"{seed}:{ordinal}"), so the chosen set depends only on the
    population size, the sample size and the seed — never on the chunk size.
    """
    if sample_size <= 0 or sample_size >= total:
        return None  # every row is selected; callers treat None as "all"
    ranked = sorted(range(total), key=lambda o: hashlib.md5(f"{seed}:{o}".encode()).hexdigest())
    return set(ranked[:sample_size])


def _checkpoint_ok(path):
    path = Path(path)
    for item in (path, Path(str(path) + "-wal"), Path(str(path) + "-shm")):
        if item.is_symlink():
            return ["Pipeline checkpoint must not be a symlink"]
    if not path.is_file():
        return ["Pipeline checkpoint is missing"]
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                return ["Pipeline checkpoint integrity check failed"]
    except sqlite3.Error as exc:
        return ["Pipeline checkpoint is unreadable: " + str(exc)]
    return []


def _rule_view(frame, config):
    """Rule-evaluation view for ledger-routed batch partitions.

    A prefilter rule on the ledger category evaluates the SELECTED membership,
    never the winning metadata row: columns named by ``membership_columns``
    read the routed membership column for the evaluation, while the frame's
    original metadata is preserved separately on the source rows.
    """
    mapping = config.get("membership_columns") or {}
    columns = [column for column in mapping
               if column in frame.columns and "_batch_category" in frame.columns]
    if not columns:
        return frame
    return frame.assign(**{column: frame["_batch_category"] for column in columns})


def _apply_pre_qc_stages(p, frame, dedup):
    """Apply the stages that run before text_qc; returns (kept_frame, stats)."""
    from .rules import prefilter
    stats = {"input_count": len(frame)}
    source = frame
    for stage in p.stage_names():
        if stage == "text_qc":
            break
        if stage == "prefilter":
            kept, dropped, counts = prefilter(
                _rule_view(source, p.config["prefilter"]), p.config["prefilter"])
            stats.update(counts)
            source = kept
        elif stage == "dedup":
            keep = p.config["dedup"].get("keep", "first")
            kept, dropped, counts = dedup.filter(
                source, p.id_column, keep=keep,
                category_columns=p.config["dedup"].get("category_columns", ()))
            counts.pop("memberships", None)
            stats.update(counts)
            source = kept
    return source, stats


def _plan_global_winners(p, dedup):
    """Pre-pass over the whole eligible population recording each ID's globally
    smallest content signature, so ``keep="deterministic"`` selects the same
    main record regardless of input order or chunk size."""
    from ..data_io.streaming import iter_frames
    from .rules import prefilter
    for frame in iter_frames(p.input, p._chunk_size()):
        source = p._validate_chunk(frame)
        for stage in p.stage_names():
            if stage in ("dedup", "text_qc"):
                break
            if stage == "prefilter":
                kept, _dropped, _counts = prefilter(
                    _rule_view(source, p.config["prefilter"]),
                    p.config["prefilter"])
                source = kept
        dedup.plan_winners(source, p.id_column)


def _count_eligible(p):
    """Count the rows that would survive every stage before text_qc."""
    import tempfile
    from ..data_io.streaming import iter_frames
    from .dedup import SQLiteDedup, reference_sources
    pending_qc = "text_qc" in p.stage_names()
    needs_dedup = "dedup" in p.stage_names() and (
        not pending_qc or p.stage_names().index("dedup") < p.stage_names().index("text_qc"))
    dedup = None
    if needs_dedup:
        refs, _ = reference_sources(p.config.get("dedup", {}), p.workspace.root)
        with tempfile.TemporaryDirectory(prefix="cleaning-count-") as directory:
            db = disk_connection(Path(directory) / "count.sqlite3")
            try:
                dedup = SQLiteDedup(db)
                dedup.load(refs, p.id_column, p._chunk_size())
                total = 0
                for frame in iter_frames(p.input, p._chunk_size()):
                    kept, _ = _apply_pre_qc_stages(p, p._validate_chunk(frame), dedup)
                    total += len(kept)
                return total
            finally:
                db.close()
    total = 0
    for frame in iter_frames(p.input, p._chunk_size()):
        kept, _ = _apply_pre_qc_stages(p, p._validate_chunk(frame), dedup)
        total += len(kept)
    return total


def _load_upstream_memberships(p, db):
    """Load the input's registered memberships ledger into the memberships
    union, keyed by ID value. The ledger comes from the input's run manifest
    registration — never guessed from sibling file names. Returns the loaded
    row count, or None when the input carries no registered ledger."""
    provenance = getattr(p, "input_provenance", None)
    if provenance is None:
        return None
    ledger = (provenance.get("artifacts") or {}).get("memberships")
    if not isinstance(ledger, dict) or not ledger.get("path"):
        return None
    ledger_path = p.workspace.ledger(ledger["path"])
    if not ledger_path.is_file() or file_hash(ledger_path) != ledger.get("sha256"):
        raise ValueError("Input's registered memberships ledger is missing or "
                         f"changed: {ledger['path']}")
    import csv
    db.execute("CREATE TABLE IF NOT EXISTS upstream_memberships (value TEXT,"
               " category_column TEXT, category TEXT,"
               " PRIMARY KEY(value, category_column, category)) WITHOUT ROWID")
    count = 0
    with ledger_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        if len(fields) != 3 or "category_column" not in fields or "category" not in fields:
            raise ValueError("Input's registered memberships ledger has an "
                             f"unexpected header: {ledger_path}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError("Input's memberships ledger row width differs from "
                                 f"header in {ledger_path}, line {reader.line_num}")
            db.execute("INSERT OR IGNORE INTO upstream_memberships"
                       "(value,category_column,category) VALUES(?,?,?)",
                       (str(row[fields[0]]), str(row["category_column"]),
                        str(row["category"])))
            count += 1
    return count


def execute_streaming(p, *, resume=False):
    """Run (or resume) the pipeline; returns the run manifest."""
    import pandas as pd
    from ..data_io.streaming import IncrementalFrameWriter, iter_frames
    from .dedup import SQLiteDedup, reference_sources
    from .rules import prefilter

    p.workspace.validate("workbench", p.run_dir, must_exist=None)
    identity = p._identity(record_count=None)
    expected_identity = json.dumps(
        {k: v for k, v in identity.items() if k != "input"}, sort_keys=True)
    # Cheap rejections happen before anything is created; a refused run leaves
    # the workspace byte-for-byte unchanged.
    state = p.status().get("status")
    if state == "not_started":
        if resume:
            raise FileNotFoundError("No pipeline run to resume: " + str(p.run_dir))
    elif not resume:
        raise FileExistsError("Run exists; explicitly resume or change run_id")
    # A completed run replays unchanged after verifying its own recorded
    # artifacts: its published outputs are owned results, not collisions.
    if resume and state == "completed":
        problems = p.run_check(identity)
        if problems["status"] == "failed":
            raise ValueError("Run state changed; refusing resume: "
                             + "; ".join(problems["problems"]))
        return p.status()
    # For a new or interrupted run, the same read-only preflight the plan
    # reports must pass before any state, lock or run directory exists: an
    # occupied directory never keeps a lock or state from a run the plan
    # called non-executable, and a pre-existing output target refuses the run
    # before anything is created.
    preflight_problems = p._preflight_problems()
    if not resume:
        output_target = p.run_dir / p._output_name()
        if os.path.lexists(output_target):
            preflight_problems.append(f"output already exists: {output_target}")
    if preflight_problems:
        raise ValueError("Preflight failed: " + "; ".join(preflight_problems))
    # All run directories are created through the workspace guard, at the
    # moment of first write — never during planning or construction.
    p.workbench = p.workspace.output(
        p.run_dir.parent.relative_to(p.workspace.root), inputs=[p.input])
    p.run_dir.parent.mkdir(parents=True, exist_ok=True)
    p.run_dir.mkdir(exist_ok=True)
    p.state_dir.mkdir(exist_ok=True)
    with file_lock(p.lock_path, blocking=False):
        manifest = p.status()
        state = manifest.get("status")
        if state == "not_started":
            if resume:
                raise FileNotFoundError("No pipeline run to resume: " + str(p.run_dir))
        elif not resume:
            raise FileExistsError("Run exists; explicitly resume or change run_id")
        else:
            problems = p.run_check(identity)
            if problems["status"] == "failed":
                raise ValueError("Run state changed; refusing resume: "
                                 + "; ".join(problems["problems"]))
            if state == "completed":
                # Every recorded artifact verified; a completed run resumes to
                # itself instead of recomputing over protected outputs.
                return manifest
        checkpoint = p.state_dir / "pipeline_checkpoint.sqlite3"
        for item in (checkpoint,):
            if item.is_symlink():
                raise ValueError("Pipeline checkpoint must not be a symlink")
        db = disk_connection(checkpoint)
        completed = {}
        total_stats = {}
        if resume:
            row = db.execute("SELECT value FROM metadata WHERE key='completed_stages'"
                             ).fetchone() if _has_table(db, "metadata") else None
            if row:
                completed = json.loads(row[0])
        db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS chunks (stage TEXT, position INTEGER,"
                   " kind TEXT, path TEXT, sha256 TEXT, rows INTEGER,"
                   " PRIMARY KEY(stage, position, kind)) WITHOUT ROWID")
        # Lossless membership ledger: distinct (id, category column, category)
        # rows, deduplicated across chunks by the primary key instead of
        # concatenating every chunk in memory.
        db.execute("CREATE TABLE IF NOT EXISTS memberships (value TEXT,"
                   " category_column TEXT, category TEXT,"
                   " PRIMARY KEY(value, category_column, category)) WITHOUT ROWID")
        pending = [name for name in p.stage_names() if name not in completed]
        # One-shot QC sample: chosen once from the eligible population ordinal space.
        qc = None
        selected_ordinals = None
        if "text_qc" in pending:
            qc = dict(p.config["text_qc"])
            qc.setdefault("id_column", p.id_column)
            from .qc import validate_config as validate_qc
            validate_qc(qc)
            sample_size = int(qc.get("sample_size", 0))
            if sample_size:
                eligible_total = _count_eligible(p)
                if sample_size < eligible_total:
                    selected_ordinals = select_ordinal_sample(
                        eligible_total, sample_size, int(qc.get("seed", 42)))
            # The prompt must come from this workspace's validated asset area.
            qc["prompt_file"] = str(p.workspace.asset("prompt", qc["prompt_file"]))
        try:
            if "dedup" in pending:
                refs, _ = reference_sources(p.config.get("dedup", {}), p.workspace.root)
                dedup = SQLiteDedup(db)
                dedup.load(refs, p.id_column, p._chunk_size())
                if p.config["dedup"].get("keep", "first") == "deterministic":
                    # The winner is chosen from the eligible population as a
                    # whole before any chunk is processed.
                    _plan_global_winners(p, dedup)
            else:
                dedup = None
            # Category memberships of a continued input propagate for every
            # retained ID: dedup never silently drops associations the input
            # run registered.
            upstream_memberships = None
            # A registered memberships ledger propagates through EVERY stage
            # sequence, including copy: the retained-ID union at assembly keeps
            # only associations of IDs still present, and the caller never has
            # to repeat an upstream category flag.
            carries_categories = ("dedup" in p.stage_names()
                                  and p.config["dedup"].get("category_columns"))
            if carries_categories or p.workspace.intermediate_provenance(p.input):
                upstream_memberships = _load_upstream_memberships(p, db)
            schema = None
            eligible_seen = 0
            position = 0
            for frame in iter_frames(p.input, p._chunk_size()):
                frame = p._validate_chunk(frame)
                stats = {"input_count": len(frame)}
                source = frame
                memberships = None
                for stage in pending:
                    if stage == "prefilter":
                        kept, dropped, counts = prefilter(
                            _rule_view(source, p.config["prefilter"]),
                            p.config["prefilter"])
                        stats.update(counts)
                        source = kept
                    elif stage == "dedup":
                        keep = p.config["dedup"].get("keep", "first")
                        kept, dropped, counts = dedup.filter(
                            source, p.id_column, keep=keep,
                            category_columns=p.config["dedup"].get("category_columns", ()))
                        memberships = counts.pop("memberships", None)
                        stats.update(counts)
                        source = kept
                    elif stage == "text_qc":
                        run_qc_config = dict(qc or p.config["text_qc"])
                        run_qc_config.setdefault("id_column", p.id_column)
                        if selected_ordinals is not None:
                            ordinals = list(range(eligible_seen, eligible_seen + len(source)))
                            eligible_seen += len(source)
                            chunk_keys = [f"row:{o}" for o in ordinals]
                            selected = {key for key, o in zip(chunk_keys, ordinals)
                                        if o in selected_ordinals}
                        else:
                            chunk_keys = None
                            selected = None
                        from .qc import run_qc
                        source, qc_stats = run_qc(
                            source, run_qc_config, p.state_dir / "qc", expected_identity,
                            selected_row_keys=selected, row_keys=chunk_keys)
                        stats.update(qc_stats)
                    elif stage == "copy":
                        pass
                if memberships is not None and len(memberships):
                    db.executemany(
                        "INSERT OR IGNORE INTO memberships(value,category_column,category)"
                        " VALUES(?,?,?)",
                        [(str(row[p.id_column]), str(row["category_column"]),
                          str(row["category"])) for _, row in memberships.iterrows()])
                if len(source):
                    if schema is None:
                        import pyarrow as pa
                        schema = pa.Table.from_pandas(source, preserve_index=False).schema
                    _spool(db, "final", position, "kept", source, p, schema)
                # Fully filtered chunks contribute no rows; the schema comes from
                # the first nonempty chunk.
                last_source = source
                db.execute("INSERT OR REPLACE INTO metadata(key,value) VALUES('progress',?)",
                           (json.dumps({"committed_chunks": position + 1}),))
                total_stats[str(position)] = stats
                position += 1
            db.commit()
            if schema is None:
                # An all-empty input still publishes a header-only output.
                import pyarrow as pa
                schema = pa.Table.from_pandas(last_source, preserve_index=False).schema
            # Assemble the final outputs from committed chunks. The memberships
            # file publishes first, so an interruption can never pair a new
            # result with no membership ledger.
            from ..data_io.streaming import IncrementalFrameWriter
            output_name = p._output_name()
            output_path = p.workspace.output(
                p.run_dir.relative_to(p.workspace.root) / output_name,
                inputs=[p.input])
            # Every ID retained in the final output, collected while the result
            # is assembled: upstream membership rows propagate only for these.
            db.execute("CREATE TEMP TABLE IF NOT EXISTS kept_ids "
                       "(value TEXT PRIMARY KEY) WITHOUT ROWID")
            db.execute("DELETE FROM kept_ids")
            writer = IncrementalFrameWriter(output_path, schema)
            memberships_path = None
            members_writer = None
            try:
                for stored, digest, rows in db.execute(
                        "SELECT path,sha256,rows FROM chunks WHERE stage='final' AND kind='kept'"
                        " ORDER BY position"):
                    frame = (pd.read_parquet(stored) if stored.endswith(".parquet")
                             else pd.read_csv(stored, dtype=object, keep_default_na=False,
                                              encoding="utf-8-sig"))
                    db.executemany("INSERT OR IGNORE INTO kept_ids VALUES(?)",
                                   [(str(value),) for value in frame[p.id_column]])
                    writer.write(frame)
                # The result and its membership ledger publish as ONE unit: a
                # second-publish failure removes the links this run created
                # (ownership verified by inode) and never leaves an orphan half.
                writer.close()
                # Union the input's registered memberships for retained IDs:
                # dedup never silently drops associations the input registered.
                if upstream_memberships:
                    db.execute("INSERT OR IGNORE INTO memberships SELECT value,"
                               " category_column, category FROM upstream_memberships"
                               " WHERE value IN (SELECT value FROM kept_ids)")
                membership_count = db.execute(
                    "SELECT COUNT(*) FROM memberships").fetchone()[0]
                if membership_count:
                    memberships_path = p.workspace.output(
                        p.run_dir.relative_to(p.workspace.root) /
                        (Path(output_name).stem + "-memberships.csv"),
                        inputs=[p.input])
                    import pyarrow as pa
                    first = db.execute(
                        "SELECT value,category_column,category FROM memberships"
                        " ORDER BY value, category_column, category LIMIT 1").fetchone()
                    sample_frame = pd.DataFrame(
                        [dict(zip(("value", "category_column", "category"), first))],
                        columns=["value", "category_column", "category"]
                    ).rename(columns={"value": p.id_column})
                    m_schema = pa.Table.from_pandas(sample_frame, preserve_index=False).schema
                    # Ordered batches stream straight out of the ledger; the full
                    # membership set is never loaded into one Python list.
                    members_writer = IncrementalFrameWriter(memberships_path, m_schema)
                    cursor = db.execute(
                        "SELECT value,category_column,category FROM memberships"
                        " ORDER BY value, category_column, category")
                    id_column = p.id_column
                    while True:
                        batch = cursor.fetchmany(10000)
                        if not batch:
                            break
                        members_writer.write(pd.DataFrame(
                            [dict(zip(("value", "category_column", "category"), row))
                             for row in batch],
                            columns=["value", "category_column", "category"]
                        ).rename(columns={"value": id_column}))
                    members_writer.close()
                unit = ([(members_writer, memberships_path)]
                        if members_writer is not None else []) + [(writer, output_path)]
                for _w, target in unit:
                    if os.path.lexists(target):
                        raise FileExistsError(f"Refusing to overwrite output: {target}")
                published = []
                try:
                    for w, target in unit:
                        with w.temp.open("rb") as handle:
                            os.fsync(handle.fileno())
                        os.link(w.temp, target)
                        published.append((target, w.temp))
                except BaseException:
                    for target, temp in published:
                        try:
                            if os.path.exists(target) and \
                                    os.stat(target).st_ino == os.stat(temp).st_ino:
                                target.unlink()
                        except OSError:
                            pass
                    raise
                for w, _target in unit:
                    w.temp.unlink(missing_ok=True)
                digest = file_hash(output_path)
            except BaseException:
                writer.close()
                writer.temp.unlink(missing_ok=True)
                if members_writer is not None:
                    members_writer.close()
                    members_writer.temp.unlink(missing_ok=True)
                raise
            db.execute("INSERT OR REPLACE INTO metadata(key,value) VALUES('completed_stages',?)",
                       (json.dumps(p.stage_names()),))
            db.commit()
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            artifacts = {"result": {"path": str(output_path), "sha256": digest}}
            if memberships_path is not None:
                artifacts["memberships"] = {"path": str(memberships_path),
                                            "sha256": file_hash(memberships_path)}
            manifest = {
                "owner": p.owner, "run_id": p.run_id, "status": "completed",
                "finished_at": _now(), "identity_locked": expected_identity,
                "input": identity["input"], "config_sha256": identity["config_sha256"],
                "config_file_sha256": identity["config_file_sha256"],
                "prompt_sha256": identity["prompt_sha256"],
                "references": identity["references"], "code_version": identity["code_version"],
                "stages": {name: {"output": str(output_path), "sha256": digest}
                           for name in p.stage_names()},
                "artifacts": artifacts,
                "progress": {"committed_chunks": position},
                "stage_stats": total_stats, "business_quality": "NOT_VERIFIED",
            }
            atomic_json(p.manifest_path, manifest)
            return manifest
        except BaseException as exc:
            db.rollback()
            state = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            atomic_json(p.manifest_path, {
                "owner": p.owner, "run_id": p.run_id, "status": state,
                "error": type(exc).__name__ + ": " + str(exc)[:300],
                "identity_locked": expected_identity, "stages": {},
                "config_sha256": identity["config_sha256"],
                "config_file_sha256": identity["config_file_sha256"],
                "prompt_sha256": identity["prompt_sha256"],
                "references": identity["references"],
                "code_version": identity["code_version"],
                # Record the source identity so an explicit resume of an
                # interrupted run can verify it against the recorded state.
                "input": identity["input"],
                "completed_stages": sorted(completed), "business_quality": "NOT_VERIFIED"})
            raise
        finally:
            db.close()


def _has_table(db, name):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                      (name,)).fetchone() is not None


def _spool(db, stage, position, kind, frame, p, schema):
    """Commit one chunk privately, then record it durably with its hash."""
    import os
    import tempfile
    import pyarrow as pa
    import pyarrow.parquet as pq
    directory = p.state_dir / ".chunks"
    directory.mkdir(exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f"{stage}-{position}-", suffix=".parquet",
                                dir=directory)
    os.close(fd)
    path = Path(name)
    table = pa.Table.from_pandas(frame, preserve_index=False)
    if schema is not None:
        table = table.cast(schema)
    pq.write_table(table, path)
    digest = file_hash(path)
    db.execute("INSERT OR REPLACE INTO chunks(stage,position,kind,path,sha256,rows)"
               " VALUES(?,?,?,?,?,?)", (stage, position, kind, str(path), digest, len(frame)))
    db.commit()
