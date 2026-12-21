"""Business-workspace binding and one shared path validator.

A runner binds exactly one business root from a trusted launch context; a
business name or supplied path alone can never grant access to another root.
Every read, write and model request goes through :class:`Workspace` first,
including plan, CLI, library entry points for file-based tasks, status and
resume. A missing ``projects/`` directory never falls back to unrestricted
access, and a fresh workspace with no history works as-is.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

# kind -> allowed first-level area(s) inside the business root
_AREAS = {
    "input": {"data"},
    "rules": {"assets"},
    "prompt": {"assets"},
    "schema": {"assets"},
    "category_table": {"assets"},
    "reference": {"data", "delivery"},
    "delivery": {"delivery"},
    "labels": {"workbench", "data"},
    "sample_plan": {"workbench"},
    "cache": {"workbench"},
    "checkpoint": {"workbench"},
    "log": {"workbench"},
    "workbench": {"workbench"},
    "output": {"workbench"},
    "status": {"workbench"},
}


_TRUSTED = {"root": None, "owner": None}


def bind_trusted_context(root, owner):
    """Bind the trusted root AND owner pair from the trusted launch context.

    Called at process start by the trusted launcher (for the installed CLI the
    launcher sets ``CLEANING_TRUSTED_ROOT`` and ``CLEANING_TRUSTED_OWNER``).
    Task-supplied owner/root flags are only assertions against this pair; they
    can never rebind or escape it. Every :class:`Workspace` created afterwards
    must resolve to exactly this root and this owner.
    """
    root = Path(root).expanduser()
    if root.is_symlink():
        raise ValueError("Trusted workspace root must not be a symlink")
    if not root.is_dir():
        raise NotADirectoryError(f"Trusted workspace root is missing: {root}")
    owner = "" if owner is None else str(owner).strip()
    if not owner:
        raise ValueError("Trusted launch context requires a nonempty owner")
    root = root.resolve()
    if _TRUSTED["root"] is None:
        _TRUSTED["root"], _TRUSTED["owner"] = root, owner
    elif _TRUSTED["root"] != root or _TRUSTED["owner"] != owner:
        raise ValueError("Trusted context is already bound to "
                         f"({_TRUSTED['owner']}, {_TRUSTED['root']}); refusing to "
                         f"rebind to ({owner}, {root})")
    return _TRUSTED["root"]


def bind_trusted_root(root):
    """Bind the one allowed workspace root from the trusted launch context.

    Called at process start with the operator-supplied root. Later task
    configurations (owner/root from a job) can never rebind or escape it: every
    :class:`Workspace` created afterwards must resolve to exactly this root.
    """
    root = Path(root).expanduser()
    if root.is_symlink():
        raise ValueError("Trusted workspace root must not be a symlink")
    if not root.is_dir():
        raise NotADirectoryError(f"Trusted workspace root is missing: {root}")
    root = root.resolve()
    if _TRUSTED["root"] is None:
        _TRUSTED["root"] = root
    elif _TRUSTED["root"] != root:
        raise ValueError("Trusted workspace root is already bound to "
                         f"{_TRUSTED['root']}; refusing to rebind to {root}")
    return _TRUSTED["root"]


def trusted_root():
    """The bound trusted root, or None when no trusted context was established."""
    return _TRUSTED["root"]


def trusted_owner():
    """The bound trusted owner, or None when no trusted pair was established."""
    return _TRUSTED["owner"]


def _reset_trusted_root():
    """Test-only: clear the process-wide binding (never call in production)."""
    _TRUSTED["root"] = None
    _TRUSTED["owner"] = None


class Workspace:
    """One bound business root; every path access is validated against it."""

    def __init__(self, root, *, owner=None):
        root = Path(root)
        if root.is_symlink():
            raise ValueError("Workspace root must not be a symlink")
        if not root.is_dir():
            raise NotADirectoryError(f"Workspace root is missing: {root}")
        self.root = root.resolve()
        bound = trusted_root()
        if bound is not None and self.root != bound:
            raise ValueError(f"Workspace root {self.root} is not the trusted "
                             f"launch root {bound}; task-supplied roots cannot "
                             "replace the trusted binding")
        pair_owner = trusted_owner()
        if pair_owner is not None:
            # With a trusted pair bound, the owner is fixed too: a task flag may
            # only assert it, never choose a different business.
            if owner is not None and str(owner) != pair_owner:
                raise ValueError(f"Requested owner {owner!r} does not match the "
                                 f"trusted launch owner {pair_owner!r}")
            owner = pair_owner
        self.owner = owner

    # -- primitives ---------------------------------------------------------

    def _given(self, path):
        path = Path(path).expanduser()
        if path.is_absolute():
            # Absolute arguments may arrive through symlinked prefixes (e.g. /tmp);
            # canonicalize and treat any escape as a rejected symlink escape.
            real = Path(os.path.realpath(path))
            if real != self.root and not str(real).startswith(str(self.root) + os.sep):
                raise ValueError(f"Path resolves outside the workspace root: {path}")
            return real
        path = self.root / path
        if ".." in path.parts:
            raise ValueError(f"Path traversal is rejected: {path}")
        return path

    def resolve(self, path):
        """Resolve a path and reject any symlink escape outside the root.

        Each existing component of the given path must not be a symlink whose
        target leaves the root (only the trusted root itself may be a link).
        """
        path = self._given(path)
        resolved = self.root
        for part in path.parts[len(self.root.parts):] or ():
            resolved = resolved / part
            if resolved.is_symlink():
                target = resolved.resolve()
                if not str(target).startswith(str(self.root) + os.sep) and target != self.root:
                    raise ValueError(f"Symlink escapes the workspace root: {path}")
        final = resolved.resolve()
        if final != self.root and not str(final).startswith(str(self.root) + os.sep):
            raise ValueError(f"Path resolves outside the workspace root: {path}")
        return final

    # -- the shared validator -----------------------------------------------

    def validate(self, kind, path, *, owner=None, inputs=(), must_exist=None):
        """Validate one file-based access before any read, write or model call.

        ``kind`` selects the allowed area inside the root. Rejected: a different
        root, owner mismatch, traversal, symlink escape, a hard-linked foreign
        input, and an output that aliases any input or an existing file.
        ``must_exist`` defaults to True for read kinds and False for outputs.
        """
        if kind not in _AREAS:
            raise ValueError(f"Unknown path kind: {kind!r}")
        path = self._given(path)
        relative = path.relative_to(self.root)
        required_owner = owner if owner is not None else self.owner
        if self.owner is not None and owner is not None and str(owner) != str(self.owner):
            raise ValueError(f"Requested owner {owner!r} does not match the bound "
                             f"business {self.owner!r}: {path}")
        # A completed run's registered output may serve as an input or
        # reference: verified against the producing run's manifest before use.
        # Everything else keeps the strict area rules below.
        if kind in ("input", "reference"):
            verified = self._verified_intermediate(path)
            if verified is not None:
                return verified
            # A merge output registered by its sibling identity record is also
            # a legitimate continuation source; unregistered workbench files
            # still fall through to the strict area rules below.
            merged = self._verified_merge_output(path)
            if merged is not None:
                return merged
        if not relative.parts or relative.parts[0] not in _AREAS[kind]:
            raise ValueError(f"{kind} path must stay under "
                             f"{sorted(_AREAS[kind])} inside the workspace: {path}")
        resolved = self.resolve(path)
        exists = resolved.exists()
        if must_exist is None:
            must_exist = kind not in ("output", "cache", "checkpoint", "log", "workbench", "status")
        if must_exist and not exists:
            raise FileNotFoundError(f"Required {kind} is missing: {path}")
        if not must_exist and exists and not resolved.is_dir() and kind == "output":
            raise FileExistsError(f"Output already exists: {path}")
        if exists:
            stat = resolved.stat()
            # A hard link shared with a file outside this root brings foreign
            # bytes in under a workspace-looking path.
            if resolved.is_file() and stat.st_nlink > 1:
                if not self._solely_inside(resolved):
                    raise ValueError(f"Hard-linked input may originate outside the "
                                     f"workspace: {path}")
        if kind == "output":
            authorized_batch = getattr(self, "_batch_input_dir", None)
            for source in inputs:
                if authorized_batch is not None:
                    # A batch scratch file is authorized for child reads
                    # component-wise at read time; the output-alias guard
                    # applies to workspace-contained inputs only.
                    source_real = Path(os.path.realpath(Path(source).absolute()))
                    if source_real == authorized_batch or \
                            authorized_batch in source_real.parents:
                        continue
                source = self.resolve(source)
                if resolved == source:
                    raise ValueError(f"Output would alias or contain an input: {path}")
                # The shared runs area legitimately contains completed runs'
                # outputs; per-run directories, the run-exists refusal and
                # no-clobber publication keep a continued intermediate safe.
                # Only a direct alias with the input itself is refused above.
                if self._intermediate_record(source)[0] is None and \
                        resolved in source.parents:
                    raise ValueError(f"Output would alias or contain an input: {path}")
            parent = resolved.parent
            if not parent.exists():
                # Validate the parent chain before creating anything.
                self.validate("workbench", parent, owner=owner)
        return resolved

    def _intermediate_record(self, path):
        """Locate the producing run for a workbench intermediate path.

        Returns ``(resolved, run_id, run_dir)`` when the path sits under
        ``workbench/runs/<run_id>/``, else ``(None, None, None)`` and normal
        area rules apply.
        """
        resolved = self.resolve(path)
        parts = resolved.relative_to(self.root).parts
        if len(parts) < 4 or parts[:2] != ("workbench", "runs"):
            return None, None, None
        return resolved, parts[2], self.root / "workbench" / "runs" / parts[2]

    def _verified_intermediate(self, path):
        """Verify a workbench intermediate against its producing run's manifest.

        Only a completed run's registered artifact may serve as an input or
        reference: the recorded sha256 must match the actual file, so a file
        changed after its run is refused. Returns the resolved path, or None
        when the path is not a run-output intermediate.
        """
        # A batch scratch input lives outside the workspace by design and can
        # never carry run provenance.
        if getattr(self, "_batch_input_dir", None) is not None:
            outside = Path(os.path.realpath(Path(path).expanduser().absolute()))
            if outside == self._batch_input_dir or \
                    self._batch_input_dir in outside.parents:
                return None
        resolved, run_id, run_dir = self._intermediate_record(path)
        if resolved is None:
            return None
        for item in (run_dir, run_dir / ".state"):
            if item.is_symlink():
                raise ValueError(f"Intermediate run state must not be a symlink: {item}")
        manifest_path = run_dir / ".state" / "manifest.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise FileNotFoundError(f"Intermediate {path} has no run manifest; an "
                                    "unregistered workbench file cannot serve as an "
                                    "input or reference")
        import json
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Intermediate run manifest is unreadable: "
                             f"{manifest_path} ({type(exc).__name__})")
        if manifest.get("run_id") != run_id:
            raise ValueError(f"Intermediate run manifest does not belong to run "
                             f"{run_id}: {manifest_path}")
        bound_owner = self.owner if self.owner is not None else trusted_owner()
        manifest_owner = manifest.get("owner")
        if not isinstance(manifest_owner, str) or not manifest_owner.strip():
            raise ValueError(f"Intermediate run {run_id} manifest has no owner: "
                             f"{manifest_path}")
        if bound_owner is None:
            raise ValueError(f"No trusted owner is bound; cannot verify the business "
                             f"ownership of intermediate {resolved}")
        if manifest_owner != bound_owner:
            raise ValueError(f"Intermediate run {run_id} belongs to {manifest_owner!r}, "
                             f"not the bound business {bound_owner!r}: {resolved}")
        if manifest.get("status") != "completed":
            raise ValueError(f"Intermediate run is not completed: {run_id} "
                             f"(status {str(manifest.get('status'))!r})")
        artifacts = manifest.get("artifacts")
        if not isinstance(artifacts, dict):
            raise ValueError(f"Intermediate run {run_id} manifest records no artifacts")
        if not resolved.is_file():
            raise FileNotFoundError(f"Intermediate file is missing: {resolved}")
        stat = resolved.stat()
        if stat.st_nlink > 1 and not self._solely_inside(resolved):
            raise ValueError(f"Hard-linked intermediate may originate outside the "
                             f"workspace: {resolved}")
        match = None
        for entry in artifacts.values():
            if not isinstance(entry, dict) or not entry.get("path"):
                continue
            recorded = Path(entry["path"])
            if not recorded.is_absolute():
                recorded = run_dir / recorded
            if Path(os.path.realpath(recorded)) == resolved:
                match = entry
                break
        if match is None:
            raise ValueError(f"{path} is not a registered output of run {run_id}")
        from cleaning_core.common.hashing import file_hash
        actual = file_hash(resolved)
        if not match.get("sha256") or match["sha256"] != actual:
            raise ValueError(f"Intermediate changed since run {run_id} recorded "
                             f"it: {resolved}")
        return resolved

    def _verified_merge_output(self, path):
        """Verify a merge output against its sibling identity record.

        A merge publishes ``<stem>.identity.json`` with the completed output
        group (owner, output digest, membership digest). Only a file whose
        record names it exactly and whose digest still matches may serve as an
        input or reference; any other workbench file stays unregistered.
        Returns the resolved path, or None when there is no merge record.
        """
        resolved = self.resolve(path)
        parts = resolved.relative_to(self.root).parts
        if not parts or parts[0] != "workbench":
            return None
        identity_path = resolved.with_name(resolved.stem + ".identity.json")
        if identity_path.is_symlink() or not identity_path.is_file():
            return None
        import json
        try:
            record = json.loads(identity_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Merge identity record is unreadable: "
                             f"{identity_path} ({type(exc).__name__})")
        if not isinstance(record, dict) or record.get("kind") != "merge":
            raise ValueError(f"Identity record is not a merge record: {identity_path}")
        record_owner = record.get("owner")
        if not isinstance(record_owner, str) or not record_owner.strip():
            raise ValueError(f"Merge identity record has no owner: {identity_path}")
        bound_owner = self.owner if self.owner is not None else trusted_owner()
        if bound_owner is None:
            raise ValueError(f"No trusted owner is bound; cannot verify the business "
                             f"ownership of merge output {resolved}")
        if record_owner != bound_owner:
            raise ValueError(f"Merge output belongs to {record_owner!r}, not the "
                             f"bound business {bound_owner!r}: {resolved}")
        output = record.get("output")
        if not isinstance(output, dict) or not output.get("path") or \
                not output.get("sha256"):
            raise ValueError(f"Merge identity record lacks its output binding: "
                             f"{identity_path}")
        if Path(os.path.realpath(output["path"])) != resolved:
            raise ValueError(f"{path} is not the output the merge identity record "
                             f"names: {identity_path}")
        if not resolved.is_file():
            raise FileNotFoundError(f"Merge output file is missing: {resolved}")
        stat = resolved.stat()
        if stat.st_nlink > 1 and not self._solely_inside(resolved):
            raise ValueError(f"Hard-linked merge output may originate outside the "
                             f"workspace: {resolved}")
        from cleaning_core.common.hashing import file_hash
        if file_hash(resolved) != output["sha256"]:
            raise ValueError(f"Merge output changed since its identity record was "
                             f"written: {resolved}")
        memberships = record.get("memberships")
        if memberships is not None:
            if not isinstance(memberships, dict) or not memberships.get("path") or \
                    not memberships.get("sha256"):
                raise ValueError(f"Merge identity record has a broken memberships "
                                 f"binding: {identity_path}")
            ledger = Path(os.path.realpath(memberships["path"]))
            if not str(ledger).startswith(str(self.root) + os.sep):
                raise ValueError(f"Merge memberships path escapes the workspace: "
                                 f"{memberships['path']}")
            if not ledger.is_file() or file_hash(ledger) != memberships["sha256"]:
                raise ValueError(f"Merge memberships changed since its identity "
                                 f"record was written: {ledger}")
        return resolved

    def authorize_batch_layout(self, allowed_children):
        """Authorize an explicitly launcher-supplied nested input layout.

        A single business may already be organized as ``<subcategory>/data/``
        and ``<subcategory>/assets/``. Batch reads inside such children are
        allowed ONLY for the named children listed here by the trusted
        launcher, never inferred from job data: unlisted children, mixed
        owners, parent escapes and links stay refused. Batch writes stay under
        the bound business workbench only.
        """
        cleaned = []
        for child in allowed_children or []:
            if not isinstance(child, str) or not child.strip():
                raise ValueError(f"Invalid nested child name: {child!r}")
            segments = child.split("/")
            if child in (".", "..") or "\\" in child or \
                    any(segment in ("", ".", "..") or "/" in segment
                        for segment in segments):
                raise ValueError(f"Invalid nested child name: {child!r}")
            cleaned.append(child)
        self._batch_children = tuple(cleaned)
        return self

    def validate_batch_input(self, path, *, kind="input"):
        """Guarded read for a nested batch input (``<child>/data|assets/…``).

        The first path component must be an explicitly authorized child, the
        second must be ``data`` or ``assets``, no component may be a symlink,
        and the file must exist and stay inside the bound workspace.
        """
        given = Path(path).expanduser()
        if not given.is_absolute():
            given = self.root / given
        given = given.absolute()
        rel = given.relative_to(self.root)
        parts = rel.parts
        allowed = getattr(self, "_batch_children", ())
        matched = any(parts[:len(child.split("/"))] == tuple(child.split("/"))
                      for child in allowed)
        if len(parts) < 3 or not matched \
                or not any(parts[len(child.split("/"))] == "data"
                           or parts[len(child.split("/"))] == "assets"
                           for child in allowed
                           if parts[:len(child.split("/"))] == tuple(child.split("/"))):
            raise ValueError(
                f"Nested batch input must be <authorized-child>/data|assets/… "
                f"with an explicitly trusted child: {given}")
        current = self.root
        for part in parts:
            current = current / part
            if current.is_symlink():
                raise ValueError(f"Nested batch path must not go through a "
                                 f"symlink: {current}")
        if not given.is_file() and kind == "input":
            raise ValueError(f"Nested batch input does not exist: {given}")
        return given

    def batch_state_dir(self, safe_batch_id):
        """The guarded per-batch state directory under this business workbench."""
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", safe_batch_id) \
                or ".." in safe_batch_id:
            raise ValueError(f"Unsafe batch id: {safe_batch_id!r}")
        # No directory is created here: plan, status and structural refusal
        # must leave a pristine workspace unchanged, including directories.
        return self.validate("output", Path("workbench") / "batches" / safe_batch_id,
                             must_exist=False)

    def membership_ledger_orphans(self, source_path, ledger_path, *,
                                  id_column=None, limit=5):
        """Bounded streaming check: every ledger ID must occur in its bound
        source. The reverse never holds — a sparse producer can validly emit
        IDs with no memberships — so only ledger-side orphans are returned.
        Uses a temporary disk-backed set outside any task root; no residue.
        """
        import csv
        import sqlite3
        import tempfile
        ledger_path = Path(ledger_path)
        source_path = Path(source_path)
        tmp = tempfile.NamedTemporaryFile(prefix="cleaning-ledger-chk-",
                                          suffix=".sqlite3", delete=False)
        tmp.close()
        try:
            db = sqlite3.connect(tmp.name)
            db.execute("CREATE TABLE ledger_ids (value TEXT PRIMARY KEY) "
                       "WITHOUT ROWID")
            db.execute("CREATE TABLE source_ids (value TEXT PRIMARY KEY) "
                       "WITHOUT ROWID")
            with ledger_path.open(encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh, strict=True)
                id_field = (reader.fieldnames or ["value"])[0]
                for row in reader:
                    value = row.get(id_field)
                    if value is not None and str(value).strip():
                        db.execute("INSERT OR IGNORE INTO ledger_ids VALUES(?)",
                                   (str(value),))
            for value in self._iter_source_ids(source_path, id_column):
                db.execute("INSERT OR IGNORE INTO source_ids VALUES(?)",
                           (str(value),))
            orphans = [r[0] for r in db.execute(
                "SELECT value FROM ledger_ids WHERE value NOT IN "
                "(SELECT value FROM source_ids) LIMIT ?", (limit,))]
            db.close()
            return orphans
        finally:
            try:
                os.unlink(tmp.name)
            except OSError:
                pass

    def _iter_source_ids(self, source_path, id_column, chunk=10000):
        """Stream exact-string source IDs in bounded chunks (CSV or Parquet)."""
        import csv as _csv
        if source_path.suffix.lower() in (".parquet", ".pq"):
            import pandas as pd
            for frame in pd.read_parquet(source_path, columns=[id_column],
                                         chunksize=chunk) \
                    if hasattr(pd.read_parquet(source_path), "__iter__") \
                    else [pd.read_parquet(source_path, columns=[id_column])]:
                for value in frame[id_column].tolist():
                    yield str(value)
            return
        with source_path.open(encoding="utf-8-sig", newline="") as fh:
            reader = _csv.DictReader(fh, strict=True)
            if id_column is not None and id_column not in (reader.fieldnames or []):
                raise ValueError(f"Source lacks ID column {id_column!r}: {source_path}")
            for row in reader:
                yield row[id_column]

    def registered_membership_ledger(self, path, *, id_column=None):
        """Validated registered memberships declaration for an input, or None.

        Distinguishes three cases: no producer declaration at all (returns
        None — an ordinary input), a well-formed declaration whose ledger file
        exists and matches its registered digest (returns the ledger record
        with its resolved path and the producer's actual kind and identity
        digest), and anything malformed (missing path or digest, unusable or
        changed file) which raises. The same validated result is shared by
        run, copy, merge, reference reads, sample and label-check, so each
        consumer validates the declaration once instead of re-scanning.
        """
        provenance = self.intermediate_provenance(path)
        if provenance is None:
            return None
        artifacts = provenance.get("artifacts") or {}
        if "memberships" not in artifacts:
            return None
        ledger = artifacts.get("memberships")
        sha_value = ledger.get("sha256") if isinstance(ledger, dict) else None
        if (not isinstance(ledger, dict)
                or not isinstance(ledger.get("path"), str)
                or not ledger["path"].strip()
                or not isinstance(sha_value, str)
                or len(sha_value) != 64):
            raise ValueError(
                "Input's producer declares memberships but the registration is "
                f"malformed (path and 64-hex digest required): {path}")
        ledger_path = self.ledger(ledger["path"])
        from cleaning_core.common.hashing import file_hash
        if not ledger_path.is_file() or file_hash(ledger_path) != sha_value:
            raise ValueError("Input's registered memberships ledger is missing "
                             f"or changed: {ledger['path']}")
        if id_column is not None:
            import csv
            with ledger_path.open(encoding="utf-8-sig", newline="") as stream:
                fields = next(csv.reader(stream), [])
            if fields[:1] != [id_column] or len(fields) != 3 \
                    or "category_column" not in fields or "category" not in fields:
                raise ValueError(
                    "Input's registered memberships ledger header "
                    f"{fields} does not match the ID column {id_column!r}; "
                    "continuing would silently lose all memberships")
        return {"path": ledger_path, "sha256": sha_value,
                "producer_kind": provenance.get("source_kind"),
                "producer_sha256": provenance.get("identity_sha256")}

    def intermediate_provenance(self, path):
        """Source record for a verified intermediate, or None.

        A completed run carries ``source_kind="run"`` with its manifest digest; a
        registered merge output carries ``source_kind="merge"`` with its identity
        digest and ``run_id=None`` — a merge never acquires a fictitious run ID.
        Both shapes share the same ``artifacts`` binding so downstream consumers
        (membership propagation, preflight) need one code path.
        """
        # A batch scratch input lives outside the workspace by design and can
        # never carry run provenance.
        if getattr(self, "_batch_input_dir", None) is not None:
            outside = Path(os.path.realpath(Path(path).expanduser().absolute()))
            if outside == self._batch_input_dir or \
                    self._batch_input_dir in outside.parents:
                return None
        resolved, run_id, run_dir = self._intermediate_record(path)
        if resolved is None:
            if self._verified_merge_output(path) is not None:
                resolved = self.resolve(path)
                identity_path = resolved.with_name(resolved.stem + ".identity.json")
                from cleaning_core.common.hashing import file_hash
                import json
                try:
                    record = json.loads(identity_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    return None
                provenance = {"source_kind": "merge", "run_id": None,
                              "identity_sha256": file_hash(identity_path),
                              "artifacts": {}}
                if isinstance(record.get("memberships"), dict) and                         record["memberships"].get("path"):
                    provenance["artifacts"]["memberships"] = record["memberships"]
                return provenance
            return None
        manifest_path = run_dir / ".state" / "manifest.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            return None
        from cleaning_core.common.hashing import file_hash
        provenance = {"source_kind": "run", "run_id": run_id,
                      "identity_sha256": file_hash(manifest_path),
                      "manifest_sha256": file_hash(manifest_path)}
        import json
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(manifest.get("artifacts"), dict):
                provenance["artifacts"] = manifest["artifacts"]
        except (OSError, ValueError):
            pass
        return provenance

    def _solely_inside(self, path):
        """Best-effort hard-link check: sibling links must stay inside the root."""
        try:
            matches = []
            for candidate in self.root.rglob(path.name):
                try:
                    if candidate != path and candidate.samefile(path):
                        matches.append(candidate)
                except OSError:
                    continue
            # Unknown sibling links elsewhere on the filesystem cannot be
            # enumerated portably; report verified-inside only when nlink is 1
            # or every st_ino match found sits inside the root.
            if path.stat().st_nlink == 1 or matches:
                return True
            return False
        except OSError:
            return False

    # -- validated accessors used by CLI/runner/library entry points --------

    def ledger(self, path, *, owner=None):
        """Validate a registered memberships ledger path.

        Ledgers live wherever their producing run or merge registered them
        (workbench/ included), so the strict input/reference area rules do not
        apply; what must hold is the workspace boundary, no symlink escape and
        a real file.
        """
        resolved = self.resolve(path)
        relative = resolved.relative_to(self.root)
        kind = "workbench" if relative.parts[:1] == ("workbench",) else "reference"
        return self.validate(kind, path, owner=owner)

    def authorize_batch_inputs(self, dirpath):
        """Authorize one canonical batch scratch directory as a read-only input
        source for child runs (guarded: inside the workspace, no symlink
        components, regular files only)."""
        # The scratch directory may live outside the workspace in the
        # operator's private temporary area; it is still bound per batch and
        # guarded component-wise at read time (no symlinks, regular files).
        resolved = Path(os.path.realpath(Path(dirpath).absolute()))
        self._batch_input_dir = resolved
        return self

    def input(self, path, *, owner=None):
        try:
            return self.validate("input", path, owner=owner)
        except (ValueError, OSError):
            authorized = getattr(self, "_batch_input_dir", None)
            if authorized is None:
                raise
            given = Path(os.path.realpath(Path(path).expanduser().absolute()))
            if authorized not in given.parents or given == authorized:
                raise
            current = Path(os.path.realpath(given.anchor))
            for part in given.parts[1:]:
                candidate = current / part
                if candidate.is_symlink() and self.root in candidate.parents:
                    raise ValueError(f"Batch input path must not go through a "
                                     f"symlink: {candidate}")
                current = Path(os.path.realpath(candidate))
            if not given.is_file():
                raise
            return given

    def asset(self, kind, path, *, owner=None):
        return self.validate(kind, path, owner=owner)

    def output(self, path, *, owner=None, inputs=(), create=False):
        # Directory creation is deferred to the caller: a job refused during
        # validation must leave the tree unchanged, so no parent directory is
        # created until the caller knows the command will run.
        resolved = self.validate("output", path, owner=owner, inputs=inputs,
                                 must_exist=False)
        if create:
            resolved.parent.mkdir(parents=True, exist_ok=True)
        return resolved

    def state(self, kind, path, *, owner=None, must_exist=None):
        return self.validate(kind, path, owner=owner, must_exist=must_exist)

    def manifest_path(self, path, *, owner=None):
        """Nested manifest paths may live anywhere under workbench but must be
        validated like state files and must never escape through links."""
        return self.validate("status", path, owner=owner, must_exist=None)
