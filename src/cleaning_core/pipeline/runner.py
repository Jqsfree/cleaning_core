"""Configuration-driven cleaning task runner over one bound workspace.

Explicit options only: stages, references, prompts and every execution
parameter come from the caller (CLI ``--explicit`` or a config mapping). There
is no repository discovery, no implicit configuration loading, no active
project registry and no business-ownership alias: ``owner`` is a plain string
used only for path scoping.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from cleaning_core.common.atomic import atomic_json, file_lock
from cleaning_core.common.hashing import file_hash
from cleaning_core.workspace import Workspace

STAGES = ("prefilter", "dedup", "text_qc")


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False)


def _now():
    return datetime.now(timezone.utc).isoformat()


def validate_config(config):
    """Structural validation of an explicit task mapping (no execution)."""
    if not isinstance(config, dict):
        raise ValueError("Pipeline config must be a mapping")
    for key in ("run_id", "workspace_root", "input"):
        if not config.get(key) and not (key == "input" and config.get("input")):
            raise ValueError(f"Pipeline config requires {key}")
    run_id = config.get("run_id")
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id) \
            or ".." in run_id:
        raise ValueError("run_id must be a safe, explicit identifier")
    if not str(config.get("workspace_root", "")).strip():
        raise ValueError("workspace_root is required; configure an explicit workspace")
    input_config = config.get("input")
    if not isinstance(input_config, dict) or not input_config.get("path"):
        raise ValueError("input.path is required")
    stages = config.get("stages")
    if not stages:
        raise ValueError("stages must be an explicit, nonempty ordered list")
    if stages != [s for s in STAGES if s in stages] and stages != ["copy"]:
        raise ValueError(f"stages must be unique and ordered: {STAGES}, or ['copy']")
    for name in ("prefilter", "dedup", "text_qc"):
        options = config.get(name)
        if name in stages and not isinstance(options, dict):
            raise ValueError(f"Stage {name} is selected but has no options mapping")
    if "dedup" in stages:
        refs = config["dedup"].get("references")
        if refs is None or not isinstance(refs, list):
            raise ValueError("dedup requires explicit references or an explicit empty list")
    chunk_size = config.get("execution", {}).get("chunk_size", 10000)
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("execution.chunk_size must be a positive integer")
    return config


class Pipeline:
    """One run of an explicit task inside one workspace."""

    def __init__(self, config, *, config_path=None, base_dir=None,
                 trusted_scratch=None):
        self.config = validate_config(dict(config))
        self.config_path = Path(config_path).resolve() if config_path else None
        self.base_dir = Path(base_dir) if base_dir else Path.cwd()
        self.run_id = self.config["run_id"]
        self.workspace = Workspace(self.config["workspace_root"],
                                   owner=self.config.get("owner"))
        self.owner = self.workspace.owner
        # Batch scratch authorization is granted only by the trusted batch
        # launcher: a task flag or a user-provided config can never widen the
        # read scope. The launcher passes its own canonical scratch directory
        # as trusted_scratch; a config naming any other directory (or a config
        # run without the launcher grant) is refused, not adopted.
        if self.config.get("batch_input_dir"):
            requested = Path(os.path.realpath(
                Path(self.config["batch_input_dir"]).absolute()))
            granted = Path(os.path.realpath(
                Path(trusted_scratch).absolute())) if trusted_scratch else None
            if granted is None or granted != requested:
                raise ValueError(
                    "batch_input_dir is a trusted-launcher grant; a task config "
                    f"may not authorize scratch input access to {requested}")
            self.workspace.authorize_batch_inputs(requested)
        input_path = self.workspace.input(self.config["input"]["path"])
        if not input_path.is_file():
            raise FileNotFoundError(f"Input file does not exist: {input_path}")
        self.input = input_path
        # Provenance of a continued intermediate: the producing run's identity
        # is recorded in the new run's input identity, never just the bytes.
        self.input_provenance = self.workspace.intermediate_provenance(self.input)
        self.id_column = (self.config.get("dedup", {}).get("id_column")
                          or self.config["input"].get("id_column") or "id")
        # Validate the workbench output parent before any run directory exists.
        # Validate the run-area parent without creating anything; directories are
        # created through the workspace guard only at actual write time.
        self.workbench = self.workspace.validate(
            "output", self.config.get("workbench", "workbench/runs"),
            inputs=[self.input], must_exist=None)
        # Explicit assets (rules/schema/prompt) belong to this workspace: reject
        # another business's files before any plan, run or model request.
        for asset in self.config.get("explicit_assets", []):
            self.workspace.resolve(asset["path"])
        self.run_dir = self.workbench / self.run_id
        self.state_dir = self.run_dir / ".state"
        self.manifest_path = self.workspace.manifest_path(self.state_dir / "manifest.json")
        self.lock_path = self.run_dir / ".pipeline.lock"

    def _reference_paths(self):
        from .dedup import reference_sources
        dedup = self.config.get("dedup", {})
        # Resolve against the bound workspace root, never the launch directory.
        paths, provenance = reference_sources(dedup, self.workspace.root)
        for path, _ in paths:
            self.workspace.validate("reference", path)
            # A registered intermediate used as a dedup reference must carry
            # its memberships declaration intact, with every ledger ID
            # belonging to that reference (orphans refused; sparse is valid).
            validated = self.workspace.registered_membership_ledger(path)
            if validated is not None:
                orphans = self.workspace.membership_ledger_orphans(
                    path, validated["path"], id_column=self.id_column)
                if orphans:
                    raise ValueError(
                        "Reference's registered memberships ledger names ID(s) "
                        f"absent from its bound source (e.g. {orphans}): {path}")
        return paths, provenance

    def _identity(self, *, record_count=None):
        """Canonical run identity: config, input, references, prompts, code."""
        for asset in self.config.get("explicit_assets", []):
            if file_hash(Path(asset["path"])) != asset["sha256"]:
                raise ValueError("Explicit asset changed: " + asset["path"])
        prompt_hash = None
        qc = self.config.get("text_qc", {})
        if "text_qc" in self.config.get("stages", ()):
            prompt_path = self.workspace.asset("prompt", qc["prompt_file"])
            prompt_hash = file_hash(prompt_path)
        _, provenance = self._reference_paths()
        references = [{"path": str(Path(item).resolve()), "sha256": file_hash(item)}
                      for item in provenance]
        input_identity = {"path": str(self.input), "sha256": file_hash(self.input),
                          "record_count": record_count}
        provenance = getattr(self, "input_provenance", None)
        if provenance is not None:
            input_identity["source_run"] = provenance
        return {
            "config_sha256": hashlib.sha256(_canonical(self.config).encode()).hexdigest(),
            "config_file_sha256": file_hash(self.config_path) if self.config_path else None,
            "input": input_identity,
            "prompt_sha256": prompt_hash,
            "references": references,
            "code_version": _code_identity(),
        }

    def stage_names(self):
        return list(self.config["stages"])

    def status(self):
        if not self.manifest_path.exists():
            return {"run_id": self.run_id, "status": "not_started"}
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def run_check(self, identity=None):
        """Read-only check of a recorded run; never takes locks or writes."""
        if not self.manifest_path.exists():
            return {"status": "not_started", "problems": []}
        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            problems = [f"Pipeline identity changed: {key}" for key, value in
                        (identity or {}).items() if manifest.get(key) != value]
            for entry in manifest.get("artifacts", {}).values():
                path = Path(entry["path"])
                # A recorded artifact must live in this workspace's own output
                # area; another business's manifest output is refused outright.
                try:
                    # must_exist=True skips the no-clobber FileExistsError branch;
                    # existence is checked separately below.
                    self.workspace.validate("output", path, must_exist=True)
                except (ValueError, OSError) as exc:
                    problems.append(f"Recorded output is outside this workspace: "
                                    f"{entry['path']} ({exc})")
                    continue
                if not path.is_file() or path.is_symlink() or file_hash(path) != entry["sha256"]:
                    problems.append("Recorded output missing or changed: " + entry["path"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            return {"status": "failed", "state": None,
                    "problems": ["Run record is unreadable or incomplete: " + type(exc).__name__]}
        return {"status": "failed" if problems else "passed", "state": manifest.get("status"),
                "problems": problems}

    def plan(self, *, resume=False):
        """Describe what run/resume would do; reads only, creates nothing."""
        problems = []
        if not self.input.is_file():
            problems.append(f"Input file does not exist: {self.input}")
        try:
            # References are part of the plan contract: a foreign or missing
            # reference must make the plan non-executable, never silently pass.
            self._reference_paths()
        except (OSError, ValueError) as exc:
            problems.append("Reference validation failed: " + str(exc))
        try:
            if self.run_dir.is_symlink():
                problems.append("Run directory must not be a symlink")
            manifest = self.status()
        except (OSError, ValueError) as exc:
            manifest = {"status": "unreadable"}
            problems.append("Run record is unreadable: " + type(exc).__name__)
        state = manifest.get("status")
        # A preview of a resume must agree with what the actual resume does.
        # A completed run whose recorded identity and artifacts all verify is
        # a no-op resume: existing outputs are the expected state, not
        # collisions. Foreign files, changed artifacts, incompatible state and
        # new runs keep every collision and ownership problem.
        verified_completed_resume = False
        if resume and state == "completed":
            check = self.run_check(self._identity(
                record_count=manifest.get("input", {}).get("record_count")))
            verified_completed_resume = check["status"] == "passed" and \
                not check.get("problems")
        # Shared read-only preflight: the same per-chunk schema/ID/asset checks
        # execution applies, so a missing required column makes the plan
        # non-executable instead of promising a run that fails later.
        problems += self._preflight_problems(
            skip_existing_outputs=verified_completed_resume)
        if state == "not_started":
            if resume:
                problems.append("No pipeline run to resume")
            elif self.run_dir.is_dir() and any(p.name not in (".pipeline.lock",)
                                              for p in self.run_dir.iterdir()):
                problems.append("Run directory contains unowned files; refusing a new run")
        elif not resume:
            problems.append("Run exists; explicitly resume or change run_id")
        elif state != "unreadable":
            problems += self.run_check(self._identity(
                record_count=manifest.get("input", {}).get("record_count")))["problems"]
        writes = [str(self.run_dir / self._output_name()),
                  str(self.manifest_path), str(self.lock_path),
                  str(self.state_dir / "pipeline_checkpoint.sqlite3")]
        # A memberships sidecar is published when this run declares category
        # columns OR the input carries a registered ledger to propagate.
        provenance = getattr(self, "input_provenance", None)
        carries_ledger = isinstance(((provenance or {}).get("artifacts") or {})
                                    .get("memberships"), dict)
        if ("dedup" in self.config.get("stages", ()) and
                self.config.get("dedup", {}).get("category_columns")) or carries_ledger:
            writes.append(str(self.run_dir /
                              (Path(self._output_name()).stem + "-memberships.csv")))
        # Collision guard on the data outputs only (run-state files legitimately
        # exist when resuming): the plan never promises a publish that
        # execution would refuse.
        for target in writes[:1] + writes[4:]:
            if verified_completed_resume:
                continue
            if Path(target).exists() or Path(target).is_symlink():
                problems.append(f"plan collision: {target} already exists")
        return {"command": "resume" if resume else "run", "owner": self.owner,
                "run_id": self.run_id, "workspace_root": str(self.workspace.root),
                "run_dir": str(self.run_dir),
                "input": {"path": str(self.input), "exists": self.input.is_file()},
                "config_file": str(self.config_path) if self.config_path else None,
                "stages": self.stage_names(), "writes": writes,
                "run_state": state, "executable": not problems, "problems": problems}

    def _input_columns(self):
        """Format-aware header/column read: Parquet physical schema, CSV header."""
        if self.input.suffix.lower() in (".parquet", ".pq"):
            import pyarrow.parquet as pq
            return pq.read_schema(self.input).names
        import csv as _csv
        with open(self.input, encoding="utf-8-sig", newline="") as handle:
            return next(_csv.reader(handle), [])

    def _preflight_problems(self, *, skip_existing_outputs=False):
        """Read-only validation over the whole input; appends problems, never writes.

        ``skip_existing_outputs`` suppresses the output-collision checks for a
        preview of a verified completed resume, where the recorded outputs are
        expected to exist and the actual resume is a verified no-op."""
        from ..data_io.streaming import iter_frames
        problems = []
        # Output format and the related-output group are validated before any
        # state, request or final file exists.
        try:
            output_name = self._output_name()
            if Path(output_name).suffix.lower() not in (".csv", ".parquet", ".pq"):
                problems.append(f"unsupported output format {Path(output_name).suffix!r}; "
                                "pipeline output must be CSV or Parquet")
            if "dedup" in self.config.get("stages", ()) and                     self.config.get("dedup", {}).get("category_columns"):
                header = self._input_columns()
                missing = [c for c in self.config["dedup"]["category_columns"]
                           if c not in header]
                if missing:
                    problems.append("category column(s) absent from input: "
                                    + ", ".join(missing))
                memberships = self.run_dir / (Path(output_name).stem + "-memberships.csv")
                if not skip_existing_outputs and \
                        (memberships.exists() or memberships.is_symlink()):
                    problems.append(f"related output already exists: {memberships}")
        except ValueError as exc:
            problems.append(str(exc))
        # A continued input whose run registered a memberships ledger must
        # carry it intact for EVERY stage (copy included): dropping or
        # re-keying the ID column would silently lose the associations.
        # One shared, validated read of the declaration: ordinary inputs (no
        # producer declaration) skip membership checks entirely, so ordinary
        # preflight never allocates storage scaling with all IDs.
        try:
            validated_ledger = self.workspace.registered_membership_ledger(
                self.input, id_column=self.id_column)
        except (OSError, ValueError) as exc:
            return problems + ["Input's registered memberships ledger is "
                               f"unusable: {exc}"]
        if validated_ledger is not None:
            # Every ledger ID must belong to this source (bounded, disk-backed,
            # outside any task root). Sparse input IDs without memberships are
            # valid; only ledger-side orphans are refused.
            try:
                orphans = self.workspace.membership_ledger_orphans(
                    self.input, validated_ledger["path"],
                    id_column=self.id_column)
                if orphans:
                    problems.append("Input's registered memberships ledger names "
                                    f"ID(s) absent from its bound source "
                                    f"(e.g. {orphans})")
            except (OSError, ValueError) as exc:
                problems.append("Input's registered memberships ledger is "
                                f"unusable: {exc}")
        # Chunk validation for every input: schema, ID column presence,
        # reserved fields — read-only, bounded by the chunk size.
        try:
            for frame in iter_frames(self.input, self._chunk_size()):
                if self.id_column not in frame.columns:
                    problems.append(f"Input lacks stable ID column: "
                                    f"{self.id_column}")
                    break
                try:
                    self._validate_chunk(frame)
                except ValueError as exc:
                    problems.append(f"Input validation failed: {exc}")
                    break
        except (OSError, ValueError) as exc:
            problems.append(f"Input cannot be read: {exc}")
        return problems

    def _output_name(self):
        name = self.config.get("output", {}).get("path", "result" + self.input.suffix)
        rel = Path(name)
        if rel.is_absolute() or rel.parts != (rel.name,):
            raise ValueError("output.path must be a filename inside the run directory")
        return rel.name

    def _validate_chunk(self, frame):
        """One shared per-chunk validator: the exact checks both run and
        `run --validate` apply to every chunk before any stage consumes it."""
        from ..data_io.schema import validate_frame
        from .rules import validate_rules
        qc = self.config.get("text_qc", {})
        if self.id_column not in frame:
            raise ValueError(f"Input lacks stable ID column: {self.id_column}")
        if frame[self.id_column].isna().any() or \
                (frame[self.id_column].astype(str).str.strip() == "").any():
            raise ValueError(f"Input contains empty stable IDs in {self.id_column}")
        if self.input.suffix.lower() in (".parquet", ".pq"):
            # Reject actual numeric ID columns; pandas 3.x reports physical
            # Arrow strings as dtype "str", which is a valid string form.
            import pyarrow as pa
            dtype = frame[self.id_column].dtype
            text_dtypes = ("string", "large_string", "str")
            if not (dtype == object or str(dtype) in text_dtypes):
                physical = pa.Table.from_pandas(frame[[self.id_column]],
                                                preserve_index=False).schema.field(0).type
                if not pa.types.is_string(physical) and not pa.types.is_large_string(physical):
                    raise ValueError(f"Numeric Parquet ID column is rejected; IDs must be "
                                     f"physical strings: {self.id_column} ({dtype}, arrow {physical})")
        if self.config.get("schema"):
            validate_frame(frame, self.config["schema"])
        if "prefilter" in self.config.get("stages", ()):
            validate_rules(frame.columns, self.config["prefilter"])
        if "text_qc" in self.config.get("stages", ()):
            missing = set(qc.get("input_fields", ())) - set(frame.columns)
            if missing:
                raise ValueError("QC input fields missing from data: "
                                 + ", ".join(sorted(missing)))
        return frame

    def validate(self):
        """Stream full input validation and disk-backed profiling; no run output."""
        import tempfile
        from ..data_io.profiling import StreamingProfile
        from ..data_io.streaming import iter_frames
        from ..data_io.external_dedup import iter_csv_string_ids
        from ..data_io.references import iter_reference_ids
        from .streaming import disk_connection
        if self.run_dir.is_symlink():
            raise ValueError("Pipeline run directory must not be a symlink")
        expected_count = (sum(1 for _ in iter_csv_string_ids([self.input], column=self.id_column))
                          if self.input.suffix.lower() == ".csv" else None)
        qc = self.config.get("text_qc", {})
        if "text_qc" in self.config.get("stages", ()):
            from .qc import validate_config as validate_qc
            validate_qc({**qc, "provider": qc.get("provider")})
            prompt_path = self.workspace.asset("prompt", qc["prompt_file"])
            if "{{text}}" not in prompt_path.read_text(encoding="utf-8"):
                raise ValueError("QC prompt must include the {{text}} insertion marker")
        for item in self.config.get("dedup", {}).get("references", []):
            path = item["path"] if isinstance(item, dict) else item
            self.workspace.validate("reference", path)
        with tempfile.TemporaryDirectory(prefix="cleaning-validation-") as directory:
            db = disk_connection(Path(directory) / "profile.sqlite3")
            try:
                profile = StreamingProfile(db)
                for frame in iter_frames(self.input, self._chunk_size()):
                    profile.add(self._validate_chunk(frame))
                report = profile.result()
            finally:
                db.close()
        if expected_count is not None and expected_count != report["record_count"]:
            raise ValueError("CSV parser row count differs from dataframe parser")
        reference_paths, _ = self._reference_paths()
        for path, nonempty in reference_paths:
            for _ in iter_reference_ids(path, self.id_column, require_nonempty=nonempty,
                                        chunk_size=self._chunk_size()):
                pass
        return {"run_id": self.run_id, "status": "valid", "input": self._identity(
                    record_count=report["record_count"])["input"],
                "profile": report, "stages": self.stage_names(),
                "checks": {"engineering": "passed", "business_quality": "NOT_VERIFIED"}}

    def _chunk_size(self):
        value = self.config.get("execution", {}).get("chunk_size", 10000)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("execution.chunk_size must be a positive integer")
        return value

    def execute(self, *, resume=False):
        from .streaming import execute_streaming
        return execute_streaming(self, resume=resume)


def _package_version():
    from cleaning_core import __version__
    return __version__


def _code_identity():
    """Bind resume identity to the actual executing code: every installed
    cleaning_core source file's content hash, not just a package version string."""
    import cleaning_core
    root = Path(cleaning_core.__file__).resolve().parent
    sources = {}
    for path in sorted(root.rglob("*.py")):
        sources[str(path.relative_to(root))] = file_hash(path)
    return {"package_version": _package_version(), "source_sha256": sources}
