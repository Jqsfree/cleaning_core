"""Installed ``cleaning`` command: explicit stages only, one bound workspace.

Commands: run/plan/status/resume for explicit stage pipelines, plus profile,
merge, sample and label-check exposed directly from the extracted library
capabilities. There are no business-specific commands, no repository discovery
and no implicit configuration loading: every parameter is a CLI argument.
Every file-based command binds its trusted workspace root at startup; job
supplied owner/root values can never replace that binding. The CLI distribution
requires Python 3.11+; library primitives stay 3.9-compatible.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

STAGES = ("prefilter", "dedup", "text_qc")


def build_parser():
    parser = argparse.ArgumentParser(prog="cleaning", allow_abbrev=False,
                                     description="Standalone data-cleaning core")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_task(p, *, stages_required=False):
        p.add_argument("--workspace-root", required=True, help="Business workspace root")
        p.add_argument("--owner", help="Business owner name for path scoping")
        p.add_argument("--run-id")
        p.add_argument("--input", type=Path)
        p.add_argument("--id-column", default="id")
        p.add_argument("--stages", nargs="+", choices=(*STAGES, "copy"),
                       required=stages_required)
        p.add_argument("--chunk-size", type=int, default=10000)
        p.add_argument("--schema-file", type=Path)
        p.add_argument("--rule-file", type=Path, help="Prefilter rules asset (YAML)")
        p.add_argument("--reference", action="append", type=Path)
        p.add_argument("--no-references", action="store_true")
        p.add_argument("--dedup-keep", choices=("first", "deterministic"))
        p.add_argument("--category-column", action="append", default=[],
                       help="Membership column carried losslessly through dedup")
        p.add_argument("--prompt", type=Path)
        p.add_argument("--response-schema", type=Path)
        p.add_argument("--input-field", action="append")
        p.add_argument("--label-protocol", choices=("exact_tfu", "json_label", "json_schema"))
        p.add_argument("--routes", action="extend", nargs="+", metavar="LABEL=ROUTE",
                        help="Explicit label routing, e.g. T=accept; required for text_qc")
        p.add_argument("--provider", choices=("mock", "openai_compatible"))
        p.add_argument("--model")
        p.add_argument("--base-url")
        p.add_argument("--api-key-env")
        p.add_argument("--workers", type=int)
        p.add_argument("--max-inflight", type=int)
        p.add_argument("--timeout", type=float)
        p.add_argument("--retries", type=int)
        p.add_argument("--sample", type=int)
        p.add_argument("--seed", type=int)
        p.add_argument("--cache", choices=("on", "off"))
        p.add_argument("--requests-per-minute", type=int)
        p.add_argument("--mock-response", choices=("T", "F", "U"))
        p.add_argument("--output", help="Output filename under the run workbench directory")

    p = sub.add_parser("run", help="Run an explicit pipeline task")
    add_task(p, stages_required=True)
    p.add_argument("--explicit", action="store_true", dest="explicit",
                   help="Agreed explicit-run marker; stages and parameters are "
                        "already mandatory, this flag changes nothing")
    p.add_argument("--plan", action="store_true", help="Print the plan; no writes or model calls")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--validate", action="store_true", help="Validate and profile only")

    p = sub.add_parser("plan", help="Read-only plan of a run with its actual stages and assets")
    add_task(p, stages_required=True)
    p.add_argument("--resume", action="store_true")

    p = sub.add_parser("status", help="Show run status")
    add_task(p)

    p = sub.add_parser("profile", help="Validate and profile an input file")
    add_task(p, stages_required=True)

    p = sub.add_parser("batch", help="Multi-category batch over one business")
    add_task(p, stages_required=True)
    p.add_argument("--batch-id", required=True)
    p.add_argument("--items", required=True, help="'-' reads the binding list from stdin")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--on-error", choices=("stop", "continue"), default="stop")
    p.add_argument("--allow-nested-child", action="append", default=[],
                   help="Explicitly trusted nested layout child (<child>/data|assets)")
    p.add_argument("--plan", action="store_true", help="Read-only batch plan")
    p.add_argument("--status", action="store_true", help="Read-only batch status")
    p.add_argument("--unrouted", choices=("reject", "exclude"), default="reject",
                   help="Unknown routing values: reject (default) or explicitly "
                        "counted exclusion")
    p.add_argument("--resume", action="store_true")

    p = sub.add_parser("merge", help="Merge sources on exact IDs")
    p.add_argument("--workspace-root", required=True)
    p.add_argument("--owner")
    p.add_argument("--source", action="append", required=True)
    p.add_argument("--id-column", default="id")
    p.add_argument("--category-column", action="append", default=[])
    p.add_argument("--label-column", action="append", default=[])
    p.add_argument("--policy", choices=("first", "last", "priority", "deterministic"))
    p.add_argument("--membership", action="append", default=[], metavar="SOURCE=PATH",
                   help="Explicit per-source membership ledger CSV "
                        "(bound to the 0-based source index); sibling files are "
                        "never guessed")
    p.add_argument("--membership-sha256", action="append", default=[],
                   metavar="SOURCE=SHA256",
                   help="Expected ledger digest for its bound source; required "
                        "with --membership and verified before any write")
    p.add_argument("--output", required=True)

    p = sub.add_parser("sample", help="Deterministic stratified sample")
    p.add_argument("--workspace-root", required=True)
    p.add_argument("--owner")
    p.add_argument("--pool", required=True, type=Path)
    p.add_argument("--stratum", required=True)
    p.add_argument("--id-column", default="id")
    p.add_argument("--confidence", type=float, required=True)
    p.add_argument("--margin", type=float, required=True)
    p.add_argument("--stratum-margin", type=float)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output-dir", required=True)

    p = sub.add_parser("label-check", help="Count labels against a frozen sample")
    p.add_argument("--workspace-root", required=True)
    p.add_argument("--owner")
    p.add_argument("--labeled", required=True, type=Path)
    p.add_argument("--frozen", type=Path)
    p.add_argument("--task-record", type=Path,
                   help="JSON task record (owner/task/label source/sample role and "
                        "status/plan/population); required for identity_verified mode")
    p.add_argument("--task-id",
                   help="Expected task ID for a task assigned after sampling; bound "
                        "to the untouched plan digest and required to match the "
                        "record's task_id")
    p.add_argument("--pool", type=Path,
                   help="Sampling population file; required with --task-record")
    p.add_argument("--id-column", default="id")
    p.add_argument("--label-column", default="label")
    p.add_argument("--valid-label", action="append", default=[])
    return parser


def _parse_routes(values):
    if not values:
        return None
    routes = {}
    for item in values:
        label, _, route = item.partition("=")
        if not label or not route:
            raise SystemExit(f"[ERROR] --routes expects LABEL=ROUTE, got {item!r}")
        routes[label] = route
    routes.setdefault("ERROR", "error")
    return routes


def _load_rule_asset(path, workspace):
    """Validate the rule asset through the bound workspace BEFORE parsing:
    a malformed foreign asset is rejected by ownership, never parsed."""
    import yaml
    from cleaning_core.common.hashing import file_hash
    path = workspace.asset("rules", path)
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or set(value) - {"meta", "prefilter"}:
        raise SystemExit(f"[ERROR] Rule asset must contain prefilter rules only: {path}")
    rules = value.get("prefilter")
    if not isinstance(rules, dict) or not rules.get("rules"):
        raise SystemExit(f"[ERROR] Rule asset needs nonempty prefilter.rules: {path}")
    return {"path": str(path), "sha256": file_hash(path)}, rules


def build_config(args):
    if not args.stages:
        # No implicit stage selection: the caller must name the stages.
        raise SystemExit("[ERROR] --stages is required; no implicit copy stage")
    from cleaning_core.workspace import Workspace
    workspace = Workspace(args.workspace_root, owner=args.owner)
    stages = args.stages
    config = {
        "owner": args.owner, "run_id": args.run_id,
        "workspace_root": args.workspace_root,
        "input": {"path": str(args.input), "id_column": args.id_column},
        "execution": {"chunk_size": args.chunk_size},
        "stages": stages,
    }
    assets = []
    if args.schema_file:
        import yaml
        from cleaning_core.common.hashing import file_hash
        path = workspace.asset("schema", args.schema_file)
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or "columns" not in value or set(value) - {"columns", "meta"}:
            raise SystemExit(f"[ERROR] Schema asset must contain columns: {path}")
        assets.append({"path": str(path), "sha256": file_hash(path)})
        config["schema"] = {k: v for k, v in value.items() if k != "meta"}
    if "prefilter" in stages:
        if not args.rule_file:
            raise SystemExit("[ERROR] prefilter stage requires --rule-file")
        asset, rules = _load_rule_asset(args.rule_file, workspace)
        assets.append(asset)
        config["prefilter"] = {**rules, "enabled": True}
    elif args.rule_file:
        raise SystemExit("[ERROR] --rule-file requires the prefilter stage")
    if "dedup" in stages:
        if args.no_references == bool(args.reference):
            raise SystemExit("[ERROR] Specify --reference files or --no-references, not both")
        # Reference paths resolve against the bound workspace root, never the
        # launch directory, and are validated before any load.
        refs = [str(workspace.validate("reference", p)) for p in (args.reference or [])]
        dedup = {"enabled": True, "id_column": args.id_column, "references": refs}
        if args.dedup_keep:
            dedup["keep"] = args.dedup_keep
        if args.category_column:
            dedup["category_columns"] = list(args.category_column)
        config["dedup"] = dedup
    elif args.reference or args.no_references or args.dedup_keep or args.category_column:
        raise SystemExit("[ERROR] Dedup flags require the dedup stage")
    qc_names = ("provider", "model", "prompt", "input_field", "label_protocol", "workers",
                "max_inflight", "timeout", "retries", "sample", "seed", "cache",
                "requests_per_minute", "mock_response", "response_schema", "base_url",
                "api_key_env", "routes")
    if "text_qc" in stages:
        missing = [name for name in ("provider", "model", "prompt", "input_field",
                                     "label_protocol", "workers", "max_inflight", "timeout",
                                     "retries", "sample", "seed", "requests_per_minute")
                   if getattr(args, name, None) is None]
        if missing:
            raise SystemExit("[ERROR] text_qc stage requires: "
                             + ", ".join("--" + m.replace("_", "-") for m in missing))
        routes = _parse_routes(args.routes)
        if routes is None:
            raise SystemExit("[ERROR] text_qc requires explicit --routes LABEL=ROUTE")
        from cleaning_core.common.hashing import file_hash
        prompt = workspace.asset("prompt", args.prompt)
        assets.append({"path": str(prompt), "sha256": file_hash(prompt)})
        qc = {"enabled": True, "provider": args.provider, "model": args.model,
              "prompt_file": str(prompt),
              "input_fields": args.input_field, "id_column": args.id_column,
              "label_protocol": args.label_protocol, "routes": routes,
              "concurrency": args.workers, "max_in_flight": args.max_inflight,
              "timeout_seconds": args.timeout, "retries": args.retries,
              "sample_size": args.sample, "seed": args.seed, "cache": args.cache == "on",
              "requests_per_minute": args.requests_per_minute}
        if args.label_protocol == "json_schema":
            if not args.response_schema:
                raise SystemExit("[ERROR] json_schema requires --response-schema")
            import yaml
            path = workspace.asset("schema", args.response_schema)
            qc["response_schema"] = yaml.safe_load(path.read_text(encoding="utf-8"))
            assets.append({"path": str(path), "sha256": file_hash(path)})
        if args.provider == "openai_compatible":
            if not args.base_url or not args.api_key_env:
                raise SystemExit("[ERROR] openai_compatible requires --base-url and --api-key-env")
            qc.update(base_url=args.base_url.rstrip("/"), api_key_env=args.api_key_env)
        else:
            if args.base_url or args.api_key_env:
                raise SystemExit("[ERROR] mock does not accept endpoint or credential flags")
            if args.mock_response is None:
                raise SystemExit("[ERROR] mock provider requires --mock-response")
            qc["mock_response"] = args.mock_response
        config["text_qc"] = qc
    elif any(getattr(args, n, None) is not None for n in qc_names):
        raise SystemExit("[ERROR] QC flags require the text_qc stage")
    if args.output:
        config.setdefault("output", {})["path"] = args.output
    config["explicit_assets"] = assets
    return config


def _require(args, names):
    import re
    missing = [n for n in names if getattr(args, n, None) is None]
    if missing:
        raise SystemExit("[ERROR] Explicit parameters required: "
                         + ", ".join("--" + m.replace("_", "-") for m in missing))
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_id):
        raise SystemExit("[ERROR] --run-id must be a safe identifier")


def _open_pipeline(args, *, query=False):
    from cleaning_core.pipeline.runner import Pipeline
    if query:
        base = {"run_id": args.run_id or "query", "workspace_root": args.workspace_root,
                "owner": args.owner, "input": {"path": str(args.input), "id_column": args.id_column},
                "stages": ["copy"], "execution": {"chunk_size": 10000}}
        # Status queries must not create anything; reuse the Pipeline only for paths.
        from cleaning_core.pipeline.runner import validate_config
        config = validate_config(base)
        pipeline = Pipeline.__new__(Pipeline)
        from cleaning_core.workspace import Workspace
        pipeline.config = config
        pipeline.workspace = Workspace(args.workspace_root, owner=args.owner)
        pipeline.owner = pipeline.workspace.owner
        # A status query may run without --input; it only needs the run paths.
        pipeline.input = (pipeline.workspace.input(args.input)
                          if getattr(args, "input", None) else None)
        pipeline.id_column = args.id_column
        pipeline.run_id = config["run_id"]
        pipeline.workbench = pipeline.workspace.validate(
            "workbench", Path("workbench") / "runs" / pipeline.run_id, must_exist=None)
        pipeline.run_dir = pipeline.workbench
        pipeline.state_dir = pipeline.run_dir / ".state"
        pipeline.manifest_path = pipeline.workspace.manifest_path(
            pipeline.state_dir / "manifest.json")
        pipeline.lock_path = pipeline.run_dir / ".pipeline.lock"
        pipeline.base_dir = Path.cwd()
        pipeline.config_path = None
        return pipeline
    _require(args, ("run_id", "input"))
    return Pipeline(build_config(args), base_dir=Path.cwd())


def _run(args):
    pipeline = _open_pipeline(args)
    if args.plan:
        return pipeline.plan(resume=args.resume)
    if args.validate:
        return pipeline.validate()
    return pipeline.execute(resume=args.resume)


def _plan(args):
    # The standalone plan uses the actually requested stages and assets, and
    # reports the real output path and executability; it never writes.
    pipeline = _open_pipeline(args)
    return pipeline.plan(resume=args.resume)


def _batch(args):
    from cleaning_core.pipeline.batch import Batch, parse_items
    from cleaning_core.workspace import Workspace
    workspace = Workspace(args.workspace_root, owner=args.owner)
    if args.allow_nested_child:
        # Nested batch reads are granted only by the trusted launcher context
        # (CLEANING_TRUSTED_BATCH_CHILDREN); a task flag can only narrow that
        # allowlist, never widen it.
        granted = [item.strip() for item in
                   os.environ.get("CLEANING_TRUSTED_BATCH_CHILDREN", "").split(",")
                   if item.strip()]
        unknown = [child for child in args.allow_nested_child
                   if child not in granted]
        if unknown:
            raise ValueError(
                f"nested batch children {unknown} are not in the trusted "
                f"launcher allowlist (CLEANING_TRUSTED_BATCH_CHILDREN); a task "
                f"flag can only narrow the launcher's grant")
        workspace.authorize_batch_layout(args.allow_nested_child)
    if args.status:
        batch = Batch(workspace, batch_id=args.batch_id, id_column=args.id_column,
                      stages=args.stages, chunk_size=args.chunk_size,
                      jobs=args.jobs, on_error=args.on_error,
                      dedup_keep=args.dedup_keep, items=[])
        return batch.status()
    items_text = None
    if args.items == "-":
        items_text = sys.stdin.read()
    else:
        raise SystemExit("[ERROR] --items only supports '-' (stdin JSONL)")
    items = parse_items(items_text, workspace_root=args.workspace_root,
                        allowed_children=args.allow_nested_child)
    batch = Batch(workspace, batch_id=args.batch_id, id_column=args.id_column,
                  stages=args.stages, chunk_size=args.chunk_size,
                  jobs=args.jobs, on_error=args.on_error,
                  dedup_keep=args.dedup_keep, items=items,
                  unrouted=getattr(args, "unrouted", "reject"),
                  resume=args.resume)
    if args.plan:
        # A read-only plan query may report non-executability inside a
        # successful query envelope; it is not an execution.
        plan = batch.plan()
        plan["non_executable"] = not plan["executable"]
        return plan
    summary = batch.run()
    # A blocked, failed or partial execution is a failed OS status with
    # ok=false; per-item diagnostics stay in the envelope for the caller.
    if not summary.get("executable") or summary.get("status") != "completed":
        print(json.dumps({"ok": False, "command": "batch",
                          "trusted_owner": os.environ.get("CLEANING_TRUSTED_OWNER"),
                          "requested_owner": args.owner,
                          "error": "batch did not complete",
                          "result": summary}, ensure_ascii=False, indent=2,
                         default=str))
        return 1
    return summary


def _status(args):
    pipeline = _open_pipeline(args, query=True)
    return pipeline.status()


def _profile(args):
    pipeline = _open_pipeline(args)
    return pipeline.validate()


def _stage_and_publish(pairs, *, publish_order):
    """All-or-nothing publication of one related output group.

    Every target in the group must not exist: a pre-existing target is refused
    outright (exact bytes preserved, no new counterpart is written), because a
    fresh main output beside a stale sibling would mix versions. All artifacts
    are staged privately first, then published with atomic no-clobber links in
    ``publish_order`` under one group lock. A failure at any point — including
    losing a publish race — removes the files this call published itself and
    leaves every pre-existing file byte-for-byte untouched."""
    from cleaning_core.common.atomic import file_lock
    targets = [path for path, _ in pairs]
    for path in targets:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite output: {path}")
    state = targets[0].parent / ".state"
    if state.is_symlink():
        raise ValueError("Output state must not be a symlink")
    state.mkdir(parents=True, exist_ok=True)
    staged = []
    published = []
    try:
        # One lock for the whole group, then recheck every target: a concurrent
        # writer that created any target after the preflight loses the race and
        # the whole command is refused.
        with file_lock(state / (targets[0].name + ".group.lock"), blocking=False):
            for path in targets:
                if path.exists() or path.is_symlink():
                    raise FileExistsError(f"Refusing to overwrite output: {path}")
            for path, writer in pairs:
                fd, name = tempfile.mkstemp(prefix=path.stem + "-", suffix=path.suffix,
                                            dir=state)
                os.close(fd)
                staging = Path(name)
                staged.append((staging, path))
                writer(staging)
                with staging.open("rb") as handle:
                    os.fsync(handle.fileno())
            for staging, path in publish_order(staged):
                if path.exists() or path.is_symlink():
                    raise FileExistsError(f"Refusing to overwrite output: {path}")
                os.link(staging, path)
                published.append(path)
                staging.unlink()
    except BaseException:
        # Never leave a half-published group: remove only what this call
        # created, never any pre-existing file.
        for path in published:
            try:
                if path.exists() and path not in tuple():
                    path.unlink()
            except OSError:
                pass
        raise
    finally:
        for staging, _ in staged:
            staging.unlink(missing_ok=True)


def _merge(args):
    from cleaning_core.pipeline.merge import merge_frames
    from cleaning_core.workspace import Workspace
    workspace = Workspace(args.workspace_root, owner=args.owner)
    resolved_output = workspace.resolve(args.output)
    relative = resolved_output.relative_to(workspace.root).parts
    if relative[:2] == ("workbench", "runs"):
        # Rejected before any directory or file is created.
        raise SystemExit("[ERROR] workbench/runs/ is reserved for actual runs; "
                         "a merge destination cannot be placed there")
    sources = [workspace.input(source) for source in args.source]
    output = workspace.output(args.output, inputs=sources)
    membership_path = output.with_name(output.stem + "-memberships.csv")
    policy = {"kind": args.policy} if args.policy else None
    from cleaning_core.common.hashing import file_hash as _file_hash
    # Membership bindings are resolved per source before anything is created:
    # a registered source (run manifest or merge identity record) owns its
    # ledger, an explicit binding may repeat it identically ONCE, and any
    # conflicting or duplicate claim is refused even if well-formed.
    from cleaning_core.pipeline.dedup import read_frame as _read_ledger
    registered = {}
    producer_notes = {}
    for index, source in enumerate(sources):
        try:
            validated = workspace.registered_membership_ledger(source)
        except ValueError as exc:
            raise SystemExit(f"[ERROR] {exc}")
        if validated is not None:
            registered[index] = {"path": str(validated["path"]),
                                 "sha256": validated["sha256"]}
            producer_notes[index] = validated

    sources_by_index = {index: path for index, path in enumerate(sources)}

    def _validated_ledger(index, ledger_path, label):
        """Read one ledger and validate it against its source before any write."""
        source = sources_by_index[index]
        frame = _read_ledger(ledger_path)
        fields = list(frame.columns)
        if len(fields) != 3 or fields[0] != args.id_column or \
                "category_column" not in fields or "category" not in fields:
            raise SystemExit(f"[ERROR] membership ledger for source {index} ({label}) "
                             f"has an unexpected header {fields}; expected "
                             f"[{args.id_column!r}, 'category_column', 'category']")
        source_frame = _read_ledger(source)
        parent_ids = set(source_frame[args.id_column])
        unknown = sorted(set(frame[fields[0]]) - parent_ids)
        if unknown:
            raise SystemExit(f"[ERROR] membership ledger for source {index} ({label}) "
                             f"names {len(unknown)} ID(s) outside its bound source {index} "
                             f"(e.g. {unknown[:3]})")
        category_columns = set(frame["category_column"])
        absent = sorted(category_columns - set(source_frame.columns))
        if absent:
            raise SystemExit(f"[ERROR] membership ledger for source {index} ({label}) "
                             f"references category column(s) absent from the source: "
                             f"{absent}")
        return frame

    claims = {}
    expected = {}
    for binding in (args.membership_sha256 or []):
        source_text, _, sha_text = str(binding).partition("=")
        if not source_text.isdigit() or len(sha_text) != 64:
            raise SystemExit(f"[ERROR] --membership-sha256 expects SOURCE=SHA256, "
                             f"got {binding!r}")
        index = int(source_text)
        if index in expected:
            raise SystemExit(f"[ERROR] duplicate --membership-sha256 claim for "
                             f"source {index}")
        expected[index] = sha_text
    for binding in (args.membership or []):
        text = str(binding)
        source_text, _, path_text = text.partition("=")
        if not source_text.isdigit() or not path_text:
            raise SystemExit(f"[ERROR] --membership expects SOURCE=PATH, got {binding!r}")
        index = int(source_text)
        if index in claims:
            raise SystemExit(f"[ERROR] duplicate --membership claim for source {index}")
        if index not in expected:
            raise SystemExit(f"[ERROR] --membership {binding} requires an explicit "
                             f"expected digest via --membership-sha256 {index}=SHA256; "
                             "recording whatever file arrived is not verification")
        if index >= len(sources):
            raise SystemExit(f"[ERROR] --membership names source {index} but only "
                             f"{len(sources)} source(s) were supplied")
        import os
        ledger_path = workspace.ledger(path_text)
        actual = _file_hash(ledger_path)
        if actual != expected[index]:
            raise SystemExit(f"[ERROR] membership ledger for source {index} does not "
                             f"match the expected digest ({actual[:12]} vs "
                             f"{expected[index][:12]})")
        if index in registered:
            # The registered ledger is authoritative: an explicit binding must
            # BE it (same file, same digest); a different file or digest is a
            # conflicting claim, even when its own digest is correct.
            if Path(os.path.realpath(ledger_path)) !=                 Path(os.path.realpath(registered[index]["path"])) or \
                    actual != registered[index]["sha256"]:
                raise SystemExit(f"[ERROR] explicit membership binding for source "
                                 f"{index} conflicts with its registered ledger "
                                 f"({registered[index]['path']})")
        frame = _validated_ledger(index, ledger_path,
                                  "explicit binding" if index not in registered
                                  else "registered ledger")
        claims[index] = frame
    for index in expected:
        if index not in claims:
            raise SystemExit(f"[ERROR] --membership-sha256 {index}=<sha> has no "
                             f"matching --membership {index}=<path>")
    membership_frames = []
    membership_bindings = []
    for binding in (args.membership or []):
        source_text, _, path_text = str(binding).partition("=")
        index = int(source_text)
        ledger_path = workspace.ledger(path_text)
        membership_frames.append((index, claims[index]))
        membership_bindings.append({"source": index, "path": str(ledger_path),
                                    "sha256": _file_hash(ledger_path),
                                    "registered": index in registered})
    # Auto-bind every registered source without an explicit claim; the same
    # validation applies, including continued run and merge inputs.
    for index, ledger in sorted(registered.items()):
        if index in claims:
            continue
        ledger_path = Path(ledger["path"])
        frame = _validated_ledger(index, ledger_path, "registered ledger")
        membership_frames.append((index, frame))
        membership_bindings.append({"source": index, "path": str(ledger_path),
                                    "sha256": _file_hash(ledger_path),
                                    "registered": True})
    merged, memberships, conflicts, stats = merge_frames(
        sources, id_column=args.id_column,
        category_columns=args.category_column, label_columns=args.label_column,
        policy=policy, membership_frames=membership_frames)
    # Source identity is recorded with the merge: which resolved file each
    # source was, its digest and its row count, so an ingestion never leaves
    # its inputs anonymous.
    source_identities = [
        {"index": index, "path": str(path), "sha256": _file_hash(path),
         "rows": stats["source_rows"][index],
         **({"producer": {"kind": producer_notes[index]["producer_kind"],
                          "sha256": producer_notes[index]["producer_sha256"]}}
            if index in producer_notes else {})}
        for index, path in enumerate(sources)]
    result = {**stats, "sources": source_identities,
              "output": str(output), "memberships": str(membership_path),
              "membership_bindings": membership_bindings,
              "conflicts": conflicts[:100]}

    def write(frame, path):
        frame.to_csv(path, index=False, encoding="utf-8-sig")

    # The merge output group carries its own identity record: owner, output
    # digest, membership digest and source identities, so a completed merge
    # can be reused as a sample/label-check/run input without being copied
    # into data/. The record is part of the all-or-nothing group.
    identity_path = output.with_name(output.stem + ".identity.json")
    staged_paths = {}

    def write_merged(path):
        staged_paths["merged"] = path
        write(merged, path)

    def write_memberships(path):
        staged_paths["memberships"] = path
        write(memberships, path)

    def write_identity(path):
        record = {"kind": "merge", "owner": workspace.owner,
                  "output": {"path": str(output),
                             "sha256": _file_hash(staged_paths["merged"])},
                  "sources": source_identities}
        if "memberships" in staged_paths:
            record["memberships"] = {
                "path": str(membership_path),
                "sha256": _file_hash(staged_paths["memberships"])}
        else:
            record["memberships"] = None
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")

    def publish_order(staged):
        by_path = {path: staging for staging, path in staged}
        # Memberships first, then the main output, then the identity record:
        # the group is all-or-nothing, so a new main output can never appear
        # without its ledger or its identity.
        return [(by_path[path], path)
                for path in (membership_path, output, identity_path)
                if path in by_path]

    # One related-output group: any pre-existing member refuses the command
    # outright, so a stale memberships file can never pair with a new merge.
    # A plain raw merge (no declared categories, no explicit ledger) publishes
    # no membership sidecar, but always its identity record.
    if args.category_column or membership_bindings:
        _stage_and_publish([(membership_path, write_memberships),
                            (output, write_merged),
                            (identity_path, write_identity)],
                           publish_order=publish_order)
    else:
        _stage_and_publish([(output, write_merged),
                            (identity_path, write_identity)],
                           publish_order=publish_order)
        result.pop("memberships", None)
    result["identity"] = str(identity_path)
    return result


def _sample(args):
    from cleaning_core.sampling import stratified_sample
    from cleaning_core.workspace import Workspace
    workspace = Workspace(args.workspace_root, owner=args.owner)
    pool = workspace.input(args.pool)
    # A registered input carries its memberships declaration into every
    # consumer, sampling included: a missing, altered or orphan-containing
    # ledger refuses here (sparse IDs without memberships stay valid).
    validated = workspace.registered_membership_ledger(pool)
    if validated is not None:
        orphans = workspace.membership_ledger_orphans(
            pool, validated["path"], id_column=args.id_column)
        if orphans:
            raise ValueError(
                "Pool's registered memberships ledger names ID(s) absent from "
                f"its bound source (e.g. {orphans})")
    out_dir = workspace.output(args.output_dir, inputs=[pool])
    selected, plan = stratified_sample(
        pool, stratum=args.stratum, id_column=args.id_column,
        confidence=args.confidence, margin=args.margin,
        stratum_margin=args.stratum_margin, seed=args.seed, owner=workspace.owner)
    import csv
    from cleaning_core.common.hashing import file_hash
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_path = out_dir / "stratified_sample.csv"
    plan_path = out_dir / "stratified_sample_plan.json"

    staged_paths = {}

    def write_sample(path):
        staged_paths["sample"] = path
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=(*selected[0].keys(), "pick_rank"))
            writer.writeheader()
            writer.writerows({**row, "pick_rank": i} for i, row in enumerate(selected, 1))

    def write_plan(path):
        # The plan hashes the staged sample content, so plan and sample can
        # never disagree about which file the plan describes.
        plan["sample_sha256"] = file_hash(staged_paths["sample"])
        plan["sample"] = str(sample_path)
        path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")

    # Sample and plan form one all-or-nothing group: a stale plan beside a new
    # sample (or the reverse) is refused, not silently mixed.
    _stage_and_publish([(sample_path, write_sample), (plan_path, write_plan)],
                       publish_order=lambda staged: [(s, p) for s, p in staged])
    return {"sample": str(sample_path), "plan": str(plan_path), "N": plan["N"], "n": plan["n"]}


def _label_check(args):
    from cleaning_core.data_io.validation import (task_record_gaps,
                                                  validate_label_counts)
    from cleaning_core.workspace import Workspace
    workspace = Workspace(args.workspace_root, owner=args.owner)
    # Every evidence path is resolved exactly once through the trusted
    # workspace guard (workspace-relative spellings resolve from the bound
    # root, absolute ones from anywhere), then reused; nothing reopens paths
    # from the current directory.
    labeled = workspace.validate("labels", args.labeled)
    frozen = workspace.validate("labels", args.frozen) if args.frozen else None
    task_gaps = None
    if args.task_record:
        if frozen is None or args.pool is None:
            raise SystemExit("[ERROR] --task-record requires --frozen and --pool "
                             "for identity verification")
        if not args.valid_label:
            raise SystemExit("[ERROR] verified mode requires explicit --valid-label; "
                             "no default label semantics exist")
        workspace.registered_membership_ledger(workspace.input(args.pool))
        record_path = workspace.validate("labels", args.task_record)
        record = json.loads(record_path.read_text(encoding="utf-8"))
        plan_path = workspace.validate("sample_plan", record.get("plan", ""))
        population = workspace.input(record.get("population", ""))
        labeled_source = workspace.validate("labels", record.get("label_source", ""))
        # The recorded paths must BE the supplied evidence: an identical file
        # somewhere else is a substitution, not a binding. The plan path comes
        # from the record itself and is already workspace-guarded above.
        if population != workspace.input(args.pool):
            # ValueErrors become the standard JSON error envelope (exit 1), so a
            # launcher always gets machine-readable refusal reasons.
            raise ValueError("record population path is not the supplied --pool; "
                             "identical bytes elsewhere are not a binding")
        if labeled_source != labeled:
            raise ValueError("record label_source path is not the supplied --labeled; "
                             "identical bytes elsewhere are not a binding")
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        task_gaps = task_record_gaps(
            record, trusted_owner=workspace.owner, plan=plan,
            plan_path=plan_path, frozen_path=frozen, population_path=population,
            labeled_path=labeled, labeled_source_path=labeled_source,
            id_column=args.id_column, expected_task_id=args.task_id)
    return validate_label_counts(labeled, frozen, id_column=args.id_column,
                                 label_column=args.label_column,
                                 valid_labels=args.valid_label or ["T", "F"],
                                 task_gaps=task_gaps)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    # The trusted launcher establishes the root AND owner pair at process launch
    # (environment: CLEANING_TRUSTED_ROOT / CLEANING_TRUSTED_OWNER). The job's
    # own flags are only assertions against that pair and can never establish or
    # replace the binding; a missing or conflicting context is rejected before
    # any task reads or writes.
    from cleaning_core.workspace import bind_trusted_context
    env_root = os.environ.get("CLEANING_TRUSTED_ROOT")
    env_owner = os.environ.get("CLEANING_TRUSTED_OWNER")

    def refuse(message):
        # Context assertions answer in the same JSON envelope as task errors,
        # so a launcher can distinguish the trusted owner from the requested one.
        print(json.dumps({"ok": False, "command": args.command,
                          "trusted_owner": env_owner,
                          "requested_owner": getattr(args, "owner", None),
                          "error": message}, ensure_ascii=False))
        return 1

    if not env_root or not env_owner:
        return refuse("Trusted launch context missing: the trusted launcher must "
                      "set CLEANING_TRUSTED_ROOT and CLEANING_TRUSTED_OWNER; task "
                      "flags cannot replace it")
    try:
        bound = bind_trusted_context(env_root, env_owner)
    except (ValueError, NotADirectoryError) as exc:
        return refuse(str(exc))
    if Path(args.workspace_root).expanduser().resolve() != bound:
        return refuse(f"--workspace-root {args.workspace_root} does not match the "
                      f"trusted launch root {bound}")
    if args.owner is not None and str(args.owner) != env_owner:
        return refuse(f"--owner {args.owner!r} does not match the trusted launch "
                      f"owner {env_owner!r}")
    handlers = {"run": _run, "plan": _plan, "status": _status, "profile": _profile,
                "merge": _merge, "sample": _sample, "label-check": _label_check,
                "batch": _batch}
    try:
        result = handlers[args.command](args)
    except SystemExit as exc:
        # Post-parse job refusals answer in the same JSON envelope as other
        # errors, with the trusted owner distinguished from the requested one.
        # argparse usage errors (integer exit codes) keep their behavior.
        message = exc.code if isinstance(exc.code, str) else None
        if message is None:
            raise
        # The refusal is reported on stdout as the standard JSON envelope with
        # the trusted owner distinguished from the requested one; the
        # SystemExit itself is preserved for in-process callers and exit code.
        print(json.dumps({"ok": False, "command": args.command,
                          "trusted_owner": env_owner,
                          "requested_owner": getattr(args, "owner", None),
                          "error": message},
                         ensure_ascii=False))
        raise
    except Exception as exc:
        print(json.dumps({"ok": False, "command": args.command,
                          "trusted_owner": env_owner,
                          "requested_owner": getattr(args, "owner", None),
                          "error": type(exc).__name__ + ": " + str(exc)},
                         ensure_ascii=False))
        return 1
    if isinstance(result, int):
        # The handler already printed its own failure envelope and exit code.
        return result
    print(json.dumps({"ok": True, "command": args.command, "owner": env_owner,
                      "result": result},
                     ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
