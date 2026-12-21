"""OpenAI-compatible text QC with strict labels and durable per-row results."""
from __future__ import annotations

import json
import hashlib
import os
import sqlite3
import time
from collections import OrderedDict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from urllib.parse import urlsplit

from cleaning_core.common.atomic import atomic_json, file_lock
from cleaning_core.common.hashing import file_hash
from .text_runtime import RateLimiter, is_retryable_error, validate_runtime


LABELS = {"T", "F", "U"}
# Provider-specific request fields (e.g. enable_thinking) may be added, but never these.
RESERVED_REQUEST_KEYS = {"model", "messages", "temperature", "max_tokens"}


def validate_config(config):
    validate_runtime(workers=int(config.get("concurrency", 1)), retries=int(config.get("retries", 2)),
                     timeout=float(config.get("timeout_seconds", 60)))
    protocol = config.get("label_protocol", "exact_tfu")
    if protocol not in ("exact_tfu", "json_label", "json_schema"):
        raise ValueError(f"Unsupported output label protocol: {protocol}")
    routes = config.get("routes")
    if not isinstance(routes, dict) or any(
            not isinstance(value, str) or not value for value in routes.values()):
        raise ValueError("text_qc.routes must explicitly map every decision label "
                         "plus ERROR to nonempty route names")
    if protocol == "json_schema":
        schema = config.get("response_schema")
        fields = schema.get("fields") if isinstance(schema, dict) else None
        label_field = schema.get("label_field") if isinstance(schema, dict) else None
        label_map = schema.get("label_map") if isinstance(schema, dict) else None
        if not isinstance(fields, dict) or not fields or label_field not in fields:
            raise ValueError("json_schema requires fields and an included label_field")
        if not isinstance(fields[label_field], dict) or fields[label_field].get("type") != "enum":
            raise ValueError("response_schema.label_field must be an enum")
        label_values = fields[label_field].get("values", [])
        if label_map is not None:
            # Canonical mapping to T/F/U stays available, but is never forced:
            # a business may keep its own label classes unmapped.
            if not isinstance(label_map, dict) or set(label_map) != set(label_values) or any(
                    value not in LABELS for value in label_map.values()):
                raise ValueError("response_schema.label_map must map every label enum to T/F/U")
            if len(set(label_map.values())) != len(label_map):
                raise ValueError("response_schema.label_map must preserve distinct decision classes")
            decision_labels = set(label_map.values())
        else:
            # Custom label classes stay as-is; routes carry them directly.
            decision_labels = set(label_values)
        for name, spec in fields.items():
            if not isinstance(name, str) or not isinstance(spec, dict):
                raise ValueError("response_schema fields must map names to specifications")
            kind = spec.get("type")
            if kind == "enum":
                values = spec.get("values")
                if not isinstance(values, list) or not values or any(not isinstance(x, str) for x in values):
                    raise ValueError(f"Enum field {name} requires string values")
            elif kind != "string":
                raise ValueError(f"Unsupported response_schema field type for {name}: {kind}")
        if decision_labels - set(routes) or "ERROR" not in routes:
            raise ValueError("text_qc.routes must cover every decision label plus ERROR: "
                             + ", ".join(sorted(decision_labels | {"ERROR"})))
        outputs = schema.get("output_fields", {})
        if not isinstance(outputs, dict) or any(name not in fields for name in outputs):
            raise ValueError("response_schema.output_fields must map response fields")
        targets = list(outputs.values())
        if any(not isinstance(name, str) or not name for name in targets) or len(set(targets)) != len(targets):
            raise ValueError("response_schema output column names must be unique nonempty strings")
        reserved = {"human_label", "qc_text_result", "qc_raw_response", "qc_error_reason", "qc_run_id",
                    "qc_prompt_tokens", "qc_completion_tokens", "qc_cache_hit", "qc_route"}
        if reserved.intersection(targets):
            raise ValueError("response_schema cannot overwrite reserved or human-truth fields")
        evidence_field = schema.get("evidence_field")
        if evidence_field is not None:
            if (not isinstance(evidence_field, str) or evidence_field not in fields
                    or fields[evidence_field].get("type") != "string"):
                raise ValueError("response_schema.evidence_field must name a string field")
            evidence_labels = schema.get("evidence_required_for", ["T"])
            if (not isinstance(evidence_labels, list) or not evidence_labels
                    or any(label not in LABELS for label in evidence_labels)
                    or len(evidence_labels) != len(set(evidence_labels))):
                raise ValueError("response_schema.evidence_required_for must be unique T/F/U labels")
            max_evidence_chars = schema.get("max_evidence_chars", 200)
            if (isinstance(max_evidence_chars, bool) or not isinstance(max_evidence_chars, int)
                    or not 1 <= max_evidence_chars <= 1000):
                raise ValueError("response_schema.max_evidence_chars must be 1..1000")
        elif "evidence_required_for" in schema or "max_evidence_chars" in schema:
            raise ValueError("Evidence options require response_schema.evidence_field")
    else:
        if set(routes) != {*LABELS, "ERROR"}:
            raise ValueError("text_qc.routes must explicitly map T/F/U/ERROR to "
                             "nonempty route names for the " + protocol + " protocol")
    if config.get("provider") not in ("mock", "openai_compatible"):
        raise ValueError("provider must be explicitly mock or openai_compatible")
    options = config.get("request_options", {})
    if not isinstance(options, dict) or RESERVED_REQUEST_KEYS.intersection(options):
        raise ValueError("text_qc.request_options must be a mapping that does not set "
                         + ", ".join(sorted(RESERVED_REQUEST_KEYS)))
    try:
        json.dumps(options, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("text_qc.request_options must be JSON serializable") from exc
    if not config.get("model") or not config.get("input_fields"):
        raise ValueError("text_qc requires model and nonempty input_fields")
    if int(config.get("concurrency", 1)) < 1 or int(config.get("retries", 2)) < 0:
        raise ValueError("concurrency must be positive and retries cannot be negative")
    sample_size = config.get("sample_size", 0)
    if isinstance(sample_size, bool) or not isinstance(sample_size, int) or sample_size < 0:
        raise ValueError("text_qc.sample_size must be a nonnegative integer")
    if isinstance(config.get("seed", 42), bool) or not isinstance(config.get("seed", 42), int):
        raise ValueError("text_qc.seed must be an integer")
    import math
    if (not math.isfinite(float(config.get("timeout_seconds", 60))) or
            not math.isfinite(float(config.get("requests_per_minute", 0))) or
            float(config.get("timeout_seconds", 60)) <= 0 or float(config.get("requests_per_minute", 0)) < 0):
        raise ValueError("timeout must be positive and requests_per_minute cannot be negative")
    if config.get("provider") == "openai_compatible":
        base_url = config.get("base_url")
        if not isinstance(base_url, str) or not base_url:
            raise ValueError("openai_compatible provider requires base_url")
        parsed = urlsplit(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("base_url must be an HTTP(S) endpoint without embedded credentials or query parameters")
        key_name = config.get("api_key_env")
        if not isinstance(key_name, str) or not key_name:
            raise ValueError("api_key_env must name an environment variable")
        if not os.environ.get(key_name):
            raise RuntimeError("Required LLM API key environment variable is not set")
        try:
            import requests  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("Install cleaning-core with the llm extra for live text QC") from exc


def parse_label(value, protocol="exact_tfu"):
    if not isinstance(value, str): return "ERROR"
    value = value.strip()
    if protocol == "exact_tfu":
        return value if value in LABELS else "ERROR"
    if protocol == "json_label":
        try: payload = json.loads(value)
        except (json.JSONDecodeError, TypeError): return "ERROR"
        if (isinstance(payload, dict) and set(payload) == {"label"}
                and isinstance(payload["label"], str) and payload["label"] in LABELS):
            return payload["label"]
        return "ERROR"
    raise ValueError(f"Unsupported output label protocol: {protocol}")


def parse_response(value, config, source_text=None):
    """Return a normalized decision; optional evidence must quote source metadata."""
    protocol = config.get("label_protocol", "exact_tfu")
    if protocol != "json_schema":
        return parse_label(value, protocol), {}
    if not isinstance(value, str):
        return "ERROR", {}
    try:
        payload = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return "ERROR", {}
    schema = config["response_schema"]
    fields = schema["fields"]
    if not isinstance(payload, dict) or set(payload) != set(fields):
        return "ERROR", {}
    for name, spec in fields.items():
        item = payload[name]
        if spec["type"] == "string" and not isinstance(item, str):
            return "ERROR", {}
        if spec["type"] == "enum" and item not in spec["values"]:
            return "ERROR", {}
    raw_label = payload[schema["label_field"]]
    label_map = schema.get("label_map")
    label = label_map.get(raw_label) if label_map is not None else raw_label
    if label not in LABELS and label not in schema["fields"][schema["label_field"]].get("values", []):
        return "ERROR", {}
    evidence_field = schema.get("evidence_field")
    if evidence_field and label in schema.get("evidence_required_for", ["T"]):
        quote = payload[evidence_field].strip()
        if (not quote or len(quote) > schema.get("max_evidence_chars", 200)
                or not isinstance(source_text, str) or quote.casefold() not in source_text.casefold()):
            return "ERROR", {}
    extras = {target: payload[name] for name, target in schema.get("output_fields", {}).items()}
    return label, extras


def _ask(record, config, prompt, limiter):
    provider = config["provider"]
    text = "\n".join(f"{field}: {record.get(field, '')}" for field in config["input_fields"])
    rendered = prompt.replace("{{text}}", text)
    if provider == "mock":
        limiter.acquire(config.get("requests_per_minute", 0), rendered=rendered)
        usage = config.get("mock_usage", {"prompt_tokens": 0, "completion_tokens": 0})
        limiter.settle(usage)
        response = config.get("mock_responses", {}).get(str(record.get(config.get("id_column", "video_id"), "")), config.get("mock_response", "U"))
        label, extras = parse_response(response, config, text)
        return label, str(response), None if label != "ERROR" else "invalid_label_protocol", {"prompt_tokens": (usage or {}).get("prompt_tokens", 0), "completion_tokens": (usage or {}).get("completion_tokens", 0)}, extras
    if provider != "openai_compatible": raise ValueError(f"Unsupported QC provider: {provider}")
    import requests
    errors = []
    for attempt in range(config.get("retries", 2) + 1):
        limiter.acquire(config.get("requests_per_minute", 0), rendered=rendered)
        failure = None
        try:
            response = requests.post(
                    config["base_url"].rstrip("/") + "/chat/completions",
                    headers={"Authorization": "Bearer " + os.environ[config.get("api_key_env", "OPENAI_API_KEY")]},
                    json={**config.get("request_options", {}),
                          "model": config["model"], "messages": [{"role": "user", "content": rendered}],
                          "temperature": 0}, timeout=config.get("timeout_seconds", 60))
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            failure = exc
            payload = None
        # Accounting IO failures must abort the task, never masquerade as an LLM
        # ERROR or be swallowed by network retries.
        limiter.settle(payload.get("usage") if isinstance(payload, dict) else None)
        if failure is None:
            try:
                raw = payload["choices"][0]["message"]["content"]
                usage = payload.get("usage") or {}
                usage = {"prompt_tokens": int(usage.get("prompt_tokens", 0)),
                         "completion_tokens": int(usage.get("completion_tokens", 0))}
                label, extras = parse_response(raw, config, text)
                return label, raw, None if label != "ERROR" else "invalid_label_protocol", usage, extras
            except Exception as exc:
                failure = exc
        response = getattr(failure, "response", None)
        suffix = ":http_" + str(response.status_code) if response is not None else ""
        errors.append(type(failure).__name__ + suffix)
        # Authentication, permission and malformed-request errors are permanent.
        # Retrying them wastes budget and can trigger additional provider charges.
        if not is_retryable_error(failure):
            break
        if attempt < config.get("retries", 2): time.sleep(min(2 ** attempt, 30))
    return "ERROR", "", "; ".join(errors), {"prompt_tokens": 0, "completion_tokens": 0}, {}


def _request_key(record, config, prompt):
    text = "\n".join(f"{field}: {record.get(field, '')}" for field in config["input_fields"])
    rendered = prompt.replace("{{text}}", text)
    request = {"provider": config.get("provider", "openai_compatible"),
               "base_url": config.get("base_url"), "model": config["model"],
               "protocol": config.get("label_protocol", "exact_tfu"),
               "response_schema": config.get("response_schema"), "prompt": rendered}
    if config.get("request_options"):
        request["request_options"] = config["request_options"]
    if config.get("provider") == "mock":
        request["mock_response"] = config.get("mock_responses", {}).get(
            str(record.get(config.get("id_column", "video_id"), "")), config.get("mock_response", "U"))
    payload = json.dumps(request, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cached_request_key(record, config, prompt, cache):
    fields = tuple((name, str(record.get(name, ""))) for name in config["input_fields"])
    mock_value = None
    if config.get("provider") == "mock":
        mock_value = config.get("mock_responses", {}).get(
            str(record.get(config.get("id_column", "video_id"), "")), config.get("mock_response", "U"))
    signature = (fields, config.get("provider", "openai_compatible"), config.get("base_url"),
                 config["model"], config.get("label_protocol", "exact_tfu"),
                 json.dumps(config.get("response_schema"), sort_keys=True, ensure_ascii=False),
                 json.dumps(config.get("request_options") or None, sort_keys=True, ensure_ascii=False),
                 json.dumps(mock_value, ensure_ascii=False))
    if signature in cache:
        cache.move_to_end(signature)
        return cache[signature]
    value = _request_key(record, config, prompt)
    cache[signature] = value
    if len(cache) > 4096:
        cache.popitem(last=False)
    return value


def run_qc(frame, config, run_dir, identity, *, selected_row_keys=None, checkpoint_totals=True,
           retry_errors=False, row_key_prefix="", row_keys=None):
    run_dir = Path(run_dir)
    if run_dir.is_symlink():
        raise ValueError("QC run directory must not be a symlink")
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "qc_checkpoint.sqlite3"
    for path in (run_dir / ".qc.lock", checkpoint,
                 checkpoint.with_name(checkpoint.name + "-wal"),
                 checkpoint.with_name(checkpoint.name + "-shm")):
        if path.is_symlink():
            raise ValueError("QC checkpoint paths must not be symlinks: " + str(path))
    with file_lock(run_dir / ".qc.lock", blocking=False):
        return _run_qc_locked(frame, config, run_dir, identity,
                              selected_row_keys=selected_row_keys, checkpoint_totals=checkpoint_totals,
                              retry_errors=retry_errors, row_key_prefix=row_key_prefix,
                              row_keys=row_keys)


def _run_qc_locked(frame, config, run_dir, identity, *, selected_row_keys=None,
                   checkpoint_totals=True, retry_errors=False, row_key_prefix="", row_keys=None):
    validate_config(config)
    missing = [field for field in config["input_fields"] if field not in frame.columns]
    if missing: raise ValueError("QC input fields missing from data: " + ", ".join(missing))
    output_fields = {"qc_text_result", "qc_raw_response", "qc_error_reason", "qc_run_id", "qc_route",
                     "qc_prompt_tokens", "qc_completion_tokens"}
    if config.get("label_protocol") == "json_schema":
        output_fields.update(config["response_schema"].get("output_fields", {}).values())
    collision = output_fields & set(frame.columns)
    if collision: raise ValueError("Input already contains reserved QC fields: " + ", ".join(sorted(collision)))
    checkpoint_id = config.get("checkpoint_id_column")
    if row_keys is not None:
        # Explicit stable global row identities (used by the streaming runner so
        # checkpoint keys and sample selection never depend on the chunk size).
        row_keys = [str(value) for value in row_keys]
    elif checkpoint_id:
        if checkpoint_id not in frame.columns:
            raise ValueError(f"QC checkpoint row ID field missing: {checkpoint_id}")
        row_keys = [row_key_prefix + value for value in frame[checkpoint_id].astype(str).tolist()]
        if len(set(row_keys)) != len(row_keys):
            raise ValueError("QC checkpoint row IDs must be unique")
    else:
        row_keys = [row_key_prefix + str(i) for i in frame.index]
    if len(set(row_keys)) != len(row_keys):
        raise ValueError("QC checkpoint row IDs must be unique")
    sample_size = config.get("sample_size", 0)
    if selected_row_keys is not None:
        selected_keys = set(selected_row_keys)
    elif sample_size and sample_size < len(frame):
        # One-shot selection over this frame's stable row identities by
        # explicit-seed rank; never position- or chunk-size dependent.
        import hashlib
        identities = (frame[checkpoint_id].tolist() if checkpoint_id
                      else list(frame.index))
        ranked = sorted(range(len(frame)),
                        key=lambda i: hashlib.md5(
                            f"{config.get('seed', 42)}:{identities[i]}".encode()).hexdigest())
        selected_keys = {row_key_prefix + str(identities[i]) for i in ranked[:sample_size]}
    else:
        selected_keys = set(row_keys)
    selected_positions = [index for index, key in enumerate(row_keys) if key in selected_keys]
    prompt_path = Path(config["prompt_file"])
    prompt = prompt_path.read_text(encoding="utf-8")
    if "{{text}}" not in prompt:
        raise ValueError("QC prompt must include the {{text}} insertion marker")
    run_dir = Path(run_dir)
    checkpoint_path = run_dir / "qc_checkpoint.sqlite3"
    run_dir.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(checkpoint_path, timeout=30)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    db.execute("PRAGMA cache_size=-8192")
    db.execute("PRAGMA mmap_size=0")
    db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS responses (cache_key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS row_results (row_key TEXT PRIMARY KEY, cache_key TEXT NOT NULL, value TEXT, is_cache_hit INTEGER NOT NULL DEFAULT 0)")
    db.execute("CREATE INDEX IF NOT EXISTS row_results_cache ON row_results(cache_key)")
    db.commit()
    limiter = RateLimiter(config.get("requests_per_minute", 0))
    try:
        metadata = dict(db.execute("SELECT key, value FROM metadata"))
        existing_identity = metadata.get("identity")
        encoded_identity = json.dumps(identity, sort_keys=True, ensure_ascii=False)
        if existing_identity is not None and existing_identity != encoded_identity:
            raise ValueError("QC checkpoint identity changed")
        if existing_identity is None:
            with db:
                db.execute("INSERT INTO metadata(key,value) VALUES('identity',?)", (encoded_identity,))
        if retry_errors:
            # Explicit retry only: successful responses stay reusable, ERROR rows are resubmitted.
            with db:
                db.execute("DELETE FROM row_results WHERE value IS NOT NULL "
                           "AND json_extract(value, '$.qc_text_result') = 'ERROR'")
                error_keys = [row[0] for row in db.execute(
                    "SELECT cache_key FROM responses WHERE json_extract(value, '$.qc_text_result') = 'ERROR'")]
                for key in error_keys:
                    db.execute("DELETE FROM row_results WHERE cache_key=?", (key,))
                    db.execute("DELETE FROM responses WHERE cache_key=?", (key,))
        cache_enabled = bool(config.get("cache", True))
        workers = max(1, int(config.get("concurrency", 1)))
        # Keep at most twice the worker count submitted. Row-to-request associations are
        # committed before submission, so a restart can safely reschedule unfinished rows.
        max_in_flight = max(workers, int(config.get("max_in_flight", workers * 2)))
        if max_in_flight > workers * 4:
            raise ValueError("text_qc.max_in_flight may not exceed 4 * concurrency")
        futures = {}
        active_keys = set()
        request_key_cache = OrderedDict()
        pending_rows = []
        interrupted = None

        def flush_rows():
            if pending_rows:
                with db:
                    db.executemany("INSERT OR IGNORE INTO row_results(row_key,cache_key,value,is_cache_hit) VALUES(?,?,?,?)",
                                   pending_rows)
                pending_rows.clear()

        def finish_one(pool):
            nonlocal interrupted
            # Associations for duplicate requests must be durable before the response
            # transaction fills all rows waiting on that request.
            flush_rows()
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in done:
                cache_key, first_key = futures.pop(future)
                active_keys.discard(cache_key)
                try:
                    label, raw, error, tokens, extras = future.result()
                except (KeyboardInterrupt, sqlite3.Error, OSError) as exc:
                    interrupted = interrupted or exc
                    continue
                except Exception as exc:
                    label, raw, error, tokens, extras = "ERROR", "", "worker_exception:" + type(exc).__name__, {
                        "prompt_tokens": 0, "completion_tokens": 0}, {}
                response = {"qc_text_result": label, "qc_raw_response": raw,
                            "qc_error_reason": error, "qc_run_id": identity,
                            "qc_prompt_tokens": int(tokens["prompt_tokens"]),
                            "qc_completion_tokens": int(tokens["completion_tokens"]),
                            "qc_extra_fields": extras}
                encoded = json.dumps(response, ensure_ascii=False, allow_nan=False)
                with db:
                    db.execute("INSERT OR REPLACE INTO responses(cache_key,value) VALUES(?,?)", (cache_key, encoded))
                    db.execute("UPDATE row_results SET is_cache_hit=0 WHERE row_key=?", (first_key,))
                    db.execute("UPDATE row_results SET is_cache_hit=1 WHERE cache_key=? AND row_key<>? AND value IS NULL",
                               (cache_key, first_key))

        with ThreadPoolExecutor(max_workers=workers) as pool:
            try:
                for batch_start in range(0, len(selected_positions), 500):
                    if interrupted is not None: break
                    batch_positions = selected_positions[batch_start:batch_start + 500]
                    batch_keys = [row_keys[position] for position in batch_positions]
                    placeholders = ",".join("?" for _ in batch_keys)
                    prior_map = {}
                    if batch_keys:
                        prior_sql = ("SELECT row_key,cache_key,row_results.value,responses.value FROM row_results "
                                     "LEFT JOIN responses USING(cache_key) WHERE row_key IN (" + placeholders + ")")
                        prior_map = {key: (cache_key, value, response) for key, cache_key, value, response
                                     in db.execute(prior_sql, batch_keys)}
                    items = []
                    request_keys = []
                    for position, key in zip(batch_positions, batch_keys):
                        row = frame.iloc[position]
                        record = row.to_dict()
                        request_key = _cached_request_key(record, config, prompt, request_key_cache)
                        row_request_key = request_key if cache_enabled else request_key + ":" + key
                        prior = prior_map.get(key)
                        if prior and prior[0] != row_request_key:
                            raise ValueError("QC checkpoint request identity changed for row " + key)
                        if prior and (prior[1] is not None or prior[2] is not None):
                            continue
                        items.append((position, key, record, request_key, row_request_key))
                        if cache_enabled: request_keys.append(request_key)
                    response_map = {}
                    if request_keys:
                        unique_keys = list(dict.fromkeys(request_keys))
                        response_sql = "SELECT cache_key,value FROM responses WHERE cache_key IN (" + ",".join("?" for _ in unique_keys) + ")"
                        response_map = dict(db.execute(response_sql, unique_keys))
                    for position, key, record, request_key, row_request_key in items:
                        if interrupted is not None: break
                        cached_value = response_map.get(request_key) if cache_enabled else None
                        if cached_value:
                            pending_rows.append((key, row_request_key, None, 1))
                            if len(pending_rows) >= 256: flush_rows()
                            continue
                        pending_rows.append((key, row_request_key, None, 0))
                        active_key = request_key if cache_enabled else row_request_key
                        if active_key not in active_keys:
                            if len(futures) >= max_in_flight:
                                finish_one(pool)
                                if interrupted is not None: break
                            flush_rows()
                            # A bounded window may have completed this same request after
                            # response_map was read. Recheck durable state before paying again.
                            if cache_enabled and db.execute("SELECT 1 FROM responses WHERE cache_key=?",
                                                            (row_request_key,)).fetchone():
                                with db:
                                    db.execute("UPDATE row_results SET is_cache_hit=1 WHERE row_key=?", (key,))
                                continue
                            active_keys.add(active_key)
                            futures[pool.submit(_ask, record, config, prompt, limiter)] = (row_request_key, key)
                        elif len(pending_rows) >= 256:
                            flush_rows()
                flush_rows()
                while futures:
                    finish_one(pool)
            except BaseException as exc:
                limiter.stop(exc)
                for future in futures:
                    future.cancel()
                raise
        if interrupted is not None:
            raise interrupted
        default_fields = {"qc_text_result": "", "qc_raw_response": "", "qc_error_reason": "",
                          "qc_run_id": "", "qc_prompt_tokens": 0, "qc_completion_tokens": 0,
                          "qc_cache_hit": False}
        qc_columns = {name: [default] * len(frame) for name, default in default_fields.items()}
        routes = config.get("routes", {"T": "accept", "F": "reject", "U": "review", "ERROR": "error"})
        qc_columns["qc_route"] = ["not_sampled"] * len(frame)
        extra_fields = (config.get("response_schema", {}).get("output_fields", {}).values()
                        if config.get("label_protocol") == "json_schema" else ())
        for field in extra_fields: qc_columns[field] = [None] * len(frame)
        counts = {"qc_records": 0, "qc_error_count": 0, "qc_u_count": 0,
                  "qc_prompt_tokens": 0, "qc_completion_tokens": 0, "qc_cache_hits": 0}
        # Assemble output columns in bounded SQL batches. Avoid materializing a Python
        # dict (and nested result dict) for every record alongside the input DataFrame.
        for offset in range(0, len(row_keys), 500):
            keys = row_keys[offset:offset + 500]
            positions = {key: offset + index for index, key in enumerate(keys)}
            placeholders = ",".join("?" for _ in keys)
            if not placeholders: continue
            query = ("SELECT row_results.row_key,row_results.value,responses.value,row_results.is_cache_hit "
                     "FROM row_results LEFT JOIN responses USING(cache_key) WHERE row_results.row_key IN (" +
                     placeholders + ")")
            for key, row_value, response_value, cache_hit in db.execute(query, keys):
                value = row_value or response_value
                if value is None: continue
                decoded = json.loads(value)
                label = decoded.get("qc_text_result")
                if label not in routes or decoded.get("qc_run_id") != identity:
                    raise ValueError("QC checkpoint contains invalid row results")
                position = positions[key]
                for name in default_fields:
                    if name in decoded:
                        # None stays the declared "" default so per-chunk Parquet
                        # schemas never depend on which rows were sampled.
                        qc_columns[name][position] = decoded[name] if decoded[name] is not None else ""
                cache_hit = bool(cache_hit or decoded.get("qc_cache_hit", False))
                qc_columns["qc_cache_hit"][position] = cache_hit
                if cache_hit:
                    qc_columns["qc_prompt_tokens"][position] = 0
                    qc_columns["qc_completion_tokens"][position] = 0
                qc_columns["qc_route"][position] = routes[label]
                extras = decoded.get("qc_extra_fields") or {}
                for field in extra_fields: qc_columns[field][position] = extras.get(field)
                counts["qc_records"] += 1
                counts["qc_error_count"] += label == "ERROR"
                counts["qc_u_count"] += label == "U"
                if not cache_hit:
                    counts["qc_prompt_tokens"] += int(decoded.get("qc_prompt_tokens", 0))
                    counts["qc_completion_tokens"] += int(decoded.get("qc_completion_tokens", 0))
                counts["qc_cache_hits"] += cache_hit
        if counts["qc_records"] != len(selected_positions):
            raise RuntimeError("QC checkpoint is missing completed row results")
        payload_bytes = ((db.execute("SELECT COALESCE(SUM(length(row_key)+length(cache_key)),0) FROM row_results").fetchone()[0]
                         + db.execute("SELECT COALESCE(SUM(length(value)),0) FROM responses").fetchone()[0]
                         + db.execute("SELECT COALESCE(SUM(length(key)+length(value)),0) FROM metadata").fetchone()[0])
                         if checkpoint_totals else None)
        if checkpoint_totals:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        resource_state = limiter.snapshot()
    finally:
        if limiter is not None: limiter.close()
        db.close()
    output = frame.copy()
    for field, values in qc_columns.items(): output[field] = values
    # Deliberately never create or mutate human_label.
    checkpoint_bytes = sum(path.stat().st_size for path in (
        checkpoint_path, checkpoint_path.with_name(checkpoint_path.name + "-wal"),
        checkpoint_path.with_name(checkpoint_path.name + "-shm")) if path.exists())
    stats = {**counts, "qc_resources": resource_state, "qc_sample_size": len(selected_positions),
                    "qc_unprocessed_count": len(frame) - len(selected_positions),
                    "qc_checkpoint_bytes": checkpoint_bytes,
                    "qc_checkpoint_payload_bytes": int(payload_bytes) if payload_bytes is not None else None,
                    "qc_checkpoint_format": "sqlite3"}
    stats["estimated_cost"] = None
    return output, stats
