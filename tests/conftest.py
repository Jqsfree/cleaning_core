"""Shared synthetic-workspace helpers for the contract tests.

Everything here uses pytest tmp_path; no real business data and no network.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import yaml


def file_sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_biz(root, *, rule_when=None, rows=None):
    """Create one synthetic business workspace with the standard layout."""
    root = Path(root)
    for area in ("data", "assets", "delivery", "workbench"):
        (root / area).mkdir(parents=True, exist_ok=True)
    rows = rows or [("001", "hello world"), ("002", "second clip"), ("003", "third clip")]
    (root / "data" / "input.csv").write_text(
        "id,text\n" + "".join(f"{i},{t}\n" for i, t in rows), encoding="utf-8")
    (root / "assets" / "rules.yaml").write_text(yaml.dump({"prefilter": {"rules": [
        {"id": "main_rule", "when": rule_when or {"empty": {"field": "text"}}}]}}),
        encoding="utf-8")
    (root / "assets" / "prompt.txt").write_text("Classify this clip: {{text}}", encoding="utf-8")
    (root / "assets" / "schema.yaml").write_text(yaml.dump({"columns": {
        "id": {"type": "string", "required": True},
        "text": {"type": "string", "required": True}}}), encoding="utf-8")
    (root / "assets" / "categories.yaml").write_text(yaml.dump({"categories": ["k1", "k2"]}),
                                                     encoding="utf-8")
    return root


def qc_options(root, *, prompt=None, protocol="exact_tfu", response_schema=None, **over):
    options = {
        "provider": "mock", "model": "mock-model",
        "prompt_file": str(Path(prompt) if prompt else Path(root) / "assets" / "prompt.txt"),
        "input_fields": ["text"], "id_column": "id", "label_protocol": protocol,
        "routes": {"T": "accept", "F": "reject", "U": "review", "ERROR": "error"},
        "concurrency": 1, "retries": 0, "timeout_seconds": 5, "sample_size": 0,
        "seed": 1, "cache": True, "requests_per_minute": 0, "mock_response": "T",
    }
    if protocol == "json_schema":
        options["response_schema"] = response_schema
    options.update(over)
    return options


def base_config(root, *, stages=("prefilter",), rule_asset=None, run_id="r1", owner=None,
                chunk_size=10, input_path="data/input.csv", extra_assets=(), **over):
    root = Path(root)
    rule_asset = Path(rule_asset) if rule_asset else root / "assets" / "rules.yaml"
    config = {
        "owner": owner, "run_id": run_id, "workspace_root": str(root),
        "input": {"path": input_path, "id_column": "id"},
        "execution": {"chunk_size": chunk_size}, "stages": list(stages),
        "explicit_assets": [{"path": str(rule_asset), "sha256": file_sha(rule_asset)}],
    }
    if "prefilter" in stages:
        config["prefilter"] = yaml.safe_load(rule_asset.read_text(encoding="utf-8"))["prefilter"]
    if "dedup" in stages:
        config["dedup"] = {"id_column": "id", "references": []}
    if "text_qc" in stages:
        config["text_qc"] = qc_options(root)
        config["explicit_assets"].append(
            {"path": str(config["text_qc"]["prompt_file"]),
             "sha256": file_sha(config["text_qc"]["prompt_file"])})
    for asset in extra_assets:
        config["explicit_assets"].append({"path": str(asset), "sha256": file_sha(asset)})
    config.update(over)
    return config


def read_output_csv(path):
    import pandas as pd
    return pd.read_csv(path, dtype=object, keep_default_na=False, encoding="utf-8-sig")


def workspace_files(root):
    """Every file currently inside a workspace (for no-write assertions)."""
    return sorted(str(p.relative_to(root)) for p in Path(root).rglob("*") if p.is_file())


@pytest.fixture(autouse=True)
def _fresh_trusted_binding():
    """Each test starts with no process-wide trusted root binding and no
    trusted-launcher environment."""
    from cleaning_core.workspace import _reset_trusted_root
    import os
    _reset_trusted_root()
    saved = {k: os.environ.pop(k) for k in ("CLEANING_TRUSTED_ROOT",
                                            "CLEANING_TRUSTED_OWNER")
             if k in os.environ}
    yield
    _reset_trusted_root()
    os.environ.update(saved)


def trust(root, owner="biz"):
    """Simulate the trusted launcher for in-process CLI calls: the installed
    CLI reads these environment variables at process start."""
    import os
    os.environ["CLEANING_TRUSTED_ROOT"] = str(root)
    os.environ["CLEANING_TRUSTED_OWNER"] = owner


def cli_env(root, owner="biz"):
    """Subprocess environment with the trusted launch context established."""
    import os
    env = dict(os.environ)
    env["CLEANING_TRUSTED_ROOT"] = str(root)
    env["CLEANING_TRUSTED_OWNER"] = owner
    return env
