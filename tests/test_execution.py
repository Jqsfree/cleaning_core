"""Execution contract: explicit choices, no implicit filtering, plan read-only,
failures before any request, and mock-based schema/retry/interrupt/resume/output
protection with identity-bound resume.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from conftest import (base_config, file_sha, make_biz, qc_options, read_output_csv,
                      trust, workspace_files)

import cleaning_core.pipeline.qc as qc_module
from cleaning_core.cli import main as cli_main
from cleaning_core.common.outputs import protected_output
from cleaning_core.data_io.streaming import IncrementalFrameWriter
from cleaning_core.pipeline.qc import run_qc, validate_config as validate_qc_config
from cleaning_core.pipeline.runner import Pipeline
from cleaning_core.pipeline.text_runtime import is_retryable_error

RESPONSE_SCHEMA = {
    "fields": {"quality": {"type": "enum", "values": ["pass", "fail"]},
               "note": {"type": "string"}},
    "label_field": "quality",
    "label_map": {"pass": "T", "fail": "F"},
    "output_fields": {"quality": "qc_quality"},
}


def test_requires_explicit_cli_choices(tmp_path):
    root = make_biz(tmp_path / "biz")
    trust(root, "biz")
    input_csv = str(root / "data" / "input.csv")
    base = ["run", "--workspace-root", str(root), "--owner", "biz", "--run-id", "r1",
            "--input", input_csv, "--stages", "prefilter"]
    with pytest.raises(SystemExit) as excinfo:
        cli_main(base)
    assert "rule-file" in str(excinfo.value)
    # text_qc without its mandatory options names every missing flag
    with pytest.raises(SystemExit) as excinfo:
        cli_main(["run", "--workspace-root", str(root), "--run-id", "r1",
                  "--input", input_csv, "--stages", "text_qc"])
    message = str(excinfo.value)
    for flag in ("provider", "model", "prompt", "input-field", "label-protocol",
                 "workers", "timeout", "sample", "seed", "requests-per-minute"):
        assert flag in message
    # routes are an explicit, separate requirement
    no_routes = {k: v for k, v in qc_options(root).items() if k != "routes"}
    with pytest.raises(ValueError):
        validate_qc_config(no_routes)
    # every stage requires its own options mapping at the library level
    with pytest.raises(ValueError):
        Pipeline({"run_id": "r1", "workspace_root": str(root),
                  "input": {"path": input_csv}, "stages": ["prefilter"]})
    with pytest.raises(ValueError):
        Pipeline({"run_id": "r1", "workspace_root": str(root),
                  "input": {"path": input_csv}, "stages": ["dedup"]})


def test_no_implicit_filter_keeps_one_second_and_43201_second_records(tmp_path):
    workspace = tmp_path / "biz"
    (workspace / "data").mkdir(parents=True)
    (workspace / "assets").mkdir()
    (workspace / "data" / "input.csv").write_text(
        "id,duration_seconds,text\n001,1,short\n002,43201,overnight\n003,3600,normal\n",
        encoding="utf-8")
    (workspace / "assets" / "rules.yaml").write_text(
        "prefilter: {}\n", encoding="utf-8")
    config = base_config(workspace, stages=("copy",))
    config.pop("prefilter", None)
    config["explicit_assets"] = []
    manifest = Pipeline(config).execute()
    output = read_output_csv(manifest["artifacts"]["result"]["path"])
    assert sorted(output["duration_seconds"]) == ["1", "3600", "43201"]
    assert len(output) == 3
    assert manifest["stage_stats"]["0"]["input_count"] == 3


def test_plan_is_read_only(tmp_path):
    workspace = make_biz(tmp_path / "biz")
    trust(workspace, "biz")
    before = workspace_files(workspace)
    result = cli_main(["plan", "--workspace-root", str(workspace), "--owner", "biz",
                       "--run-id", "r1", "--stages", "prefilter",
                       "--rule-file", str(workspace / "assets" / "rules.yaml"),
                       "--input", str(workspace / "data" / "input.csv")])
    assert result == 0
    assert workspace_files(workspace) == before
    pipeline = Pipeline(base_config(workspace))
    plan = pipeline.plan()
    assert plan["executable"] is True and plan["command"] == "run"
    assert workspace_files(workspace) == before
    # run --plan must not write the run directory, manifest or result either
    cli_main(["run", *sum(([k, v] for k, v in {
        "--workspace-root": str(workspace), "--owner": "biz", "--run-id": "r1",
        "--input": str(workspace / "data" / "input.csv")}.items()), []),
             "--stages", "prefilter", "--rule-file", str(workspace / "assets" / "rules.yaml"),
             "--plan"])
    assert workspace_files(workspace) == before
    assert not pipeline.run_dir.exists()


def test_invalid_model_parameters_fail_before_any_request(tmp_path):
    workspace = make_biz(tmp_path / "biz")
    good = qc_options(workspace)
    frame = pd.DataFrame({"id": ["001"], "text": ["hello"]})
    for over in ({"retries": 6}, {"retries": -1}, {"concurrency": 0},
                 {"timeout_seconds": 0}, {"sample_size": -1}, {"seed": True},
                 {"requests_per_minute": -1}, {"provider": "other"},
                 {"routes": {"T": "accept"}}, {"routes": None}, {"model": ""},
                 {"input_fields": []}):
        with pytest.raises(ValueError):
            validate_qc_config({**good, **over})
    with pytest.raises(ValueError):
        validate_qc_config({**good, "provider": "openai_compatible"})
    with pytest.raises(ValueError):
        validate_qc_config({**good, "request_options": {"temperature": 0.5}})
    # invalid protocol schema refuses before the checkpoint gets any row
    run_dir = tmp_path / "qc-run"
    with pytest.raises(ValueError):
        run_qc(frame, {**good, "retries": 6}, run_dir, "identity")
    assert not list(run_dir.glob("qc_checkpoint.sqlite3*"))


def test_retry_classification_without_network():
    class Carrier(Exception):
        def __init__(self, status=None):
            super().__init__("x")
            if status is not None:
                self.response = type("R", (), {"status_code": status})()
    assert is_retryable_error(Exception("transport")) is True
    assert is_retryable_error(Carrier(429)) is True
    assert is_retryable_error(Carrier(408)) is True
    assert is_retryable_error(Carrier(500)) is True
    assert is_retryable_error(Carrier(400)) is False
    assert is_retryable_error(Carrier(401)) is False
    assert is_retryable_error(Carrier(403)) is False


def test_non_tfu_json_schema_and_bad_outputs(tmp_path):
    frame = pd.DataFrame({"id": ["001", "002", "003", "004"], "text": ["a", "b", "c", "d"]})
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Judge: {{text}}", encoding="utf-8")
    config = qc_options(tmp_path, prompt=prompt, protocol="json_schema",
                        response_schema=RESPONSE_SCHEMA,
                        mock_responses={
                            "001": json.dumps({"quality": "pass", "note": "ok"}),
                            "002": json.dumps({"quality": "fail", "note": "bad"}),
                            "003": json.dumps({"quality": "excellent", "note": "x"}),  # bad enum
                            "004": "not json at all",
                        })
    out, stats = run_qc(frame, config, tmp_path / "run", "identity-1")
    assert list(out["qc_text_result"]) == ["T", "F", "ERROR", "ERROR"]
    assert list(out["qc_quality"].fillna("")) == ["pass", "fail", "", ""]
    assert list(out["qc_route"]) == ["accept", "reject", "error", "error"]
    assert stats["qc_error_count"] == 2
    # plain exact_tfu protocol also marks unknown vocabulary as ERROR
    out2, stats2 = run_qc(frame, qc_options(tmp_path, prompt=prompt,
                                            mock_response="maybe"),
                          tmp_path / "run2", "identity-1")
    assert set(out2["qc_text_result"]) == {"ERROR"}
    assert stats2["qc_error_count"] == 4


def test_retry_errors_resubmits_only_error_rows(tmp_path):
    frame = pd.DataFrame({"id": ["001", "002"], "text": ["a", "b"]})
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Judge: {{text}}", encoding="utf-8")
    config = qc_options(tmp_path, prompt=prompt,
                        mock_responses={"001": "T", "002": "no-such-label"})
    out, stats = run_qc(frame, config, tmp_path / "run", "identity-1")
    assert list(out["qc_text_result"]) == ["T", "ERROR"]
    config = qc_options(tmp_path, prompt=prompt,
                        mock_responses={"001": "T", "002": "F"})
    out, stats = run_qc(frame, config, tmp_path / "run", "identity-1", retry_errors=True)
    assert list(out["qc_text_result"]) == ["T", "F"]
    assert stats["qc_records"] == 2 and stats["qc_error_count"] == 0


def test_interrupt_then_resume_keeps_completed_chunk(tmp_path, monkeypatch):
    workspace = make_biz(tmp_path / "biz")
    config = base_config(workspace, stages=("prefilter", "text_qc"), chunk_size=1)
    config["text_qc"] = qc_options(workspace, mock_responses={"001": "T", "002": "F",
                                                              "003": "U"})
    original = qc_module._ask
    calls = {"n": 0}

    def flaky(record, cfg, prompt, limiter):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return original(record, cfg, prompt, limiter)

    def counting(record, cfg, prompt, limiter):
        calls["n"] += 1
        return original(record, cfg, prompt, limiter)

    monkeypatch.setattr(qc_module, "_ask", flaky)
    try:
        with pytest.raises(KeyboardInterrupt):
            Pipeline(config).execute()
    finally:
        monkeypatch.setattr(qc_module, "_ask", counting)
    assert calls["n"] == 2
    state = Pipeline(config).status()
    assert state["status"] == "interrupted"
    # an explicit resume finishes chunks 1-2 and never re-asks chunk 0
    manifest = Pipeline(config).execute(resume=True)
    assert manifest["status"] == "completed"
    assert calls["n"] == 4  # +2 for rows 002 and 003 only
    output = read_output_csv(manifest["artifacts"]["result"]["path"])
    assert list(output["id"]) == ["001", "002", "003"]
    assert list(output["qc_text_result"]) == ["T", "F", "U"]


def test_output_protection(tmp_path):
    workspace = make_biz(tmp_path / "biz")
    pipeline = Pipeline(base_config(workspace))
    pipeline.execute()
    with pytest.raises(FileExistsError):
        Pipeline(base_config(workspace)).execute()
    result = pipeline.run_dir / "result.csv"
    import pyarrow as pa
    schema = pa.Table.from_pandas(pd.DataFrame({"id": ["x"]}), preserve_index=False).schema
    writer = IncrementalFrameWriter(result, schema)
    writer.write(pd.DataFrame({"id": ["x"]}))
    with pytest.raises(FileExistsError):
        writer.publish()
    writer.close()
    writer.temp.unlink(missing_ok=True)
    # an output that would overwrite the input file is refused
    try:
        with protected_output(workspace / "data" / "input.csv",
                              inputs=[workspace / "data" / "input.csv"]):
            pass
        raised = None
    except (ValueError, FileExistsError) as exc:
        raised = exc
    assert isinstance(raised, (ValueError, FileExistsError)), raised
    # outputs are confined to the workbench area, so they can never alias data/
    from cleaning_core.workspace import Workspace
    with pytest.raises(ValueError):
        Workspace(workspace, owner="biz").output("data/copy.csv")


def _resume_workspace(tmp_path):
    workspace = make_biz(tmp_path / "biz")
    reference = workspace / "data" / "history.csv"
    reference.write_text("id\n009\n", encoding="utf-8")
    config = base_config(workspace, stages=("prefilter", "dedup"),
                         dedup={"id_column": "id", "references": [str(reference)]})
    Pipeline(config).execute()
    return workspace, config, reference


def test_resume_bound_to_source_reference_options_model_and_assets(tmp_path):
    workspace, config, reference = _resume_workspace(tmp_path)
    # unchanged resume succeeds
    Pipeline(config).execute(resume=True)
    # changed source
    mutated = workspace / "data" / "input.csv"
    original = mutated.read_text(encoding="utf-8")
    mutated.write_text(original + "010,extra\n", encoding="utf-8")
    with pytest.raises(ValueError):
        Pipeline(config).execute(resume=True)
    mutated.write_text(original, encoding="utf-8")
    # changed reference
    reference.write_text("id\n009\n010\n", encoding="utf-8")
    with pytest.raises(ValueError):
        Pipeline(config).execute(resume=True)
    reference.write_text("id\n009\n", encoding="utf-8")
    # changed asset (rules file content)
    rules = workspace / "assets" / "rules.yaml"
    rules_text = rules.read_text(encoding="utf-8")
    rules.write_text(rules_text.replace("main_rule", "main_rule2"), encoding="utf-8")
    with pytest.raises(ValueError):
        Pipeline(config).execute(resume=True)
    rules.write_text(rules_text, encoding="utf-8")
    # changed options and model
    for over in ({"prefilter": {"rules": [{"id": "other",
                                           "when": {"not_null": {"field": "text"}}}]}},
                 {"execution": {"chunk_size": 999}}):
        with pytest.raises(ValueError):
            Pipeline({**config, **over}).execute(resume=True)
    qc_config = base_config(workspace, stages=("text_qc",), run_id="qc-run")
    Pipeline(qc_config).execute()
    with pytest.raises(ValueError):
        Pipeline({**qc_config, "text_qc": {**qc_config["text_qc"], "model": "other"}}) \
            .execute(resume=True)
    with pytest.raises(ValueError):
        Pipeline({**qc_config, "owner": "someone-else"}).execute(resume=True)
