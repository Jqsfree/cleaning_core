"""Business isolation: one bound workspace can never touch another root.

Two synthetic businesses with identical filenames, the same run ID, the same
video IDs and conflicting rules. A's own rules succeed; every file kind from B
(rules, prompt, schema, category table, dedup references, historical delivery,
labels, sample plans, cache, checkpoints, logs, outputs) is rejected under both
plan and run, leaving no output files and no model calls. A->B->A in one
process shows no state carry-over.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from conftest import (base_config, file_sha, make_biz, qc_options, read_output_csv,
                      workspace_files)

from cleaning_core.pipeline.runner import Pipeline
from cleaning_core.workspace import Workspace

DROP_001 = {"exact": {"field": "id", "value": "001"}}
KEEP_ALL = {"empty": {"field": "text"}}


def test_own_rules_succeed_and_conflicting_rules_differ(tmp_path):
    a = make_biz(tmp_path / "a", rule_when=KEEP_ALL)
    b = make_biz(tmp_path / "b", rule_when=DROP_001)
    # Identical filenames, run ID and video IDs; only the rule content differs.
    assert (a / "data" / "input.csv").name == (b / "data" / "input.csv").name
    manifest_a = Pipeline(base_config(a)).execute()
    manifest_b = Pipeline(base_config(b)).execute()
    assert manifest_a["status"] == manifest_b["status"] == "completed"
    assert list(read_output_csv(manifest_a["artifacts"]["result"]["path"])["id"]) == \
        ["001", "002", "003"]
    assert list(read_output_csv(manifest_b["artifacts"]["result"]["path"])["id"]) == \
        ["002", "003"]


def _reject_case(tmp_path, request, *, config, workspace):
    """A foreign-path config must fail before any workspace file appears."""
    before = workspace_files(workspace)
    with pytest.raises(Exception) as excinfo:
        Pipeline(config).plan()
    assert "outside the workspace" in str(excinfo.value) or \
        "Symlink escapes" in str(excinfo.value) or \
        "must stay under" in str(excinfo.value)
    with pytest.raises(Exception):
        Pipeline(config).execute()
    assert workspace_files(workspace) == before


def test_plan_and_run_reject_foreign_rules(tmp_path):
    a = make_biz(tmp_path / "a", rule_when=KEEP_ALL)
    b = make_biz(tmp_path / "b", rule_when=DROP_001)
    _reject_case(tmp_path, None, workspace=a,
                 config=base_config(a, rule_asset=b / "assets" / "rules.yaml"))


def test_plan_and_run_reject_foreign_plain_csv_reference(tmp_path):
    a = make_biz(tmp_path / "a")
    b = make_biz(tmp_path / "b")
    config = base_config(a, stages=("prefilter", "dedup"),
                         dedup={"id_column": "id", "references": [str(b / "data" / "input.csv")]})
    plan = Pipeline(config).plan()
    assert plan["executable"] is False and plan["problems"]
    with pytest.raises(ValueError):
        Pipeline(config).execute()
    assert not (a / "workbench" / "runs" / "r1").exists()


def test_foreign_prompt_schema_category_and_delivery_rejected(tmp_path):
    a = make_biz(tmp_path / "a")
    b = make_biz(tmp_path / "b")
    (b / "delivery" / "history.csv").write_text("id\n001\n", encoding="utf-8")
    # B's prompt under A's text_qc stage
    _reject_case(tmp_path, None, workspace=a, config=base_config(
        a, stages=("prefilter", "text_qc"),
        text_qc=qc_options(a, prompt=b / "assets" / "prompt.txt"),
        extra_assets=[b / "assets" / "prompt.txt"]))
    # B's schema asset referenced from A's run
    _reject_case(tmp_path, None, workspace=a,
                 config=base_config(a, extra_assets=[b / "assets" / "schema.yaml"]))
    # B's category table asset referenced from A's run
    _reject_case(tmp_path, None, workspace=a,
                 config=base_config(a, extra_assets=[b / "assets" / "categories.yaml"]))
    # B's historical delivery referenced as dedup history
    config = base_config(a, stages=("prefilter", "dedup"),
                         dedup={"id_column": "id",
                                "references": [str(b / "delivery" / "history.csv")]})
    with pytest.raises(ValueError):
        Pipeline(config).execute()
    assert not (a / "workbench" / "runs" / "r1").exists()


@pytest.mark.parametrize("kind", ["labels", "sample_plan", "cache", "checkpoint",
                                  "log", "output", "status", "workbench"])
def test_state_kinds_reject_foreign_paths(tmp_path, kind):
    a = make_biz(tmp_path / "a")
    b = make_biz(tmp_path / "b")
    ws = Workspace(a, owner="biz-a")
    foreign = b / "workbench" / f"{kind}.bin"
    foreign.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError):
        ws.validate(kind, foreign, must_exist=None)
    # Owner mismatch is refused even for an inside path.
    with pytest.raises(ValueError):
        ws.validate(kind, "workbench/own.bin", owner="biz-b", must_exist=None)


def test_path_aliases_ok_but_symlink_escape_rejected(tmp_path):
    a = make_biz(tmp_path / "a")
    b = make_biz(tmp_path / "b")
    ws = Workspace(a, owner="biz-a")
    # A redundant alias of the same inside file is accepted; any ".." component
    # is rejected as traversal by design.
    resolved = ws.input("./data/./input.csv")
    assert resolved == (a / "data" / "input.csv").resolve()
    with pytest.raises(ValueError):
        ws.input("data/../data/input.csv")
    # A symlink inside A pointing at B's file is refused for every kind.
    (a / "data" / "stolen.csv").symlink_to(b / "data" / "input.csv")
    with pytest.raises(ValueError):
        ws.input("data/stolen.csv")
    config = base_config(a, input_path="data/stolen.csv")
    with pytest.raises(ValueError):
        Pipeline(config)
    # A nested reference that genuinely lives inside A is accepted.
    nested = a / "data" / "refs" / "nested.csv"
    nested.parent.mkdir(parents=True)
    nested.write_text("id\n003\n", encoding="utf-8")
    config = base_config(a, stages=("prefilter", "dedup"),
                         dedup={"id_column": "id", "references": [str(nested)]})
    assert Pipeline(config).plan()["executable"] is True


def test_status_and_resume_never_cross_businesses(tmp_path):
    a = make_biz(tmp_path / "a", rule_when=KEEP_ALL)
    b = make_biz(tmp_path / "b", rule_when=DROP_001)
    Pipeline(base_config(a)).execute()
    before = json.loads((a / "workbench" / "runs" / "r1" / ".state" / "manifest.json")
                        .read_text(encoding="utf-8"))
    # B's config pointed at A's workspace: construction must refuse B's rule file.
    with pytest.raises(ValueError):
        Pipeline(base_config(a, rule_asset=b / "assets" / "rules.yaml"))
    # Overwriting A's own rule asset (same filename) invalidates resume of A's run.
    (a / "assets" / "rules.yaml").write_text(yaml.dump({"prefilter": {"rules": [
        {"id": "main_rule", "when": DROP_001}]}}), encoding="utf-8")
    with pytest.raises(FileExistsError):
        Pipeline(base_config(a)).execute()  # a new run over an existing run directory
    with pytest.raises(ValueError):
        Pipeline(base_config(a)).execute(resume=True)  # asset identity changed
    # The recorded run itself is untouched by the rejected attempts.
    after = json.loads((a / "workbench" / "runs" / "r1" / ".state" / "manifest.json")
                       .read_text(encoding="utf-8"))
    assert after == before
    assert Pipeline(base_config(a)).status() == before


def test_same_process_a_b_a_no_carry_over(tmp_path):
    a = make_biz(tmp_path / "a", rule_when=KEEP_ALL)
    b = make_biz(tmp_path / "b", rule_when=DROP_001)
    manifest_a = Pipeline(base_config(a)).execute()
    manifest_b = Pipeline(base_config(b)).execute()
    output_a = manifest_a["artifacts"]["result"]["path"]
    sha_a = file_sha(output_a)
    # A again: still refuses a plain re-run and its record is unchanged.
    with pytest.raises(FileExistsError):
        Pipeline(base_config(a)).execute()
    assert file_sha(output_a) == sha_a
    resumed = Pipeline(base_config(a)).execute(resume=True)
    assert resumed["status"] == "completed"
    assert file_sha(resumed["artifacts"]["result"]["path"]) == sha_a
    assert list(read_output_csv(output_a)["id"]) == ["001", "002", "003"]
    assert list(read_output_csv(manifest_b["artifacts"]["result"]["path"])["id"]) == ["002", "003"]


def test_rejection_leaves_no_output_and_no_model_calls(tmp_path):
    a = make_biz(tmp_path / "a", rule_when=KEEP_ALL)
    b = make_biz(tmp_path / "b", rule_when=DROP_001)
    config = base_config(a, stages=("prefilter", "text_qc"),
                         rule_asset=b / "assets" / "rules.yaml")
    with pytest.raises(ValueError):
        Pipeline(config).execute()
    # Nothing was created anywhere in A: no run directory, no checkpoint, no
    # QC state, so no model call could have happened.
    assert workspace_files(a) == ["assets/categories.yaml", "assets/prompt.txt",
                                  "assets/rules.yaml", "assets/schema.yaml",
                                  "data/input.csv"]
