"""Smoke tests: package importability and basic capability on synthetic data."""
from __future__ import annotations

import json
import sqlite3

import pandas as pd
import pytest


def test_import_no_side_effects():
    import cleaning_core
    import cleaning_core.data_io
    import cleaning_core.pipeline
    assert cleaning_core.__version__


def test_exact_ids_survive_string_semantics(tmp_path):
    from cleaning_core.data_io import read_ids_exact
    path = tmp_path / "ids.csv"
    path.write_text("id\n001\nNA\n1\n001\n", encoding="utf-8")
    # unique-nonempty reader: 001 twice is allowed here? read_ids_exact is a set API.
    ids = read_ids_exact([path], column="id")
    assert ids == {"001", "NA", "1"}  # 001 and 1 distinct; NA kept as literal string


def test_exact_ids_reject_numeric_parquet(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from cleaning_core.data_io import read_ids_exact
    path = tmp_path / "ids.parquet"
    pq.write_table(pa.table({"id": pa.array([1, 2], type=pa.int64())}), path)
    with pytest.raises(ValueError):
        read_ids_exact([path], column="id")
    pq.write_table(pa.table({"id": pa.array(["001", "1"], type=pa.string())}), path)
    assert read_ids_exact([path], column="id") == {"001", "1"}


def test_dedup_exact_ids_and_reasons():
    from cleaning_core.pipeline.dedup import deduplicate
    frame = pd.DataFrame({"id": ["001", "1", "001", "x"], "v": ["a", "b", "c", "d"]})
    kept, dropped, stats = deduplicate(frame, {"id_column": "id", "references": []}, tmp_dir := "/tmp")
    assert list(kept["id"]) == ["001", "1", "x"]
    assert list(dropped["id"]) == ["001"]
    assert stats["batch_duplicate_count"] == 1


def test_dedup_requires_references():
    from cleaning_core.pipeline.dedup import deduplicate
    frame = pd.DataFrame({"id": ["001"]})
    with pytest.raises(ValueError):
        deduplicate(frame, {"id_column": "id"}, "/")


def test_merge_carries_memberships_and_conflicts():
    from cleaning_core.pipeline.merge import merge_frames
    a = pd.DataFrame({"id": ["001", "002"], "k": ["k1", ""], "label": ["T", "F"]})
    b = pd.DataFrame({"id": ["001"], "k": ["k2"], "label": ["T"]})
    merged, memberships, conflicts, stats = merge_frames(
        [a, b], id_column="id", category_columns=["k"], policy={"kind": "priority"})
    assert len(merged) == 2
    assert sorted(memberships["category"]) == ["k1", "k2"]
    assert any(c["column"] == "k" for c in conflicts)
    # Conflicting labels refuse without resolution
    b2 = pd.DataFrame({"id": ["001"], "k": ["k2"], "label": ["F"]})
    with pytest.raises(ValueError):
        merge_frames([a, b2], id_column="id", category_columns=["k"],
                     label_columns=["label"], policy={"kind": "priority"})
    # No policy at all refuses to choose
    with pytest.raises(ValueError):
        merge_frames([a, b], id_column="id", policy=None)


def test_prefilter_reasons_and_validation():
    from cleaning_core.pipeline.rules import prefilter, validate_rules
    frame = pd.DataFrame({"id": ["1", "2", "3"], "score": ["0.1", "5", ""]})
    config = {"rules": [{"id": "high", "when": {"numeric_range": {"field": "score", "min": 1}}}]}
    validate_rules(frame.columns, config)
    kept, dropped, stats = prefilter(frame, config)
    assert list(kept["id"]) == ["1", "3"]  # empty score is not a hit
    assert dropped["filter_reasons"].iloc[0].startswith("high")
    assert stats["retained_count"] == 2


def test_stratified_sample_deterministic_and_bound(tmp_path):
    from cleaning_core.sampling import stratified_sample
    pool = tmp_path / "pool.csv"
    rows = ["id,stratum"] + [f"{i:04d},{'a' if i % 2 else 'b'}" for i in range(40)]
    pool.write_text("\n".join(rows) + "\n", encoding="utf-8")
    selected, plan = stratified_sample(pool, stratum="stratum", seed=7)
    again, plan2 = stratified_sample(pool, stratum="stratum", seed=7)
    assert [r["id"] for r in selected] == [r["id"] for r in again]
    assert plan["selected_ids"] == plan2["selected_ids"]
    assert plan["population"]["sha256"] and plan["population"]["N"] == 40
    assert plan["selected_ids"]
    # filtered population recorded in the plan
    sel3, plan3 = stratified_sample(pool, stratum="stratum", seed=7,
                                    where={"exact": {"field": "stratum", "value": "a"}})
    assert plan3["N"] == 20 and plan3["filter"]


def test_workspace_rejects_foreign_and_escapes(tmp_path):
    from cleaning_core.workspace import Workspace
    root = tmp_path / "ws"
    (root / "data").mkdir(parents=True)
    ws = Workspace(root, owner="biz-a")
    inside = ws.validate("input", "data/input.csv", must_exist=False)
    assert str(inside).startswith(str(root))
    with pytest.raises(ValueError):
        ws.validate("input", str(tmp_path / "other" / "x.csv"))
    with pytest.raises(ValueError):
        ws.validate("input", "data/../../escape.csv")
    link = root / "data" / "link.csv"
    outside = tmp_path / "outside.csv"
    outside.write_text("id\n1\n", encoding="utf-8")
    link.symlink_to(outside)
    with pytest.raises(ValueError):
        ws.validate("input", "data/link.csv")
    # output under workbench only
    assert ws.validate("output", "workbench/run-1/result.csv", must_exist=False)
    with pytest.raises(ValueError):
        ws.validate("output", "data/result.csv", must_exist=False)
    # owner mismatch: another business cannot access this workspace
    with pytest.raises(ValueError):
        ws.validate("input", "data/input.csv", owner="biz-b", must_exist=False)


def test_qc_mock_run_and_durable_checkpoint(tmp_path):
    from cleaning_core.pipeline.qc import run_qc
    frame = pd.DataFrame({"id": ["001", "002"], "text": ["hello", "world"]})
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Classify: {{text}}", encoding="utf-8")
    config = {
        "provider": "mock", "model": "mock-model",
        "prompt_file": str(prompt), "input_fields": ["text"], "id_column": "id",
        "label_protocol": "exact_tfu",
        "routes": {"T": "accept", "F": "reject", "U": "review", "ERROR": "error"},
        "concurrency": 1, "retries": 0, "timeout_seconds": 5,
        "requests_per_minute": 0, "mock_responses": {"001": "T", "002": "F"},
    }
    out, stats = run_qc(frame, config, tmp_path / "run", "identity-1")
    assert list(out["qc_text_result"]) == ["T", "F"]
    assert stats["qc_error_count"] == 0
    # identity mismatch refuses checkpoint reuse
    with pytest.raises(ValueError):
        run_qc(frame, config, tmp_path / "run", "identity-2")


def test_qc_rejects_implicit_routes(tmp_path):
    from cleaning_core.pipeline.qc import validate_config
    with pytest.raises(ValueError):
        validate_config({"provider": "mock", "model": "m", "prompt_file": "p",
                         "input_fields": ["x"], "input_fields_count": None,
                         "label_protocol": "exact_tfu"})


def test_evaluation_counts_only():
    from cleaning_core.pipeline.evaluation import evaluate_filtering
    original = pd.DataFrame({"id": ["1", "2"], "human_label": ["T", "F"]})
    retained = pd.DataFrame({"id": ["1"]})
    result = evaluate_filtering(original, retained, "id")
    assert result["filtered_count"] == 1
    assert result["model_accuracy_validated"] is False


def test_label_counts_and_population_binding(tmp_path):
    from cleaning_core.data_io.validation import validate_label_counts, verify_population_binding
    frozen = tmp_path / "frozen.csv"
    frozen.write_text("id\n001\n002\n", encoding="utf-8")
    labeled = tmp_path / "labeled.csv"
    labeled.write_text("id,label\n001,T\n002,F\n", encoding="utf-8")
    stats = validate_label_counts(labeled, frozen, id_column="id", label_column="label")
    assert stats["label_counts"] == {"T": 1, "F": 1}
    assert stats["ids_equal"] and stats["sample_rows"] == 2
    gaps = verify_population_binding(frozen, None, {"N": 2}, frozen, id_column="id")
    assert gaps[0]["identical"]


def test_workspace_fresh_session_and_pipeline_paths(tmp_path):
    # Fresh workspace with no history and no projects/ directory works.
    from cleaning_core.workspace import Workspace
    root = tmp_path / "fresh"
    root.mkdir()
    ws = Workspace(root)
    assert ws.validate("output", "workbench/r1/out.csv", must_exist=False)


def test_cli_help_and_module_location():
    import cleaning_core.cli as cli
    import inspect
    assert "cleaning" in cli.build_parser().prog


def test_smoke_cli_run_mock(tmp_path):
    """End-to-end: prefilter+dedup+text_qc(mock) in a fresh workspace via Pipeline."""
    import yaml
    from cleaning_core.pipeline.runner import Pipeline
    root = tmp_path / "biz"
    (root / "data").mkdir(parents=True)
    (root / "assets").mkdir()
    (root / "delivery").mkdir()
    data = root / "data" / "input.csv"
    data.write_text("id,k,text\n001,k1,hello\n002,k1,world\n003,,x\n", encoding="utf-8")
    prompt = root / "assets" / "prompt.txt"
    prompt.write_text("Classify: {{text}}", encoding="utf-8")
    rules = root / "assets" / "rules.yaml"
    rules.write_text(yaml.dump({"prefilter": {"rules": [
        {"id": "drop_x", "when": {"exact": {"field": "text", "value": "x"}}}]}}), encoding="utf-8")
    config = {
        "owner": "biz", "run_id": "r1", "workspace_root": str(root),
        "input": {"path": "data/input.csv", "id_column": "id"},
        "execution": {"chunk_size": 10},
        "stages": ["prefilter", "dedup", "text_qc"],
        "prefilter": {"rules": [{"id": "drop_x",
                                 "when": {"exact": {"field": "text", "value": "x"}}}]},
        "dedup": {"id_column": "id", "references": []},
        "text_qc": {
            "provider": "mock", "model": "m", "prompt_file": str(prompt),
            "input_fields": ["text"], "id_column": "id",
            "label_protocol": "exact_tfu",
            "routes": {"T": "accept", "F": "reject", "U": "review", "ERROR": "error"},
            "concurrency": 1, "retries": 0, "timeout_seconds": 5, "sample_size": 0,
            "seed": 1, "cache": True, "requests_per_minute": 0,
            "mock_responses": {"001": "T", "002": "F"},
        },
    }
    pipeline = Pipeline(config)
    plan = pipeline.plan()
    assert plan["executable"] is True, plan["problems"]
    manifest = pipeline.execute()
    assert manifest["status"] == "completed"
    assert pipeline.status()["status"] == "completed"
    import pandas as pd
    output = pd.read_csv(manifest["artifacts"]["result"]["path"],
                         dtype=object, keep_default_na=False, encoding="utf-8-sig")
    assert list(output["id"]) == ["001", "002"]
    assert list(output["qc_text_result"]) == ["T", "F"]
    # re-run without resume refuses to overwrite
    with pytest.raises(FileExistsError):
        Pipeline(config).execute()
