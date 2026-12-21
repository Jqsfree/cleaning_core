"""Engineering-fix regressions: trusted binding, no-clobber outputs, run/validate
consistency, one-shot QC sampling, lossless dedup memberships and label identity.

Every test here first reproduced a defect before the underlying fix; they stay
as permanent coverage. All data is synthetic; OS-level (non-application)
filesystem isolation is asserted separately and reported as unverified.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from conftest import (base_config, cli_env, file_sha, make_biz, qc_options,
                      read_output_csv, trust, workspace_files)

from cleaning_core.cli import main as cli_main
from cleaning_core.pipeline.runner import Pipeline
from cleaning_core.workspace import Workspace, bind_trusted_context, bind_trusted_root, trusted_owner, trusted_root

RUN = [sys.executable, "-B", "-m", "cleaning_core.cli"]


def _cli(*args, cwd, owner="biz-a"):
    root = next(value for flag, value in zip(args, args[1:])
                if flag == "--workspace-root")
    env = cli_env(root, owner)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    env["PATH"] = "/usr/bin:/bin"
    return subprocess.run([*RUN, *args], capture_output=True, text=True, cwd=cwd, env=env)


# ---------------------------------------------------------------- P0-1 binding

def test_trusted_root_binding_rejects_job_root_swap(tmp_path):
    a = make_biz(tmp_path / "a")
    b = make_biz(tmp_path / "b")
    bind_trusted_root(a)
    assert trusted_root() == a.resolve()
    # A job-provided root can never replace the trusted binding.
    with pytest.raises(ValueError):
        Workspace(b, owner="biz-b")
    config = base_config(b)  # job config points the pipeline at B's root
    with pytest.raises(ValueError):
        Pipeline(config)
    with pytest.raises(ValueError):
        Pipeline(config).plan()
    assert workspace_files(b) == ["assets/categories.yaml", "assets/prompt.txt",
                                  "assets/rules.yaml", "assets/schema.yaml",
                                  "data/input.csv"]


def test_bind_twice_with_different_root_fails(tmp_path):
    a = make_biz(tmp_path / "a")
    b = make_biz(tmp_path / "b")
    bind_trusted_root(a)
    with pytest.raises(ValueError):
        bind_trusted_root(b)


def test_hardlinked_foreign_input_rejected(tmp_path):
    a = make_biz(tmp_path / "a")
    b = make_biz(tmp_path / "b")
    foreign = b / "data" / "input.csv"
    link = a / "data" / "linked.csv"
    import os
    os.link(foreign, link)
    ws = Workspace(a, owner="biz-a")
    with pytest.raises(ValueError):
        ws.input("data/linked.csv")


def test_merge_sample_label_check_cli_isolation(tmp_path):
    a = make_biz(tmp_path / "a")
    b = make_biz(tmp_path / "b")
    before = workspace_files(a)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    # merge: every source must live inside the bound workspace
    result = _cli("merge", "--workspace-root", str(a), "--owner", "biz-a",
                  "--source", str(b / "data" / "input.csv"),
                  "--id-column", "id", "--output", str(a / "workbench" / "m.csv"),
                  cwd=cwd)
    assert result.returncode == 1 and "outside the workspace" in (result.stdout + result.stderr)
    # sample: pool outside the workspace is refused
    result = _cli("sample", "--workspace-root", str(a), "--owner", "biz-a",
                  "--pool", str(b / "data" / "input.csv"), "--stratum", "text",
                  "--confidence", "0.9", "--margin", "0.05", "--seed", "1",
                  "--output-dir", str(a / "workbench" / "s"), cwd=cwd)
    assert result.returncode == 1 and "outside the workspace" in (result.stdout + result.stderr)
    # label-check: labeled copy outside the workspace is refused
    result = _cli("label-check", "--workspace-root", str(a), "--owner", "biz-a",
                  "--labeled", str(b / "data" / "input.csv"),
                  "--label-column", "text", "--valid-label", "hello", cwd=cwd)
    assert result.returncode == 1 and "outside the workspace" in (result.stdout + result.stderr)
    assert workspace_files(a) == before
    assert not (a / "workbench" / "m.csv").exists()
    assert not (a / "workbench" / "s").exists()


def test_merge_sample_label_check_success_inside_workspace(tmp_path):
    a = make_biz(tmp_path / "a")
    (a / "data" / "pool.csv").write_text(
        "id,stratum,label\n001,s1,T\n002,s2,F\n003,s1,T\n", encoding="utf-8")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    result = _cli("merge", "--workspace-root", str(a), "--owner", "biz-a",
                  "--source", str(a / "data" / "pool.csv"), "--id-column", "id",
                  "--policy", "first",
                  "--output", str(a / "workbench" / "merged.csv"), cwd=cwd)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["result"]["merged_ids"] == 3
    result = _cli("sample", "--workspace-root", str(a), "--owner", "biz-a",
                  "--pool", str(a / "data" / "pool.csv"), "--stratum", "stratum",
                  "--confidence", "0.9", "--margin", "0.3", "--seed", "1",
                  "--output-dir", str(a / "workbench" / "sample-out"), cwd=cwd)
    assert result.returncode == 0, result.stdout + result.stderr
    result = _cli("label-check", "--workspace-root", str(a), "--owner", "biz-a",
                  "--labeled", str(a / "data" / "pool.csv"), "--frozen",
                  str(a / "workbench" / "sample-out" / "stratified_sample.csv"),
                  "--label-column", "label", "--valid-label", "T", "--valid-label", "F", cwd=cwd)
    assert result.returncode == 0, result.stdout + result.stderr
    stats = json.loads(result.stdout)["result"]
    assert "rate" not in json.dumps(stats)


def test_resume_rejects_foreign_manifest_outputs(tmp_path):
    a = make_biz(tmp_path / "a")
    b = make_biz(tmp_path / "b")
    pipeline = Pipeline(base_config(a))
    manifest = pipeline.execute()
    # A foreign run record claims B's file as A's artifact.
    record_path = pipeline.manifest_path
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["artifacts"]["result"]["path"] = str(b / "data" / "input.csv")
    record_path.write_text(json.dumps(record), encoding="utf-8")
    check = Pipeline(base_config(a)).run_check(Pipeline(base_config(a))._identity())
    assert check["status"] == "failed" and any("outside" in p or "workspace" in p
                                               for p in check["problems"])
    with pytest.raises(ValueError):
        Pipeline(base_config(a)).execute(resume=True)


# ------------------------------------------------------------- P0-2 no-clobber

def test_pipeline_construction_creates_nothing(tmp_path):
    workspace = make_biz(tmp_path / "biz")
    before = workspace_files(workspace)
    pipeline = Pipeline(base_config(workspace))
    assert workspace_files(workspace) == before
    assert not pipeline.run_dir.exists()
    pipeline.plan()
    assert workspace_files(workspace) == before


def test_run_plan_and_status_leave_workspace_unchanged(tmp_path):
    workspace = make_biz(tmp_path / "biz")
    pipeline = Pipeline(base_config(workspace))
    manifest = pipeline.execute()
    def snapshot():
        return {str(p.relative_to(workspace)): file_sha(p)
                for p in Path(workspace).rglob("*") if p.is_file()}
    after_run = snapshot()
    Pipeline(base_config(workspace)).plan(resume=True)
    Pipeline(base_config(workspace)).status()
    assert snapshot() == after_run


def test_merge_existing_memberships_survive_without_combined(tmp_path):
    """A pre-existing memberships file with no main output is an invalid group:
    the merge is refused, the old file keeps its exact bytes and no new
    counterpart appears."""
    a = make_biz(tmp_path / "a")
    (a / "data" / "s.csv").write_text("id,k\n001,k1\n002,k2\n", encoding="utf-8")
    out = a / "workbench" / "combined.csv"
    memberships = out.with_name("combined-memberships.csv")
    memberships.parent.mkdir(parents=True, exist_ok=True)
    memberships.write_text("id,category_column,category\n009,keep,old\n", encoding="utf-8")
    kept = memberships.read_text(encoding="utf-8")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    result = _cli("merge", "--workspace-root", str(a), "--owner", "biz-a",
                  "--source", str(a / "data" / "s.csv"), "--id-column", "id",
                  "--category-column", "k",
                  "--policy", "first", "--output", str(out), cwd=cwd)
    assert result.returncode == 1 and "Refusing to overwrite" in (result.stdout + result.stderr)
    assert not out.exists()
    # the pre-existing memberships file is untouched, byte for byte
    assert memberships.read_text(encoding="utf-8") == kept
    assert list(read_output_csv(memberships)["id"]) == ["009"]


def test_merge_failure_produces_no_partial_output(tmp_path):
    a = make_biz(tmp_path / "a")
    (a / "data" / "ok.csv").write_text("id,k\n001,k1\n", encoding="utf-8")
    (a / "data" / "bad.csv").write_text("", encoding="utf-8")  # unparsable
    out = a / "workbench" / "combined.csv"
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    result = _cli("merge", "--workspace-root", str(a), "--owner", "biz-a",
                  "--source", str(a / "data" / "ok.csv"),
                  "--source", str(a / "data" / "bad.csv"),
                  "--id-column", "id", "--category-column", "k",
                  "--policy", "first", "--output", str(out), cwd=cwd)
    assert result.returncode == 1
    assert not out.exists()
    assert not out.with_name("combined-memberships.csv").exists()


# ------------------------------------------------- P0-3 run/validate agreement

def test_missing_required_column_fails_run_like_validate(tmp_path):
    workspace = make_biz(tmp_path / "biz")
    config = base_config(workspace, stages=("prefilter", "text_qc"))
    config["schema"] = {"columns": {"id": {"type": "string", "required": True},
                                    "text": {"type": "string", "required": True},
                                    "score": {"type": "integer", "required": True}}}
    config["explicit_assets"].append({"path": str(workspace / "assets" / "schema.yaml"),
                                      "sha256": file_sha(workspace / "assets" / "schema.yaml")})
    with pytest.raises(ValueError):
        Pipeline(config).validate()
    before = workspace_files(workspace)
    with pytest.raises(ValueError):
        Pipeline(config).execute()
    assert not (workspace / "workbench" / "runs" / "r1" / "result.csv").exists()


def test_numeric_parquet_ids_rejected_in_run(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    workspace = make_biz(tmp_path / "biz")
    (workspace / "data" / "input.csv").unlink()
    pq.write_table(pa.table({"id": pa.array([1, 2, 3], type=pa.int64()),
                             "text": pa.array(["a", "b", "c"])}),
                   workspace / "data" / "input.parquet")
    config = base_config(workspace, input_path="data/input.parquet")
    with pytest.raises(ValueError):
        Pipeline(config).validate()
    with pytest.raises(ValueError):
        Pipeline(config).execute()
    assert not (workspace / "workbench" / "runs" / "r1" / "result.parquet").exists()


def test_resume_identity_binds_executing_code_hash(tmp_path):
    workspace = make_biz(tmp_path / "biz")
    pipeline = Pipeline(base_config(workspace))
    manifest = pipeline.execute()
    assert manifest["code_version"]["package_version"]
    assert any(v for v in manifest["code_version"]["source_sha256"].values())
    identity = pipeline._identity()
    assert identity["code_version"] == manifest["code_version"]
    # same code re-verifies on resume
    assert Pipeline(base_config(workspace)).execute(resume=True)["status"] == "completed"


# --------------------------------------------------- P0-4 one-shot QC sampling

SIX_IDS = [f"10{i}" for i in range(6)]


def _sampling_workspace(tmp_path, chunk_size):
    workspace = tmp_path / f"biz-{chunk_size}"
    (workspace / "data").mkdir(parents=True)
    (workspace / "assets").mkdir()
    (workspace / "assets" / "prompt.txt").write_text("Judge: {{text}}", encoding="utf-8")
    (workspace / "data" / "input.csv").write_text(
        "id,text\n" + "".join(f"{i},t{i}\n" for i in SIX_IDS), encoding="utf-8")
    (workspace / "assets" / "rules.yaml").write_text(
        "prefilter:\n  rules: []\n", encoding="utf-8")
    config = base_config(workspace, stages=("text_qc",), chunk_size=chunk_size)
    config.pop("prefilter", None)
    config["explicit_assets"] = []
    config["text_qc"] = qc_options(workspace, sample_size=1, seed=5,
                                   mock_responses={i: "T" for i in SIX_IDS})
    return workspace, config


def test_sample_one_is_chunk_size_independent(tmp_path):
    chosen = []
    for chunk_size in (1, 2, 6):
        workspace, config = _sampling_workspace(tmp_path, chunk_size)
        manifest = Pipeline(config).execute()
        rows = read_output_csv(manifest["artifacts"]["result"]["path"])
        sampled = rows[rows["qc_route"] != "not_sampled"]
        assert len(sampled) == 1
        chosen.append(sampled.iloc[0]["id"])
        assert (rows["qc_text_result"] == "").sum() == 5  # unsampled: zero submissions
    assert chosen[0] == chosen[1] == chosen[2]


def test_sample_edge_cases_zero_full_over_and_filtered_first_chunk(tmp_path):
    workspace = tmp_path / "biz"
    (workspace / "data").mkdir(parents=True)
    (workspace / "assets").mkdir()
    (workspace / "assets" / "prompt.txt").write_text("Judge: {{text}}", encoding="utf-8")
    rows = ["id,text,keep"] + [f"{i:03d},t{i},{'n' if i == 0 else 'y'}" for i in range(4)]
    (workspace / "data" / "input.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (workspace / "assets" / "rules.yaml").write_text(
        "prefilter:\n  rules:\n  - id: drop0\n    when: {exact: {field: keep, value: n}}\n",
        encoding="utf-8")
    def cfg(sample_size, chunk_size):
        config = base_config(workspace, stages=("prefilter", "text_qc"),
                             chunk_size=chunk_size, run_id=f"r{sample_size}-{chunk_size}")
        config["text_qc"] = qc_options(workspace, sample_size=sample_size, seed=9,
                                       mock_responses={f"{i:03d}": "T" for i in range(4)})
        return config
    # 0 -> every eligible row; >= total -> every eligible row; positive < total -> n
    for sample_size, chunk_size, expect in ((0, 1, 3), (99, 2, 3), (2, 1, 2)):
        manifest = Pipeline(cfg(sample_size, chunk_size)).execute()
        rows_out = read_output_csv(manifest["artifacts"]["result"]["path"])
        assert (rows_out["qc_route"] != "not_sampled").sum() == expect
    # the sample is drawn after prefilter: chunk 1 fully filtered still selects 2 of 3
    small = Pipeline(cfg(1, 1)).execute()
    big = Pipeline(cfg(1, 100)).execute()
    rows_small = read_output_csv(small["artifacts"]["result"]["path"])
    rows_big = read_output_csv(big["artifacts"]["result"]["path"])
    chosen_small = rows_small[rows_small["qc_route"] != "not_sampled"]["id"]
    chosen_big = rows_big[rows_big["qc_route"] != "not_sampled"]["id"]
    assert list(chosen_small) == list(chosen_big)


def test_duplicate_ids_sampled_by_stable_row_identity(tmp_path):
    workspace = tmp_path / "biz"
    (workspace / "data").mkdir(parents=True)
    (workspace / "assets").mkdir()
    (workspace / "assets" / "prompt.txt").write_text("Judge: {{text}}", encoding="utf-8")
    (workspace / "data" / "input.csv").write_text(
        "id,text\n001,a\n001,b\n002,c\n", encoding="utf-8")
    (workspace / "assets" / "rules.yaml").write_text("prefilter:\n  rules: []\n",
                                                     encoding="utf-8")
    manifests = []
    for chunk_size in (1, 3):
        config = base_config(workspace, stages=("text_qc",), chunk_size=chunk_size,
                             run_id=f"dup-{chunk_size}")
        config.pop("prefilter", None)
        config["explicit_assets"] = []
        config["text_qc"] = qc_options(workspace, sample_size=2, seed=4,
                                       mock_response="T")
        manifests.append(Pipeline(config).execute())
    counts = []
    for manifest in manifests:
        rows = read_output_csv(manifest["artifacts"]["result"]["path"])
        counts.append((rows["qc_route"] != "not_sampled").sum())
    assert counts[0] == counts[1] == 2  # chunk-size independent


def test_custom_label_classes_need_not_map_to_tfu(tmp_path):
    from cleaning_core.pipeline.qc import validate_config as validate_qc
    frame = pd.DataFrame({"id": ["001"], "text": ["a"]})
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Judge: {{text}}", encoding="utf-8")
    schema = {"fields": {"grade": {"type": "enum", "values": ["gold", "silver", "bronze"]}},
              "label_field": "grade"}
    config = qc_options(tmp_path, prompt=prompt, protocol="json_schema",
                        response_schema=schema, routes={"gold": "keep", "silver": "keep",
                                                        "bronze": "drop", "ERROR": "error"},
                        mock_responses={"001": json.dumps({"grade": "bronze"})})
    validate_qc(config)
    from cleaning_core.pipeline.qc import run_qc
    out, stats = run_qc(frame, config, tmp_path / "run", "identity")
    assert list(out["qc_text_result"]) == ["bronze"]
    assert list(out["qc_route"]) == ["drop"]
    # routes that miss a decision label are refused before any request
    bad = {**config, "routes": {"gold": "keep", "ERROR": "error"}}
    with pytest.raises(ValueError):
        run_qc(frame, bad, tmp_path / "run2", "identity")


# ------------------------------------------------------- P0-5 lossless dedup

@pytest.mark.parametrize("chunk_size", [1, 2, 1000])
def test_pipeline_dedup_preserves_all_memberships(tmp_path, chunk_size):
    workspace = tmp_path / f"biz-{chunk_size}"
    (workspace / "data").mkdir(parents=True)
    (workspace / "assets").mkdir()
    (workspace / "data" / "input.csv").write_text(
        "id,k\n001,k1\n001,k2\n002,k1\n", encoding="utf-8")
    (workspace / "assets" / "rules.yaml").write_text("prefilter:\n  rules: []\n",
                                                     encoding="utf-8")
    config = base_config(workspace, stages=("dedup",), chunk_size=chunk_size,
                         dedup={"id_column": "id", "references": [],
                                "category_columns": ["k"]})
    config.pop("prefilter", None)
    config["explicit_assets"] = []
    manifest = Pipeline(config).execute()
    rows = read_output_csv(manifest["artifacts"]["result"]["path"])
    assert sorted(rows["id"]) == ["001", "002"]
    memberships = read_output_csv(manifest["artifacts"]["memberships"]["path"])
    assert sorted(zip(memberships["id"], memberships["category"])) == \
        [("001", "k1"), ("001", "k2"), ("002", "k1")]


def test_dedup_deterministic_first_and_reverse_order(tmp_path):
    from cleaning_core.pipeline.dedup import deduplicate
    forward = pd.DataFrame({"id": ["001", "001", "002"], "v": ["a", "b", "c"]})
    kept, dropped, stats = deduplicate(
        forward, {"id_column": "id", "references": [], "keep": "first"}, Path("."))
    assert list(kept["v"]) == ["a", "c"]
    # deterministic choice is order-independent
    rows = pd.DataFrame({"id": ["001", "001"], "v": ["zzz", "aaa"]})
    config = {"id_column": "id", "references": [], "keep": "deterministic"}
    import cleaning_core.pipeline.dedup as dd
    frames = []
    for order in (rows, rows.iloc[::-1].reset_index(drop=True)):
        db = __import__("sqlite3").connect(":memory:")
        dedup = dd.SQLiteDedup(db)
        dedup.plan_winners(order, "id")
        kept, dropped, stats = dedup.filter(order, "id", keep="deterministic")
        frames.append(list(kept["v"]))
        db.close()
    assert frames[0] == frames[1]


# --------------------------------------------------- P0-6 label identity split

def test_label_counts_separate_raw_from_verified_identity(tmp_path):
    from cleaning_core.data_io.validation import validate_label_counts
    frozen = tmp_path / "frozen.csv"
    frozen.write_text("id\n001\n002\n", encoding="utf-8")
    labeled = tmp_path / "labeled.csv"
    labeled.write_text("id,label\n001,T\n002,F\n003,T\n", encoding="utf-8")
    stats = validate_label_counts(labeled, frozen, id_column="id", label_column="label",
                                  valid_labels=["T", "F"])
    # raw counts exist independently of the binding verdict
    assert stats["label_counts"] == {"T": 2, "F": 1}
    assert stats["identity_verified"] is False
    assert stats["extra_ids"] == 1
    assert not any("rate" in key or "accept" in key for key in stats)
    clean = tmp_path / "clean.csv"
    clean.write_text("id,label\n001,T\n002,\n", encoding="utf-8")
    stats = validate_label_counts(clean, frozen, id_column="id", label_column="label",
                                  valid_labels=["T", "F"])
    # Matching IDs alone never verify the binding: a task record chain is
    # required, and the gap is named explicitly. A valid identity can still
    # have missing labels.
    assert stats["identity_verified"] is False and stats["unlabeled"] == 1
    assert any("unbound" in gap or "task record" in gap
               for gap in stats["identity_gaps"])


def test_label_verified_mode_requires_task_record_chain(tmp_path):
    """Verified identity needs owner/task/source/role/status + plan + population
    + frozen hash on guarded paths; matching ID strings in an unrelated file
    never suffice."""
    import json as _json
    from cleaning_core.data_io.validation import task_record_gaps, validate_label_counts
    a = make_biz(tmp_path / "a")
    b = make_biz(tmp_path / "b")
    (a / "data" / "pool.csv").write_text("id\n001\n002\n", encoding="utf-8")
    frozen = a / "workbench" / "frozen.csv"
    frozen.write_text("id\n001\n002\n", encoding="utf-8")
    plan = {"input_sha256": file_sha(a / "data" / "pool.csv"),
            "sample_sha256": file_sha(frozen), "N": 2, "n": 2,
            "project": "biz-a", "pool": "pool"}
    plan_path = a / "workbench" / "plan.json"
    plan_path.write_text(_json.dumps(plan), encoding="utf-8")

    labeled = a / "workbench" / "labeled.csv"
    labeled.write_text("id,label\n001,T\n002,\n", encoding="utf-8")
    plan["task_id"] = "t1"
    plan["N"] = 2
    plan["n"] = 2
    plan_path.write_text(_json.dumps(plan), encoding="utf-8")

    def record(**over):
        base = {"task_id": "t1", "owner": "biz-a",
                "label_source": str(labeled),
                "label_source_sha256": file_sha(labeled),
                "sample_role": "independent", "sample_status": "active",
                "plan": str(plan_path), "plan_sha256": file_sha(plan_path),
                "population": str(a / "data" / "pool.csv"),
                "population_sha256": file_sha(a / "data" / "pool.csv")}
        base.update(over)
        return base

    # full valid chain: identity verified, blank label still allowed
    gaps = task_record_gaps(record(), trusted_owner="biz-a", plan_path=plan_path,
                            plan=plan, frozen_path=frozen,
                            population_path=a / "data" / "pool.csv",
                            labeled_path=labeled, labeled_source_path=labeled)
    assert gaps == [], gaps
    stats = validate_label_counts(labeled, frozen,
                                  id_column="id", label_column="label",
                                  valid_labels=["T", "F"], task_gaps=gaps)
    assert stats["identity_verified"] is True and stats["blank"] == 1
    # wrong owner, void status, changed frozen hash, foreign same-ID file,
    # forged counts, wrong task identity, missing hashes
    for over, needle in (
            ({"owner": "biz-b"}, "owner"),
            ({"sample_status": "superseded"}, "sample status"),
            ({"label_source_sha256": "0" * 64}, "label export file hash"),
            ({"plan_sha256": "0" * 64}, "plan file hash"),
            ({"population_sha256": "0" * 64}, "population file hash"),
            ({"task_id": "other"}, "task identity")):
        gaps = task_record_gaps(record(**over), trusted_owner="biz-a",
                                plan_path=plan_path, plan=plan, frozen_path=frozen,
                                population_path=a / "data" / "pool.csv",
                                labeled_path=labeled, labeled_source_path=labeled)
        assert any(needle in gap for gap in gaps), (needle, gaps)
    # forged statistics: correct file hashes but N=199/n=999 must fail on the
    # actual row counts
    forged = dict(plan)
    forged["N"] = 199
    forged["n"] = 999
    gaps = task_record_gaps(record(), trusted_owner="biz-a", plan_path=plan_path,
                            plan=forged, frozen_path=frozen,
                            population_path=a / "data" / "pool.csv",
                            labeled_path=labeled, labeled_source_path=labeled)
    assert any("plan N differs" in gap for gap in gaps)
    assert any("plan n differs" in gap for gap in gaps)
    # a record naming paths that were not the supplied evidence is rejected at
    # the CLI binding layer (see test_label_check_cli_verified_mode); at the
    # library level the resolved paths carry the digests, so a matching chain
    # has no gap here. Contradictory evidence, however, is detected precisely:
    plan_dev_void = dict(plan)
    plan_dev_void["sample_role"] = "development"
    plan_dev_void["sample_status"] = "void"
    record_indep = record()  # claims independent and active
    gaps = task_record_gaps(record_indep, trusted_owner="biz-a",
                            plan_path=plan_path, plan=plan_dev_void,
                            frozen_path=frozen,
                            population_path=a / "data" / "pool.csv",
                            labeled_path=labeled, labeled_source_path=labeled)
    assert any("contradictory sample role" in gap and "development" in gap
               for gap in gaps), gaps
    assert any("contradictory sample status" in gap and "void" in gap
               for gap in gaps), gaps
    assert any("plan sample status does not support verification" in gap
               for gap in gaps)
    # each conflict alone is also detected
    plan_role_only = dict(plan); plan_role_only["sample_role"] = "development"
    gaps = task_record_gaps(record(), trusted_owner="biz-a", plan_path=plan_path,
                            plan=plan_role_only, frozen_path=frozen,
                            population_path=a / "data" / "pool.csv",
                            labeled_path=labeled, labeled_source_path=labeled)
    assert any("contradictory sample role" in gap for gap in gaps)
    assert not any("contradictory sample status" in gap for gap in gaps)
    plan_status_only = dict(plan); plan_status_only["sample_status"] = "void"
    gaps = task_record_gaps(record(), trusted_owner="biz-a", plan_path=plan_path,
                            plan=plan_status_only, frozen_path=frozen,
                            population_path=a / "data" / "pool.csv",
                            labeled_path=labeled, labeled_source_path=labeled)
    assert any("contradictory sample status" in gap for gap in gaps)
    assert any("plan sample status does not support verification" in gap
               for gap in gaps)
    # counts stay separate from identity: even a verified chain with missing
    # labels reports completeness independently, never acceptance
    gaps = task_record_gaps(record(), trusted_owner="biz-a", plan_path=plan_path,
                            plan=plan, frozen_path=frozen,
                            population_path=a / "data" / "pool.csv",
                            labeled_path=labeled, labeled_source_path=labeled)
    assert gaps == []
    stats = validate_label_counts(labeled, frozen, id_column="id",
                                  label_column="label", valid_labels=["T", "F"],
                                  task_gaps=gaps)
    assert stats["identity_verified"] is True and stats["blank"] == 1
    tampered = a / "workbench" / "frozen2.csv"
    tampered.write_text("id\n001\n002\n003\n", encoding="utf-8")
    gaps = task_record_gaps(record(), trusted_owner="biz-a", plan_path=plan_path,
                            plan=plan, frozen_path=tampered,
                            population_path=a / "data" / "pool.csv",
                            labeled_path=labeled, labeled_source_path=labeled)
    assert any("frozen sample hash" in gap for gap in gaps)
    assert any("plan n differs" in gap for gap in gaps)
    # frozen IDs outside the declared population: population smaller than frozen
    pop3 = a / "data" / "pool3.csv"
    pop3.write_text("id\n001\n", encoding="utf-8")
    plan3 = dict(plan)
    plan3["input_sha256"] = file_sha(pop3)
    plan3["N"] = 1
    plan_path3 = a / "workbench" / "plan3.json"
    plan_path3.write_text(_json.dumps(plan3), encoding="utf-8")
    gaps = task_record_gaps(record(plan=str(plan_path3),
                                   plan_sha256=file_sha(plan_path3),
                                   population=str(pop3),
                                   population_sha256=file_sha(pop3)),
                            trusted_owner="biz-a", plan_path=plan_path3, plan=plan3,
                            frozen_path=frozen,
                            population_path=pop3, labeled_path=labeled,
                            labeled_source_path=labeled)
    assert any("outside the declared population" in gap for gap in gaps), gaps
    # a foreign workspace's file with identical ID strings is not a population:
    # hashing B's file exposes the substitution
    gaps = task_record_gaps(record(), trusted_owner="biz-a", plan_path=plan_path,
                            plan=plan, frozen_path=frozen,
                            population_path=b / "data" / "input.csv",
                            labeled_path=labeled, labeled_source_path=labeled)
    assert any("population hash" in gap for gap in gaps)
    # a wrong-label file with identical IDs: identity still verifies (IDs are
    # the identity), but invalid labels never resolve into a verified identity
    wrong = a / "workbench" / "wrong.csv"
    wrong.write_text("id,label\n001,XX\n002,YY\n", encoding="utf-8")
    stats = validate_label_counts(wrong, frozen, id_column="id",
                                  label_column="label", valid_labels=["T", "F"],
                                  task_gaps=[])
    assert stats["identity_verified"] is False  # invalid labels block the verdict
    assert stats["invalid"] == 2 and stats["label_counts"] == {"T": 0, "F": 0}


# ------------------------------------------------------------ P1 packaging/CLI

def test_cli_explicit_stages_and_sample_parameters_required(tmp_path):
    workspace = make_biz(tmp_path / "biz")
    trust(workspace, "biz")
    with pytest.raises(SystemExit) as excinfo:
        cli_main(["run", "--workspace-root", str(workspace), "--run-id", "r1",
                  "--input", str(workspace / "data" / "input.csv")])
    assert excinfo.value.code == 2  # argparse: --stages is required
    pool = workspace / "data" / "pool.csv"
    pool.write_text("id,stratum\n001,s1\n002,s2\n", encoding="utf-8")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    # confidence/margin/seed have no defaults
    result = _cli("sample", "--workspace-root", str(workspace),
                  "--pool", str(pool), "--stratum", "stratum",
                  "--output-dir", str(workspace / "workbench" / "s"), cwd=cwd)
    assert result.returncode != 0
    assert "confidence" in (result.stdout + result.stderr)


def test_installed_wheel_processes_unseen_files():
    """Delegated to test_installed_cli.py; kept here as a location marker only."""
    assert True


# --------------------------------------- final-fix regressions (2026-12-14)

def test_installed_cli_rejects_swapped_root_or_owner(tmp_path):
    """The trusted launcher pair, not the job flags, decides the binding: a
    fresh installed subprocess with root B and owner A must not run or write."""
    a = make_biz(tmp_path / "a")
    b = make_biz(tmp_path / "b")
    src = Path(__file__).resolve().parents[1] / "src"
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    common = ["run", "--run-id", "r1", "--input", str(b / "data" / "input.csv"),
              "--stages", "prefilter", "--rule-file", str(b / "assets" / "rules.yaml")]
    before_b = workspace_files(b)
    def run(root_arg, owner_arg, trusted_root, trusted_owner):
        env = cli_env(trusted_root, trusted_owner)
        env["PYTHONPATH"] = str(src)
        env["PATH"] = "/usr/bin:/bin"
        ws = Path(root_arg)
        argv = ["run", "--workspace-root", root_arg, "--run-id", "r1",
                "--input", str(ws / "data" / "input.csv"),
                "--stages", "prefilter", "--rule-file", str(ws / "assets" / "rules.yaml")]
        if owner_arg is not None:
            argv += ["--owner", owner_arg]
        return subprocess.run([sys.executable, "-B", "-m", "cleaning_core.cli", *argv],
                              capture_output=True, text=True, cwd=cwd, env=env)
    # trusted pair (a, biz-a): root B refused
    r = run(str(b), None, a, "biz-a")
    assert r.returncode == 1 and "trusted launch root" in (r.stdout + r.stderr)
    # trusted pair (a, biz-a): owner B refused
    r = run(str(a), "biz-b", a, "biz-a")
    assert r.returncode == 1 and "trusted launch owner" in (r.stdout + r.stderr)
    # trusted pair (a, biz-a): both swapped refused
    r = run(str(b), "biz-b", a, "biz-a")
    assert r.returncode == 1
    # missing context refused outright
    env = {"PYTHONPATH": str(src), "PATH": "/usr/bin:/bin"}
    r = subprocess.run([sys.executable, "-B", "-m", "cleaning_core.cli",
                        "plan", "--workspace-root", str(a), "--run-id", "r1",
                        "--input", str(a / "data" / "input.csv"),
                        "--stages", "prefilter",
                        "--rule-file", str(a / "assets" / "rules.yaml")],
                       capture_output=True, text=True, cwd=cwd, env=env)
    assert r.returncode == 1 and "Trusted launch context missing" in (r.stdout + r.stderr)
    # nothing was written anywhere
    assert workspace_files(b) == before_b
    assert workspace_files(a) == ["assets/categories.yaml", "assets/prompt.txt",
                                  "assets/rules.yaml", "assets/schema.yaml",
                                  "data/input.csv"]
    # the matching pair still works end to end on its own workspace
    (a / "workbench" / "runs").mkdir(parents=True, exist_ok=True) if False else None
    r = run(str(a), "biz-a", a, "biz-a")
    assert r.returncode == 0, r.stdout + r.stderr


def test_sample_refuses_stale_plan_and_stale_sample(tmp_path):
    """Both collision directions of the sample group are invalid and refused."""
    a = make_biz(tmp_path / "a")
    (a / "data" / "pool.csv").write_text(
        "id,stratum\n001,s1\n002,s2\n003,s1\n004,s2\n", encoding="utf-8")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    out = a / "workbench" / "s"
    # direction 1: stale plan, no sample
    out.mkdir(parents=True)
    (out / "stratified_sample_plan.json").write_text("arbitrary stale text", encoding="utf-8")
    r = _cli("sample", "--workspace-root", str(a), "--pool", str(a / "data" / "pool.csv"),
             "--stratum", "stratum", "--confidence", "0.9", "--margin", "0.3",
             "--seed", "1", "--output-dir", str(out), cwd=cwd)
    assert r.returncode == 1 and "Refusing to overwrite" in (r.stdout + r.stderr)
    assert (out / "stratified_sample_plan.json").read_text() == "arbitrary stale text"
    assert not (out / "stratified_sample.csv").exists()
    # direction 2: stale sample, no plan
    (out / "stratified_sample_plan.json").unlink()
    (out / "stratified_sample.csv").write_text("id\n999\n", encoding="utf-8")
    r = _cli("sample", "--workspace-root", str(a), "--pool", str(a / "data" / "pool.csv"),
             "--stratum", "stratum", "--confidence", "0.9", "--margin", "0.3",
             "--seed", "1", "--output-dir", str(out), cwd=cwd)
    assert r.returncode == 1
    assert (out / "stratified_sample.csv").read_text() == "id\n999\n"
    assert not (out / "stratified_sample_plan.json").exists()
    # clean group succeeds and the plan hash matches the published sample
    out.rmdir() if out.is_dir() and not any(out.iterdir()) else None
    (out / "stratified_sample.csv").unlink()
    r = _cli("sample", "--workspace-root", str(a), "--pool", str(a / "data" / "pool.csv"),
             "--stratum", "stratum", "--confidence", "0.9", "--margin", "0.3",
             "--seed", "1", "--output-dir", str(out), cwd=cwd)
    assert r.returncode == 0, r.stdout + r.stderr
    plan = json.loads((out / "stratified_sample_plan.json").read_text(encoding="utf-8"))
    assert plan["sample_sha256"] == file_sha(out / "stratified_sample.csv")


def test_merge_refuses_when_second_publish_target_appears(tmp_path):
    """A target appearing between preflight and publish aborts the whole group;
    the file this call had already published is removed, the racing file's
    bytes are preserved."""
    a = make_biz(tmp_path / "a")
    (a / "data" / "s.csv").write_text("id,k\n001,k1\n002,k2\n", encoding="utf-8")
    out = a / "workbench" / "combined.csv"
    memberships = out.with_name("combined-memberships.csv")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    # pre-create only the memberships target: the whole group is refused
    memberships.parent.mkdir(parents=True, exist_ok=True)
    memberships.write_text("race\n", encoding="utf-8")
    r = _cli("merge", "--workspace-root", str(a), "--owner", "biz-a",
             "--source", str(a / "data" / "s.csv"), "--id-column", "id",
             "--category-column", "k",
             "--policy", "first", "--output", str(out), cwd=cwd)
    assert r.returncode == 1
    assert memberships.read_text() == "race\n"
    assert not out.exists()
    # symlink target also refused
    memberships.unlink()
    out.parent.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside.csv"
    outside.write_text("outside\n", encoding="utf-8")
    memberships.symlink_to(outside)
    r = _cli("merge", "--workspace-root", str(a), "--owner", "biz-a",
             "--source", str(a / "data" / "s.csv"), "--id-column", "id",
             "--category-column", "k",
             "--policy", "first", "--output", str(out), cwd=cwd)
    assert r.returncode == 1
    assert memberships.is_symlink() and outside.read_text() == "outside\n"
    assert not out.exists()


def test_deterministic_winners_and_memberships_across_chunk_sizes(tmp_path):
    """The counterexample from the retest: (001,A,k1),(001,B,k2),(001,A,k1),
    (002,C,k1) with deterministic keep — identical winners for both input
    orders at chunk sizes 1 and 4, two result IDs, three distinct memberships."""
    def build(order):
        rows = [("001", "A", "k1"), ("001", "B", "k2"), ("001", "A", "k1"),
                ("002", "C", "k1")]
        if order == "reverse":
            rows = [rows[1], rows[0], rows[2], rows[3]]
        return rows

    def run_case(order, chunk):
        workspace = make_biz(tmp_path / f"biz-{order}-{chunk}")
        (workspace / "data" / "input.csv").write_text(
            "id,title,cat\n" + "".join(f"{i},{t},{k}\n" for i, t, k in build(order)),
            encoding="utf-8")
        (workspace / "assets" / "rules.yaml").write_text("prefilter: {}\n", encoding="utf-8")
        config = {"owner": "biz", "run_id": "r1", "workspace_root": str(workspace),
                  "input": {"path": "data/input.csv", "id_column": "id"},
                  "execution": {"chunk_size": chunk},
                  "stages": ["dedup"],
                  "dedup": {"id_column": "id", "references": [],
                            "keep": "deterministic", "category_columns": ["cat"]},
                  "explicit_assets": []}
        manifest = Pipeline(config).execute()
        result = read_output_csv(manifest["artifacts"]["result"]["path"])
        memberships = read_output_csv(manifest["artifacts"]["memberships"]["path"])
        return result, sorted(zip(memberships["id"], memberships["category"])), manifest

    outcomes = {}
    winner_titles = set()
    for order in ("forward", "reverse"):
        for chunk in (1, 4):
            result, memberships, _manifest = run_case(order, chunk)
            result_ids = sorted(result["id"])
            outcomes[(order, chunk)] = (tuple(result_ids), tuple(memberships))
            assert result_ids == ["001", "002"]
            assert len(memberships) == 3
            winner_titles.add(result.loc[result["id"] == "001", "title"].iloc[0])
    # winners and memberships identical across order and chunk size
    assert len(set(outcomes.values())) == 1
    # the deterministic winner for 001 is the same row regardless of input order
    assert len(winner_titles) == 1


def test_plan_reports_missing_required_column_as_not_executable(tmp_path):
    workspace = make_biz(tmp_path / "biz")
    trust(workspace, "biz")
    from cleaning_core.pipeline.runner import Pipeline
    config = base_config(workspace)
    config["schema"] = {"columns": {"id": {"type": "string", "required": True},
                                    "text": {"type": "string", "required": True},
                                    "must_exist": {"type": "string", "required": True}}}
    config["explicit_assets"] = []
    plan = Pipeline(config).plan()
    assert plan["executable"] is False
    assert any("must_exist" in p or "validation failed" in p for p in plan["problems"])
    # the same input still fails validate and execute the same way
    with pytest.raises(ValueError):
        Pipeline(config).validate()


def test_label_check_cli_verified_mode(tmp_path):
    a = make_biz(tmp_path / "a")
    (a / "data" / "pool.csv").write_text("id\n001\n002\n", encoding="utf-8")
    frozen = a / "workbench" / "frozen.csv"
    frozen.write_text("id\n001\n002\n", encoding="utf-8")
    labeled = a / "workbench" / "labeled.csv"
    labeled.write_text("id,label\n001,T\n002,F\n", encoding="utf-8")
    plan = {"input_sha256": file_sha(a / "data" / "pool.csv"),
            "sample_sha256": file_sha(frozen), "N": 2, "n": 2, "task_id": "t1"}
    plan_path = a / "workbench" / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    record_path = a / "workbench" / "task.json"
    record_path.write_text(json.dumps({
        "task_id": "t1", "owner": "biz-a", "label_source": str(labeled),
        "label_source_sha256": file_sha(labeled),
        "sample_role": "independent", "sample_status": "active",
        "plan": str(plan_path), "plan_sha256": file_sha(plan_path),
        "population": str(a / "data" / "pool.csv"),
        "population_sha256": file_sha(a / "data" / "pool.csv")}),
        encoding="utf-8")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    # verified chain
    r = _cli("label-check", "--workspace-root", str(a), "--labeled", str(labeled),
             "--frozen", str(frozen), "--task-record", str(record_path),
             "--pool", str(a / "data" / "pool.csv"), "--label-column", "label",
             "--valid-label", "T", "--valid-label", "F",
             cwd=cwd)
    assert r.returncode == 0, r.stdout + r.stderr
    stats = json.loads(r.stdout)["result"]
    assert stats["identity_verified"] is True and stats["identity_gaps"] == []
    # a same-ID but different-content population file inside the workspace
    # exposes the substitution by hash: string equality never authorizes it
    foreign_pool = a / "data" / "foreign-pool.csv"
    foreign_pool.write_text("id\n001\n002\n003\n", encoding="utf-8")
    # substituting a different same-ID population file is rejected outright:
    # the record must name the exact supplied path, identical bytes elsewhere
    # are not a binding
    r = _cli("label-check", "--workspace-root", str(a), "--labeled", str(labeled),
             "--frozen", str(frozen), "--task-record", str(record_path),
             "--pool", str(foreign_pool), "--label-column", "label",
             "--valid-label", "T", "--valid-label", "F",
             cwd=cwd)
    assert r.returncode == 1 and "not the supplied" in (r.stdout + r.stderr)
    # the id-column contract holds for the video_id spelling too
    labeled_vid = a / "workbench" / "labeled-vid.csv"
    labeled_vid.write_text("video_id,label\n001,T\n002,F\n", encoding="utf-8")
    pool_vid = a / "data" / "pool-vid.csv"
    pool_vid.write_text("video_id\n001\n002\n", encoding="utf-8")
    frozen_vid = a / "workbench" / "frozen-vid.csv"
    frozen_vid.write_text("video_id\n001\n002\n", encoding="utf-8")
    plan_vid = {"input_sha256": file_sha(pool_vid), "sample_sha256": file_sha(frozen_vid),
                "N": 2, "n": 2, "task_id": "t1"}
    plan_vid_path = a / "workbench" / "plan-vid.json"
    plan_vid_path.write_text(json.dumps(plan_vid), encoding="utf-8")
    record_vid_path = a / "workbench" / "task-vid.json"
    record_vid_path.write_text(json.dumps({
        "task_id": "t1", "owner": "biz-a", "label_source": str(labeled_vid),
        "label_source_sha256": file_sha(labeled_vid),
        "sample_role": "independent", "sample_status": "active",
        "plan": str(plan_vid_path), "plan_sha256": file_sha(plan_vid_path),
        "population": str(pool_vid),
        "population_sha256": file_sha(pool_vid)}), encoding="utf-8")
    r = _cli("label-check", "--workspace-root", str(a),
             "--labeled", str(labeled_vid), "--frozen", str(frozen_vid),
             "--task-record", str(record_vid_path), "--pool", str(pool_vid),
             "--label-column", "label", "--id-column", "video_id",
             "--valid-label", "T", "--valid-label", "F", cwd=cwd)
    assert r.returncode == 0, r.stdout + r.stderr
    stats = json.loads(r.stdout)["result"]
    assert stats["identity_verified"] is True and stats["identity_gaps"] == []


# -------------------------------- integrity-retest regressions (2026-12-14)

def test_foreign_malformed_asset_rejected_before_parse(tmp_path):
    """A task bound to A must reject B's malformed asset by ownership before
    parsing it; relative asset paths resolve from the bound root, not cwd."""
    a = make_biz(tmp_path / "a")
    b = make_biz(tmp_path / "b")
    (b / "assets" / "bad.yaml").write_text("prefilter: [unclosed", encoding="utf-8")
    trust(a, "biz-a")
    from cleaning_core.cli import main as cli_main
    # foreign asset path: refused by ownership before any YAML parse;
    # main() reports it as a failed command without writing anything
    result = cli_main(["run", "--workspace-root", str(a), "--owner", "biz-a",
                       "--run-id", "r1", "--input", str(a / "data" / "input.csv"),
                       "--stages", "prefilter", "--rule-file", str(b / "assets" / "bad.yaml")])
    assert result == 1
    assert not (a / "workbench" / "runs").exists()
    # malformed asset inside the workspace: parse error surfaces, task scoped
    bad_local = a / "assets" / "bad.yaml"
    bad_local.write_text("prefilter: [unclosed", encoding="utf-8")
    result = cli_main(["run", "--workspace-root", str(a), "--owner", "biz-a",
                       "--run-id", "r1", "--input", str(a / "data" / "input.csv"),
                       "--stages", "prefilter", "--rule-file", str(bad_local)])
    assert result == 1  # parse error surfaces scoped to the own workspace
    # workspace-relative rule path resolves from the bound root, never cwd
    import os as _os
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    old = _os.getcwd()
    try:
        _os.chdir(other_cwd)
        (other_cwd / "assets").mkdir()
        result = cli_main(["plan", "--workspace-root", str(a), "--owner", "biz-a",
                           "--run-id", "r2", "--input", "data/input.csv",
                           "--stages", "prefilter", "--rule-file", "assets/rules.yaml"])
        assert result == 0
    finally:
        _os.chdir(old)


def test_preflight_rejects_unsupported_output_and_missing_category(tmp_path):
    """A nonexistent category column and an unsupported output extension fail
    in plan AND run before any state is written."""
    workspace = make_biz(tmp_path / "biz")
    (workspace / "data" / "input.csv").write_text(
        "id,title,cat\n001,A,k1\n002,B,k2\n", encoding="utf-8")
    (workspace / "assets" / "rules.yaml").write_text("prefilter: {}\n", encoding="utf-8")
    trust(workspace, "biz")
    from cleaning_core.pipeline.runner import Pipeline
    base = {"owner": "biz", "run_id": "r1", "workspace_root": str(workspace),
            "input": {"path": "data/input.csv", "id_column": "id"},
            "execution": {"chunk_size": 2}, "stages": ["dedup"],
            "dedup": {"id_column": "id", "references": [], "keep": "deterministic",
                      "category_columns": ["cat"]},
            "explicit_assets": []}
    # missing category column: plan non-executable, run writes nothing
    bad = dict(base)
    bad["dedup"] = {**base["dedup"], "category_columns": ["nosuch"]}
    plan = Pipeline(bad).plan()
    assert plan["executable"] is False
    assert any("nosuch" in p for p in plan["problems"])
    with pytest.raises(ValueError):
        Pipeline(bad).execute()
    assert workspace_files(workspace) == ["assets/categories.yaml", "assets/prompt.txt",
                                          "assets/rules.yaml", "assets/schema.yaml",
                                          "data/input.csv"]
    # unsupported output extension: rejected before writing
    bad2 = dict(base)
    bad2["run_id"] = "r2"
    bad2["output"] = {"path": "result.txt"}
    plan = Pipeline(bad2).plan()
    assert plan["executable"] is False
    assert any("result.txt" in p or "unsupported output" in p for p in plan["problems"])
    with pytest.raises(ValueError):
        Pipeline(bad2).execute()
    assert workspace_files(workspace) == ["assets/categories.yaml", "assets/prompt.txt",
                                          "assets/rules.yaml", "assets/schema.yaml",
                                          "data/input.csv"]


def test_membership_ledger_round_trip_and_validation(tmp_path):
    """Dedup result + its explicit ledger merge losslessly; foreign-ID ledgers
    and undeclared columns are refused; raw merge without ledger is unchanged."""
    import subprocess as sp
    src = Path(__file__).resolve().parents[1] / "src"
    workspace = make_biz(tmp_path / "biz")
    (workspace / "data" / "input.csv").write_text(
        "id,title,cat\n001,A,k1\n001,A,k2\n002,B,k1\n", encoding="utf-8")
    (workspace / "assets" / "rules.yaml").write_text("prefilter: {}\n", encoding="utf-8")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    env = cli_env(workspace, "biz")
    env["PYTHONPATH"] = str(src)
    def cli(*argv):
        return sp.run([sys.executable, "-B", "-m", "cleaning_core.cli", *argv],
                      capture_output=True, text=True, cwd=cwd, env=env)
    r = cli("run", "--workspace-root", str(workspace), "--owner", "biz",
            "--run-id", "r1", "--input", "data/input.csv",
            "--stages", "dedup", "--no-references", "--dedup-keep", "deterministic",
            "--category-column", "cat", "--id-column", "id")
    assert r.returncode == 0, r.stdout + r.stderr
    manifest = json.loads(r.stdout)["result"]
    result_path = Path(manifest["artifacts"]["result"]["path"])
    ledger_path = Path(manifest["artifacts"]["memberships"]["path"])
    assert len(read_output_csv(result_path)) == 2
    assert len(read_output_csv(ledger_path)) == 3
    # copy both artifacts into the allowed data area, then merge with the
    # explicit ledger: the category absent from the main row is restored
    main = workspace / "data" / "main.csv"
    ledger = workspace / "data" / "ledger.csv"
    main.write_bytes(result_path.read_bytes())
    ledger.write_bytes(ledger_path.read_bytes())
    from conftest import file_sha as _sha
    r = cli("merge", "--workspace-root", str(workspace), "--owner", "biz",
            "--source", str(main), "--id-column", "id", "--category-column", "cat",
            "--policy", "first",
            "--membership", f"0={ledger}",
            "--membership-sha256", f"0={_sha(ledger)}",
            "--output", str(workspace / "workbench" / "merged.csv"))
    assert r.returncode == 0, r.stdout + r.stderr
    merged = json.loads(r.stdout)["result"]
    memberships = read_output_csv(workspace / "workbench" / "merged-memberships.csv")
    assert len(memberships) == 3, memberships
    assert sorted(memberships["category"]) == ["k1", "k1", "k2"]
    assert any(b["sha256"] for b in merged["membership_bindings"])
    # missing expected digest refused outright
    r = cli("merge", "--workspace-root", str(workspace), "--owner", "biz",
            "--source", str(main), "--id-column", "id", "--category-column", "cat",
            "--policy", "first", "--membership", f"0={ledger}",
            "--output", str(workspace / "workbench" / "m3.csv"))
    assert r.returncode == 1 and "expected digest" in (r.stdout + r.stderr)
    # altered ledger (k2 -> k100) rejected by digest before any write
    altered = workspace / "data" / "altered.csv"
    altered.write_text(ledger.read_text(encoding="utf-8").replace("k2", "k100"),
                       encoding="utf-8")
    r = cli("merge", "--workspace-root", str(workspace), "--owner", "biz",
            "--source", str(main), "--id-column", "id", "--category-column", "cat",
            "--policy", "first", "--membership", f"0={altered}",
            "--membership-sha256", f"0={_sha(ledger)}",
            "--output", str(workspace / "workbench" / "m4.csv"))
    assert r.returncode == 1 and "does not match the expected digest" in (r.stdout + r.stderr)
    assert not (workspace / "workbench" / "m4-memberships.csv").exists()
    # ledger with an ID deleted still fails via digest mismatch
    deleted = workspace / "data" / "deleted.csv"
    deleted.write_text("".join(l for l in ledger.read_text().splitlines(True)
                               if not l.startswith("002")), encoding="utf-8")
    r = cli("merge", "--workspace-root", str(workspace), "--owner", "biz",
            "--source", str(main), "--id-column", "id", "--category-column", "cat",
            "--policy", "first", "--membership", f"0={deleted}",
            "--membership-sha256", f"0={_sha(ledger)}",
            "--output", str(workspace / "workbench" / "m5.csv"))
    assert r.returncode == 1 and "does not match the expected digest" in (r.stdout + r.stderr)
    # ledger bound to the wrong source index (ID 003 lives only in source 1)
    other = workspace / "data" / "other.csv"
    other.write_text("id,cat\n003,k3\n", encoding="utf-8")
    wrong_bind = workspace / "data" / "wrongbind.csv"
    wrong_bind.write_text("id,category_column,category\n003,cat,k3\n", encoding="utf-8")
    r = cli("merge", "--workspace-root", str(workspace), "--owner", "biz",
            "--source", str(main), "--source", str(other),
            "--id-column", "id", "--category-column", "cat",
            "--policy", "first", "--membership", f"0={wrong_bind}",
            "--membership-sha256", f"0={_sha(wrong_bind)}",
            "--output", str(workspace / "workbench" / "m6.csv"))
    assert r.returncode == 1 and "outside its bound source 0" in (r.stdout + r.stderr)
    # correct binding to source 1 succeeds
    r = cli("merge", "--workspace-root", str(workspace), "--owner", "biz",
            "--source", str(main), "--source", str(other),
            "--id-column", "id", "--category-column", "cat",
            "--policy", "first", "--membership", f"1={wrong_bind}",
            "--membership-sha256", f"1={_sha(wrong_bind)}",
            "--output", str(workspace / "workbench" / "m7.csv"))
    assert r.returncode == 0, r.stdout + r.stderr
    # wrong owner: ledger outside the bound workspace is refused
    other_ws = workspace.parent / "other-ws"
    (other_ws / "data").mkdir(parents=True, exist_ok=True)
    foreign_ledger = other_ws / "data" / "ledger.csv"
    foreign_ledger.write_text(ledger.read_text(encoding="utf-8"), encoding="utf-8")
    r = cli("merge", "--workspace-root", str(workspace), "--owner", "biz",
            "--source", str(main), "--id-column", "id", "--category-column", "cat",
            "--policy", "first", "--membership", f"0={foreign_ledger}",
            "--membership-sha256", f"0={_sha(foreign_ledger)}",
            "--output", str(workspace / "workbench" / "m8.csv"))
    assert r.returncode == 1 and "outside the workspace" in (r.stdout + r.stderr)
    # reversed order and a second source still union losslessly
    r = cli("merge", "--workspace-root", str(workspace), "--owner", "biz",
            "--source", str(ledger.parent / "main.csv"),
            "--policy", "first", "--id-column", "id",
            "--output", str(workspace / "workbench" / "raw.csv"))
    assert r.returncode == 0
    # raw merge without ledger keeps plain CSV behavior (no memberships file)
    assert not (workspace / "workbench" / "raw-memberships.csv").exists()
    # stale/foreign ledger: an ID outside its parent sources is refused
    stale = workspace / "data" / "stale.csv"
    stale.write_text("id,category_column,category\n999,cat,k1\n", encoding="utf-8")
    r = cli("merge", "--workspace-root", str(workspace), "--owner", "biz",
            "--source", str(main), "--id-column", "id", "--category-column", "cat",
            "--policy", "first", "--membership", f"0={stale}",
            "--membership-sha256", f"0={_sha(stale)}",
            "--output", str(workspace / "workbench" / "m2.csv"))
    assert r.returncode == 1 and "outside its bound source 0" in (r.stdout + r.stderr)
    assert not (workspace / "workbench" / "m2-memberships.csv").exists()


def test_publish_failure_rolls_back_result_not_pair_orphan(tmp_path):
    """An injected failure on the second publish removes the first link this
    run created; a later resume of a valid interrupted run works without
    orphan conflicts."""
    from cleaning_core.pipeline import streaming as st
    workspace = make_biz(tmp_path / "biz")
    (workspace / "data" / "input.csv").write_text(
        "id,title,cat\n001,A,k1\n001,A,k2\n002,B,k1\n", encoding="utf-8")
    (workspace / "assets" / "rules.yaml").write_text("prefilter: {}\n", encoding="utf-8")
    config = {"owner": "biz", "run_id": "r1", "workspace_root": str(workspace),
              "input": {"path": "data/input.csv", "id_column": "id"},
              "execution": {"chunk_size": 2}, "stages": ["dedup"],
              "dedup": {"id_column": "id", "references": [], "keep": "deterministic",
                        "category_columns": ["cat"]},
              "explicit_assets": []}
    from cleaning_core.pipeline.runner import Pipeline
    original_link = st.os.link
    calls = {"n": 0}
    def failing_link(src, dst, *a, **kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("injected second-publish failure")
        return original_link(src, dst, *a, **kw)
    st.os.link = failing_link
    try:
        with pytest.raises(OSError):
            Pipeline(config).execute()
    finally:
        st.os.link = original_link
    run_dir = workspace / "workbench" / "runs" / "r1"
    result = run_dir / "result.csv"
    ledger = run_dir / "result-memberships.csv"
    # no orphan half of the pair survives
    assert not result.exists() and not ledger.exists()
    # an explicit resume over the failed state succeeds and produces the
    # complete pair without orphan conflicts
    manifest = Pipeline(config).execute(resume=True)
    assert result.exists() and ledger.exists()
    assert len(read_output_csv(ledger)) == 3


# ------------------------------------ cleaning-core retest regressions

def test_run_explicit_flag_and_lifecycle_snapshots(tmp_path):
    """`run --explicit` is the agreed spelling; plan, first run, unchanged
    resume, invalidated resume and an occupied directory give byte-identical
    workspace snapshots where nothing should change."""
    workspace = make_biz(tmp_path / "biz")
    (workspace / "data" / "input.csv").write_text(
        "id,title,cat\n001,A,k1\n001,A,k2\n002,B,k1\n", encoding="utf-8")
    (workspace / "assets" / "rules.yaml").write_text("prefilter: {}\n", encoding="utf-8")
    trust(workspace, "biz")
    from cleaning_core.pipeline.runner import Pipeline
    def snapshot():
        return {str(p.relative_to(workspace)): file_sha(p)
                for p in Path(workspace).rglob("*") if p.is_file()}
    config = {"owner": "biz", "run_id": "r1", "workspace_root": str(workspace),
              "input": {"path": "data/input.csv", "id_column": "id"},
              "execution": {"chunk_size": 2}, "stages": ["dedup"],
              "dedup": {"id_column": "id", "references": [], "keep": "deterministic",
                        "category_columns": ["cat"]},
              "explicit_assets": []}
    import subprocess as sp
    env = cli_env(workspace, "biz")
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    common = ["run", "--explicit", "--workspace-root", str(workspace), "--owner", "biz",
              "--run-id", "r1", "--input", "data/input.csv",
              "--stages", "dedup", "--no-references", "--dedup-keep", "deterministic",
              "--category-column", "cat", "--id-column", "id"]
    # --plan --explicit is read-only
    r = sp.run([sys.executable, "-B", "-m", "cleaning_core.cli", *common, "--plan"],
               capture_output=True, text=True, cwd=tmp_path, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert json.loads(r.stdout)["result"]["executable"] is True
    before = snapshot()
    assert workspace_files(workspace) == ["assets/categories.yaml", "assets/prompt.txt",
                                          "assets/rules.yaml", "assets/schema.yaml",
                                          "data/input.csv"]
    manifest = Pipeline(config).execute()
    after_run = snapshot()
    # unchanged resume of the completed run: byte-for-byte identical workspace
    manifest2 = Pipeline(config).execute(resume=True)
    assert manifest2["status"] == "completed"
    assert manifest2["artifacts"]["result"]["sha256"] == \
        manifest["artifacts"]["result"]["sha256"]
    assert snapshot() == after_run
    # invalidated resume (input changed) is refused without any write
    (workspace / "data" / "input.csv").write_text(
        "id,title,cat\n001,Z,k1\n001,A,k2\n002,B,k1\n", encoding="utf-8")
    r = sp.run([sys.executable, "-B", "-m", "cleaning_core.cli", *common, "--resume"],
               capture_output=True, text=True, cwd=tmp_path, env=env)
    assert r.returncode == 1
    assert snapshot() == {**after_run,
                          **{"data/input.csv": file_sha(workspace / "data" / "input.csv")}}
    (workspace / "data" / "input.csv").write_text(
        "id,title,cat\n001,A,k1\n001,A,k2\n002,B,k1\n", encoding="utf-8")
    # occupied directory: a different run id with a pre-existing result target
    # is refused by plan AND run without creating lock or state
    occ = tmp_path / "occ"
    occ_ws = make_biz(occ)
    (occ_ws / "data" / "input.csv").write_text("id,title,cat\n001,A,k1\n002,B,k1\n",
                                               encoding="utf-8")
    (occ_ws / "assets" / "rules.yaml").write_text("prefilter: {}\n", encoding="utf-8")
    occupied = {"owner": "biz", "run_id": "r9", "workspace_root": str(occ_ws),
                "input": {"path": "data/input.csv", "id_column": "id"},
                "execution": {"chunk_size": 2}, "stages": ["dedup"],
                "dedup": {"id_column": "id", "references": []},
                "explicit_assets": []}
    run_dir = occ_ws / "workbench" / "runs" / "r9"
    run_dir.mkdir(parents=True)
    (run_dir / "result.csv").write_text("occupied\n", encoding="utf-8")
    before_occ = workspace_files(occ_ws)
    plan = Pipeline(occupied).plan()
    assert plan["executable"] is False
    with pytest.raises(ValueError):
        Pipeline(occupied).execute()
    assert workspace_files(occ_ws) == before_occ
    assert not (run_dir / ".pipeline.lock").exists()
    assert not (run_dir / ".state").exists()


def test_parquet_round_trip_video_id_and_merge(tmp_path):
    """Physical-string Arrow IDs (001, 001, 002) with categories k1,k2,k3 run
    through real resume and merge; numeric IDs stay rejected."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    workspace = make_biz(tmp_path / "biz")
    (workspace / "assets" / "rules.yaml").write_text("prefilter: {}\n", encoding="utf-8")
    table = pa.table({"video_id": pa.array(["001", "001", "002"], type=pa.string()),
                      "title": pa.array(["A", "A", "B"], type=pa.string()),
                      "cat": pa.array(["k1", "k2", "k3"], type=pa.string())})
    pq.write_table(table, workspace / "data" / "input.parquet")
    config = {"owner": "biz", "run_id": "rp", "workspace_root": str(workspace),
              "input": {"path": "data/input.parquet", "id_column": "video_id"},
              "execution": {"chunk_size": 1}, "stages": ["dedup"],
              "dedup": {"id_column": "video_id", "references": [],
                        "keep": "deterministic", "category_columns": ["cat"]},
              "explicit_assets": []}
    from cleaning_core.pipeline.runner import Pipeline
    manifest = Pipeline(config).execute()
    def read_any(path):
        if str(path).endswith((".parquet", ".pq")):
            return pd.read_parquet(path)
        return read_output_csv(path)
    result = read_any(manifest["artifacts"]["result"]["path"])
    memberships = read_any(manifest["artifacts"]["memberships"]["path"])
    assert sorted(result["video_id"]) == ["001", "002"]
    assert len(memberships) == 3
    assert list(memberships[memberships["video_id"] == "001"]["category"]) == ["k1", "k2"]
    # leading zeros preserved
    assert "001" in set(result["video_id"])
    # unchanged resume of the completed parquet run
    manifest2 = Pipeline(config).execute(resume=True)
    assert manifest2["artifacts"]["result"]["sha256"] == \
        manifest["artifacts"]["result"]["sha256"]
    # numeric physical IDs still rejected
    bad = pa.table({"video_id": pa.array([1, 2], type=pa.int64()),
                    "title": pa.array(["a", "b"], type=pa.string())})
    pq.write_table(bad, workspace / "data" / "numeric.parquet")
    bad_config = dict(config, run_id="rn",
                      input={"path": "data/numeric.parquet", "id_column": "video_id"})
    plan = Pipeline(bad_config).plan()
    assert plan["executable"] is False
    with pytest.raises(ValueError):
        Pipeline(bad_config).execute()


def test_label_cli_contradictory_plan_and_relative_paths(tmp_path):
    """A void/development plan behind an independent/active record returns
    identity_verified=false with precise gaps through the installed CLI; the
    same valid chain verifies with workspace-relative paths from a foreign
    working directory."""
    workspace = make_biz(tmp_path / "biz")
    (workspace / "data" / "pool.csv").write_text("id\n001\n002\n", encoding="utf-8")
    frozen = workspace / "workbench" / "frozen.csv"
    frozen.write_text("id\n001\n002\n", encoding="utf-8")
    labeled = workspace / "workbench" / "labeled.csv"
    labeled.write_text("id,label\n001,T\n002,F\n", encoding="utf-8")
    plan = {"input_sha256": file_sha(workspace / "data" / "pool.csv"),
            "sample_sha256": file_sha(frozen), "N": 2, "n": 2, "task_id": "t1",
            "sample_role": "development", "sample_status": "void"}
    plan_path = workspace / "workbench" / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    record_path = workspace / "workbench" / "task.json"
    record_path.write_text(json.dumps({
        "task_id": "t1", "owner": "biz", "label_source": "workbench/labeled.csv",
        "label_source_sha256": file_sha(labeled),
        "sample_role": "independent", "sample_status": "active",
        "plan": "workbench/plan.json", "plan_sha256": file_sha(plan_path),
        "population": "data/pool.csv",
        "population_sha256": file_sha(workspace / "data" / "pool.csv")}),
        encoding="utf-8")
    cwd = tmp_path / "foreign-cwd"
    cwd.mkdir()
    env = cli_env(workspace, "biz")
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    def cli(*argv):
        import subprocess as sp
        return sp.run([sys.executable, "-B", "-m", "cleaning_core.cli", *argv],
                      capture_output=True, text=True, cwd=cwd, env=env)
    common = ["label-check", "--workspace-root", str(workspace), "--owner", "biz",
              "--labeled", "workbench/labeled.csv", "--frozen", "workbench/frozen.csv",
              "--task-record", "workbench/task.json", "--pool", "data/pool.csv",
              "--label-column", "label", "--valid-label", "T", "--valid-label", "F"]
    # contradictory plan evidence: identity false with precise gaps
    r = cli(*common)
    assert r.returncode == 0, r.stdout + r.stderr
    stats = json.loads(r.stdout)["result"]
    assert stats["identity_verified"] is False
    assert any("contradictory sample role" in g for g in stats["identity_gaps"])
    assert any("contradictory sample status" in g for g in stats["identity_gaps"])
    # counts still reported, kept separate from identity
    assert stats["label_counts"] == {"T": 1, "F": 1} and stats["blank"] == 0
    # fix the plan and the record's own declared role/status: same relative
    # spellings from the foreign cwd now verify
    plan["sample_role"] = "independent"
    plan["sample_status"] = "active"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["plan_sha256"] = file_sha(plan_path)
    record_path.write_text(json.dumps(record), encoding="utf-8")
    r = cli(*common)
    assert r.returncode == 0, r.stdout + r.stderr
    stats = json.loads(r.stdout)["result"]
    assert stats["identity_verified"] is True and stats["identity_gaps"] == []
    # and the absolute spelling of the same chain verifies identically
    r = cli("label-check", "--workspace-root", str(workspace), "--owner", "biz",
            "--labeled", str(labeled), "--frozen", str(frozen),
            "--task-record", str(record_path),
            "--pool", str(workspace / "data" / "pool.csv"),
            "--label-column", "label", "--valid-label", "T", "--valid-label", "F")
    assert r.returncode == 0 and json.loads(r.stdout)["result"]["identity_verified"] is True
    # substitution still refused: point the record at a foreign workspace's
    # byte-identical labeled copy while supplying this workspace's file
    other = make_biz(tmp_path / "other")
    (other / "workbench" / "labeled.csv").write_text(
        labeled.read_text(encoding="utf-8"), encoding="utf-8")
    bad_record = json.loads(record_path.read_text(encoding="utf-8"))
    bad_record["label_source"] = str(other / "workbench" / "labeled.csv")
    record_path.write_text(json.dumps(bad_record), encoding="utf-8")
    r = cli(*common)
    # a foreign absolute path is rejected by the workspace guard itself
    assert r.returncode == 1
    assert ("outside the workspace" in (r.stdout + r.stderr)
            or "not the supplied" in (r.stdout + r.stderr))


# ----------------------------------- intermediate-result continuation (2026-12-14)

def test_intermediate_result_continuation_and_source_identity(tmp_path):
    """A completed run's registered output continues as input/pool/merge source
    (workspace-relative and absolute spellings from a foreign cwd); the new
    run's manifest records the source run, and merge records source identity."""
    a = make_biz(tmp_path / "a")
    (a / "data" / "input.csv").write_text(
        "id,text\n001,keep a\n002,drop me\n003,keep b\n", encoding="utf-8")
    (a / "assets" / "rules.yaml").write_text(
        "prefilter:\n  rules:\n  - id: no_drop\n    when: {exact: {field: text, value: drop me}}\n",
        encoding="utf-8")
    (a / "data" / "pool.csv").write_text(
        "id,stratum\n001,s1\n002,s2\n003,s1\n004,s2\n", encoding="utf-8")
    cwd = tmp_path / "foreign-cwd"
    cwd.mkdir()

    # r1: prefilter keeps two of three rows
    r = _cli("run", "--workspace-root", str(a), "--owner", "biz-a", "--run-id", "r1",
             "--input", str(a / "data" / "input.csv"), "--stages", "prefilter",
             "--rule-file", str(a / "assets" / "rules.yaml"), cwd=cwd)
    assert r.returncode == 0, r.stdout + r.stderr
    r1_result = a / "workbench" / "runs" / "r1" / "result.csv"
    r1_manifest_path = a / "workbench" / "runs" / "r1" / ".state" / "manifest.json"
    assert sorted(read_output_csv(r1_result)["id"]) == ["001", "003"]

    # r2: workspace-relative intermediate input from the foreign cwd
    r = _cli("run", "--workspace-root", str(a), "--owner", "biz-a", "--run-id", "r2",
             "--input", "workbench/runs/r1/result.csv", "--stages", "copy", cwd=cwd)
    assert r.returncode == 0, r.stdout + r.stderr
    r2_manifest = json.loads((a / "workbench" / "runs" / "r2" / ".state" / "manifest.json")
                             .read_text(encoding="utf-8"))
    assert r2_manifest["input"]["sha256"] == file_sha(r1_result)
    assert r2_manifest["input"]["source_run"]["run_id"] == "r1"
    assert r2_manifest["input"]["source_run"]["manifest_sha256"] == file_sha(r1_manifest_path)
    assert sorted(read_output_csv(r2_manifest["artifacts"]["result"]["path"])["id"]) == \
        ["001", "003"]

    # r3: the absolute spelling of the same intermediate verifies identically
    r = _cli("run", "--workspace-root", str(a), "--owner", "biz-a", "--run-id", "r3",
             "--input", str(r1_result), "--stages", "copy", cwd=cwd)
    assert r.returncode == 0, r.stdout + r.stderr

    # merge: an intermediate source keeps its recorded identity in the result
    r = _cli("merge", "--workspace-root", str(a), "--owner", "biz-a",
             "--source", str(r1_result), "--id-column", "id", "--policy", "first",
             "--output", str(a / "workbench" / "merged.csv"), cwd=cwd)
    assert r.returncode == 0, r.stdout + r.stderr
    merged = json.loads(r.stdout)["result"]
    assert merged["sources"][0]["sha256"] == file_sha(r1_result)
    assert merged["sources"][0]["rows"] == 2 and merged["sources"][0]["index"] == 0
    assert Path(merged["sources"][0]["path"]) == r1_result.resolve()

    # sample: a copy-run output serves as the pool; the plan binds its identity
    r = _cli("run", "--workspace-root", str(a), "--owner", "biz-a", "--run-id", "r4",
             "--input", str(a / "data" / "pool.csv"), "--stages", "copy", cwd=cwd)
    assert r.returncode == 0, r.stdout + r.stderr
    r4_result = a / "workbench" / "runs" / "r4" / "result.csv"
    r = _cli("sample", "--workspace-root", str(a), "--owner", "biz-a",
             "--pool", "workbench/runs/r4/result.csv", "--stratum", "stratum",
             "--confidence", "0.9", "--margin", "0.3", "--seed", "1",
             "--output-dir", str(a / "workbench" / "sample-out"), cwd=cwd)
    assert r.returncode == 0, r.stdout + r.stderr
    plan = json.loads((a / "workbench" / "sample-out" / "stratified_sample_plan.json")
                      .read_text(encoding="utf-8"))
    assert plan["population"]["sha256"] == file_sha(r4_result)


def test_intermediate_rejections(tmp_path):
    """Unregistered, unfinished, tampered and foreign workbench files never
    serve as inputs; only a completed run's recorded artifact does."""
    a = make_biz(tmp_path / "a")
    (a / "data" / "input.csv").write_text(
        "id,text\n001,keep a\n002,drop me\n003,keep b\n", encoding="utf-8")
    (a / "assets" / "rules.yaml").write_text(
        "prefilter:\n  rules:\n  - id: no_drop\n    when: {exact: {field: text, value: drop me}}\n",
        encoding="utf-8")
    cwd = tmp_path / "foreign-cwd"
    cwd.mkdir()
    r = _cli("run", "--workspace-root", str(a), "--owner", "biz-a", "--run-id", "r1",
             "--input", str(a / "data" / "input.csv"), "--stages", "prefilter",
             "--rule-file", str(a / "assets" / "rules.yaml"), cwd=cwd)
    assert r.returncode == 0, r.stdout + r.stderr
    r1_result = a / "workbench" / "runs" / "r1" / "result.csv"
    original = r1_result.read_bytes()

    def run_with(input_arg, run_id="rx"):
        return _cli("run", "--workspace-root", str(a), "--owner", "biz-a",
                    "--run-id", run_id, "--input", input_arg, "--stages", "copy",
                    cwd=cwd)

    # tampered intermediate: bytes changed after the run completed
    r1_result.write_bytes(original + b"\n")
    r = run_with("workbench/runs/r1/result.csv", "t1")
    assert r.returncode == 1 and "changed since run r1" in (r.stdout + r.stderr)
    r1_result.write_bytes(original)

    # tampered run manifest: recorded digest no longer matches the file
    manifest_path = a / "workbench" / "runs" / "r1" / ".state" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts"]["result"]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    r = run_with("workbench/runs/r1/result.csv", "t2")
    assert r.returncode == 1 and "changed since run r1" in (r.stdout + r.stderr)
    manifest["artifacts"]["result"]["sha256"] = file_sha(r1_result)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    # a file inside the run directory that the run never registered
    (a / "workbench" / "runs" / "r1" / "stray.csv").write_text("id\n999\n", encoding="utf-8")
    r = run_with("workbench/runs/r1/stray.csv", "t3")
    assert r.returncode == 1 and "not a registered output of run r1" in (r.stdout + r.stderr)

    # a plain workbench file outside runs/: strict area rules still apply
    (a / "workbench" / "plain.csv").write_text("id\n999\n", encoding="utf-8")
    r = run_with("workbench/plain.csv", "t4")
    assert r.returncode == 1 and "must stay under" in (r.stdout + r.stderr)

    # an unfinished run's output is not a legitimate continuation source
    unfinished = a / "workbench" / "runs" / "rf"
    (unfinished / ".state").mkdir(parents=True)
    candidate = unfinished / "result.csv"
    candidate.write_text("id\n007\n", encoding="utf-8")
    (unfinished / ".state" / "manifest.json").write_text(json.dumps({
        "owner": "biz-a", "run_id": "rf", "status": "failed",
        "artifacts": {"result": {"path": str(candidate), "sha256": file_sha(candidate)}}}),
        encoding="utf-8")
    r = run_with(str(candidate), "t5")
    assert r.returncode == 1 and "not completed" in (r.stdout + r.stderr)

    # a run directory without any manifest
    r = run_with("workbench/runs/nosuch/result.csv", "t6")
    assert r.returncode == 1 and "no run manifest" in (r.stdout + r.stderr)


def test_intermediate_owner_required_and_matching(tmp_path):
    """The producing manifest owner must be present and equal to the trusted
    owner; missing or conflicting owners are rejected before any output."""
    a = make_biz(tmp_path / "a")
    (a / "data" / "input.csv").write_text("id,text\n001,a\n002,b\n", encoding="utf-8")
    cwd = tmp_path / "foreign-cwd"
    cwd.mkdir()
    r = _cli("run", "--workspace-root", str(a), "--owner", "biz-a", "--run-id", "r1",
             "--input", str(a / "data" / "input.csv"), "--stages", "copy", cwd=cwd)
    assert r.returncode == 0, r.stdout + r.stderr
    manifest_path = a / "workbench" / "runs" / "r1" / ".state" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    before = workspace_files(a)

    def run_with(run_id):
        return _cli("run", "--workspace-root", str(a), "--owner", "biz-a",
                    "--run-id", run_id, "--input", "workbench/runs/r1/result.csv",
                    "--stages", "copy", cwd=cwd)

    # conflicting owner: manifest claims beta while alpha is the trusted owner
    manifest["owner"] = "biz-b"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    r = run_with("own1")
    assert r.returncode == 1 and "belongs to 'biz-b'" in (r.stdout + r.stderr), \
        r.stdout + r.stderr
    assert workspace_files(a) == before

    # missing owner
    manifest.pop("owner")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    r = run_with("own2")
    assert r.returncode == 1 and "no owner" in (r.stdout + r.stderr), r.stdout + r.stderr
    assert workspace_files(a) == before


def test_memberships_propagate_through_second_dedup(tmp_path):
    """A second dedup of a dedup result keeps every registered association for
    retained IDs; a registered-but-missing ledger fails the plan and the run
    before any write."""
    a = make_biz(tmp_path / "a")
    (a / "data" / "input.csv").write_text(
        "id,cat\n001,k1\n001,k2\n002,k1\n", encoding="utf-8")
    (a / "assets" / "rules.yaml").write_text("prefilter: {}\n", encoding="utf-8")
    cwd = tmp_path / "foreign-cwd"
    cwd.mkdir()
    r = _cli("run", "--workspace-root", str(a), "--owner", "biz-a", "--run-id", "r1",
             "--input", str(a / "data" / "input.csv"), "--stages", "dedup",
             "--no-references", "--category-column", "cat", cwd=cwd)
    assert r.returncode == 0, r.stdout + r.stderr
    r1_memberships = a / "workbench" / "runs" / "r1" / "result-memberships.csv"
    assert len(read_output_csv(r1_memberships)) == 3
    # second dedup on the intermediate result: all three associations survive
    r = _cli("run", "--workspace-root", str(a), "--owner", "biz-a", "--run-id", "r2",
             "--input", "workbench/runs/r1/result.csv", "--stages", "dedup",
             "--no-references", "--category-column", "cat", cwd=cwd)
    assert r.returncode == 0, r.stdout + r.stderr
    rows = read_output_csv(a / "workbench" / "runs" / "r2" / "result-memberships.csv")
    assert len(rows) == 3, rows
    assert sorted(zip(rows["id"], rows["category"])) == \
        [("001", "k1"), ("001", "k2"), ("002", "k1")]
    # registered-but-deleted ledger: plan non-executable, run writes nothing
    r1_memberships.unlink()
    r = _cli("plan", "--workspace-root", str(a), "--owner", "biz-a", "--run-id", "r3",
             "--input", "workbench/runs/r1/result.csv", "--stages", "dedup",
             "--no-references", "--category-column", "cat", cwd=cwd)
    plan = json.loads(r.stdout)["result"]
    assert plan["executable"] is False
    assert any("memberships ledger" in p for p in plan["problems"]), plan["problems"]
    before = workspace_files(a)
    r = _cli("run", "--workspace-root", str(a), "--owner", "biz-a", "--run-id", "r3",
             "--input", "workbench/runs/r1/result.csv", "--stages", "dedup",
             "--no-references", "--category-column", "cat", cwd=cwd)
    assert r.returncode == 1
    assert workspace_files(a) == before


def test_merge_output_identity_and_reuse_chain(tmp_path):
    """A merge publishes its identity record with the output group; the merged
    population is reusable by sample, label-check and further runs without
    copying into data/; tampered or foreign-owner identity records are refused."""
    a = make_biz(tmp_path / "a")
    (a / "data" / "s1.csv").write_text(
        "id,cat,stratum\n001,k1,s1\n001,k2,s1\n002,k1,s1\n", encoding="utf-8")
    (a / "data" / "s2.csv").write_text(
        "id,cat,stratum\n002,k1,s2\n003,k1,s2\n004,k2,s2\n", encoding="utf-8")
    (a / "assets" / "rules.yaml").write_text("prefilter: {}\n", encoding="utf-8")
    cwd = tmp_path / "foreign-cwd"
    cwd.mkdir()
    # two dedup runs produce registered ledgers
    for run_id, source in (("d1", "s1.csv"), ("d2", "s2.csv")):
        r = _cli("run", "--workspace-root", str(a), "--owner", "biz-a",
                 "--run-id", run_id, "--input", str(a / "data" / source),
                 "--stages", "dedup", "--no-references", "--category-column", "cat",
                 cwd=cwd)
        assert r.returncode == 0, r.stdout + r.stderr
    merged_path = a / "workbench" / "merged.csv"
    r = _cli("merge", "--workspace-root", str(a), "--owner", "biz-a",
             "--source", str(a / "workbench" / "runs" / "d1" / "result.csv"),
             "--source", str(a / "workbench" / "runs" / "d2" / "result.csv"),
             "--id-column", "id", "--category-column", "cat",
             "--policy", "first", "--output", str(merged_path), cwd=cwd)
    assert r.returncode == 0, r.stdout + r.stderr
    merged_result = json.loads(r.stdout)["result"]
    assert merged_result["merged_ids"] == 4, merged_result
    identity_path = a / "workbench" / "merged.identity.json"
    assert merged_result["identity"] == str(identity_path)
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    assert identity["kind"] == "merge" and identity["owner"] == "biz-a"
    assert identity["output"]["sha256"] == file_sha(merged_path)
    memberships_path = a / "workbench" / "merged-memberships.csv"
    assert identity["memberships"]["sha256"] == file_sha(memberships_path)
    memberships = read_output_csv(memberships_path)
    assert len(memberships) == 5, memberships
    # reuse 1: sample on the registered merge output
    r = _cli("sample", "--workspace-root", str(a), "--owner", "biz-a",
             "--pool", str(merged_path), "--stratum", "stratum",
             "--confidence", "0.9", "--margin", "0.3", "--seed", "1",
             "--output-dir", str(a / "workbench" / "sample-out"), cwd=cwd)
    assert r.returncode == 0, r.stdout + r.stderr
    plan = json.loads((a / "workbench" / "sample-out" / "stratified_sample_plan.json")
                      .read_text(encoding="utf-8"))
    assert plan["population"]["sha256"] == file_sha(merged_path)
    # reuse 2: a further run with the merge output as input
    r = _cli("run", "--workspace-root", str(a), "--owner", "biz-a", "--run-id", "r-m",
             "--input", str(merged_path), "--stages", "copy", cwd=cwd)
    assert r.returncode == 0, r.stdout + r.stderr
    # reuse 3: label-check verified mode with the merge output as population
    frozen = a / "workbench" / "frozen.csv"
    frozen.write_text("id\n001\n002\n", encoding="utf-8")
    labeled = a / "workbench" / "labeled.csv"
    labeled.write_text("id,label\n001,T\n002,F\n", encoding="utf-8")
    plan_path = a / "workbench" / "plan.json"
    plan_path.write_text(json.dumps(
        {"input_sha256": file_sha(merged_path), "sample_sha256": file_sha(frozen),
         "N": 4, "n": 2, "task_id": "t1", "sample_role": "independent",
         "sample_status": "active"}), encoding="utf-8")
    record_path = a / "workbench" / "task.json"
    record_path.write_text(json.dumps({
        "task_id": "t1", "owner": "biz-a", "label_source": str(labeled),
        "label_source_sha256": file_sha(labeled),
        "sample_role": "independent", "sample_status": "active",
        "plan": str(plan_path), "plan_sha256": file_sha(plan_path),
        "population": str(merged_path), "population_sha256": file_sha(merged_path)}),
        encoding="utf-8")
    r = _cli("label-check", "--workspace-root", str(a), "--owner", "biz-a",
             "--labeled", str(labeled), "--frozen", str(frozen),
             "--task-record", str(record_path), "--pool", str(merged_path),
             "--label-column", "label", "--valid-label", "T", "--valid-label", "F",
             cwd=cwd)
    assert r.returncode == 0, r.stdout + r.stderr
    stats = json.loads(r.stdout)["result"]
    assert stats["identity_verified"] is True and stats["identity_gaps"] == []
    # a tampered identity record refuses reuse
    identity["output"]["sha256"] = "0" * 64
    identity_path.write_text(json.dumps(identity), encoding="utf-8")
    r = _cli("sample", "--workspace-root", str(a), "--owner", "biz-a",
             "--pool", str(merged_path), "--stratum", "stratum",
             "--confidence", "0.9", "--margin", "0.3", "--seed", "1",
             "--output-dir", str(a / "workbench" / "sample-out2"), cwd=cwd)
    assert r.returncode == 1 and "changed since its identity record" in (r.stdout + r.stderr)
    # a conflicting owner in the identity record is refused too
    identity["output"]["sha256"] = file_sha(merged_path)
    identity["owner"] = "biz-b"
    identity_path.write_text(json.dumps(identity), encoding="utf-8")
    r = _cli("sample", "--workspace-root", str(a), "--owner", "biz-a",
             "--pool", str(merged_path), "--stratum", "stratum",
             "--confidence", "0.9", "--margin", "0.3", "--seed", "1",
             "--output-dir", str(a / "workbench" / "sample-out3"), cwd=cwd)
    assert r.returncode == 1 and "belongs to 'biz-b'" in (r.stdout + r.stderr), \
        r.stdout + r.stderr
