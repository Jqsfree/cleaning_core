"""Batch command contract: explicit multi-category routing over ONE business,
overlap-aware aggregation, ledger recovery, isolation and recovery."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

N_ROOT = Path(__file__).resolve().parents[1]


def _workspace(tmp_path, owner="biz", rows="video_id,cat\n001,A\n001,B\n002,B\n"):
    root = tmp_path / owner
    for name in ("data", "assets", "workbench", "delivery"):
        (root / name).mkdir(parents=True, exist_ok=True)
    (root / "data" / "m.csv").write_text(rows, encoding="utf-8")
    return root


def _rule(root, name="dropA.yaml", field="cat", value="A"):
    path = root / "assets" / name
    path.write_text("prefilter:\n  rules:\n    - id: r1\n"
                    f"      when: {{exact: {{field: {field}, value: {value}}}}}\n",
                    encoding="utf-8")
    return f"assets/{name}"


def _run_batch(root, items, *, batch_id="b1", jobs=1, chunk=1,
               stages=("prefilter", "dedup"), owner="biz", keep="first",
               extra=(), stdin_text=None, children_grant=None):
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONPATH", "CLEANING_TRUSTED_BATCH_CHILDREN")}
    env.update(CLEANING_TRUSTED_ROOT=str(root), CLEANING_TRUSTED_OWNER=owner,
               PYTHONPATH=str(N_ROOT / "src"))
    if children_grant is not None:
        env["CLEANING_TRUSTED_BATCH_CHILDREN"] = children_grant
    cmd = [sys.executable, "-B", "-m", "cleaning_core.cli", "batch",
           "--workspace-root", str(root), "--owner", owner, "--batch-id", batch_id,
           "--id-column", "video_id", "--stages", *stages,
           "--items", "-", "--jobs", str(jobs), "--chunk-size", str(chunk), *extra]
    if keep and "dedup" in stages:
        cmd += ["--dedup-keep", keep]
    text = stdin_text if stdin_text is not None else \
        "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items)
    result = subprocess.run(cmd, env=env, capture_output=True, text=True,
                            input=text, cwd=str(N_ROOT))
    return result


def _body(result):
    assert result.stdout.strip(), result.stderr
    return json.loads(result.stdout)


def _ids(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return [row["video_id"] for row in csv.DictReader(fh)]


FA = {"field": "cat", "value": "A"}
FB = {"field": "cat", "value": "B"}


def _item(category, select, rule=None, path="data/m.csv", references=()):
    return {"category": category,
            "sources": [{"path": path, "version": "v1", "select": select}],
            "references": list(references), "rule_file": rule}


def test_drop_a_and_reversed_order_retain_b_only(tmp_path):
    for tag, rows in (("drop", "video_id,cat\n001,A\n001,B\n002,B\n"),
                      ("reversed", "video_id,cat\n001,B\n001,A\n002,B\n")):
        root = _workspace(tmp_path / tag, rows=rows)
        rule = _rule(root)
        result = _run_batch(root, [_item("A", FA, rule), _item("B", FB)],
                            batch_id=f"b-{tag}")
        assert result.returncode == 0, result.stdout + result.stderr
        body = _body(result)["result"]
        assert body["status"] == "completed"
        assert body["business_distinct_ids"] == 2
        by_cat = {c["category"]: c for c in body["categories"]}
        assert by_cat["A"]["unique_ids"] == 0
        assert _ids(by_cat["B"]["output"]) == ["001", "002"]


def test_registered_ledger_selection_recovers_memberships(tmp_path):
    root = _workspace(tmp_path)
    # produce a registered dedup result through the ordinary run command
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",)}
    env.update(CLEANING_TRUSTED_ROOT=str(root), CLEANING_TRUSTED_OWNER="biz",
               PYTHONPATH=str(N_ROOT / "src"))
    run = subprocess.run(
        [sys.executable, "-B", "-m", "cleaning_core.cli", "run",
         "--workspace-root", str(root), "--owner", "biz", "--run-id", "d1",
         "--input", "data/m.csv", "--id-column", "video_id", "--chunk-size", "1",
         "--stages", "dedup", "--dedup-keep", "first", "--no-references",
         "--category-column", "cat"], env=env, capture_output=True, text=True,
        cwd=str(N_ROOT))
    assert run.returncode == 0, run.stdout + run.stderr
    registered = str(root / "workbench" / "runs" / "d1" / "result.csv")
    # both categories select from the verified ledger, not the winning row
    items = [_item("A", {"ledger_column": "cat", "ledger_category": "A"},
                   path=registered),
             _item("B", {"ledger_column": "cat", "ledger_category": "B"},
                   path=registered)]
    result = _run_batch(root, items, batch_id="b-led", stages=("dedup",))
    assert result.returncode == 0, result.stdout + result.stderr
    body = _body(result)["result"]
    by_cat = {c["category"]: c for c in body["categories"]}
    # 001 belongs to both A and B by ledger; 002 only to B
    assert by_cat["A"]["unique_ids"] == 1 and by_cat["B"]["unique_ids"] == 2
    assert body["business_distinct_ids"] == 2
    total_members = sum(c["memberships"] for c in body["categories"])
    assert total_members == 3


def test_reference_excludes_001_for_a_only(tmp_path):
    root = _workspace(tmp_path)
    rule = _rule(root)
    ref = root / "data" / "ref.csv"
    ref.write_text("video_id\n001\n", encoding="utf-8")
    items = [_item("A", FA, rule, references=["data/ref.csv"]),
             _item("B", FB)]
    result = _run_batch(root, items, batch_id="b-ref")
    body = _body(result)["result"]
    by_cat = {c["category"]: c for c in body["categories"]}
    assert by_cat["A"]["unique_ids"] == 0  # A dropped by rule AND reference
    assert _ids(by_cat["B"]["output"]) == ["001", "002"]


def test_fragments_duplicates_unassigned_and_mixed(tmp_path):
    root = _workspace(tmp_path, rows="")
    (root / "data" / "m.csv").write_text(
        "video_id,cat\n001,A\n001,B\n002,B\n003,X\n", encoding="utf-8")
    # two fragments of category B spanning files, duplicates across files
    (root / "data" / "f1.csv").write_text("video_id,cat\n002,B\n004,B\n", encoding="utf-8")
    (root / "data" / "f2.csv").write_text("video_id,cat\n004,B\n005,B\n", encoding="utf-8")
    b_item = {"category": "B",
              "sources": [{"path": "data/m.csv", "version": "v1", "select": FB},
                          {"path": "data/f1.csv", "version": "v1", "select": FB},
                          {"path": "data/f2.csv", "version": "v1", "select": FB}],
              "references": [], "rule_file": None}
    result = _run_batch(root, [_item("A", FA), b_item], batch_id="b-frag",
                        stages=("dedup",), extra=["--unrouted", "exclude"])
    body = _body(result)["result"]
    by_cat = {c["category"]: c for c in body["categories"]}
    assert _ids(by_cat["B"]["output"]) == ["001", "002", "004", "005"]
    assert by_cat["B"]["input_rows"] == 6  # 001B,002B from m + 2 + 2
    assert body["excluded_unrouted_rows"] == {"data/m.csv": 1}  # 003,X unassigned
    assert body["business_distinct_ids"] == 4  # 003 was excluded, not counted
    # default without the explicit exclusion choice: refused, nothing written
    refused = _run_batch(root, [_item("A", FA), b_item], batch_id="b-frag-rej",
                         stages=("dedup",))
    refused_body = _body(refused)
    assert refused_body["ok"] is False \
        and ("unrouted input rows" in refused_body["error"]
             or any("unrouted input rows" in b
                    for b in (refused_body.get("result") or {}).get("blockers", [])))
    assert not (root / "workbench" / "batches" / "b-frag-rej").exists()


def test_structurally_invalid_batch_starts_zero_jobs(tmp_path):
    root = _workspace(tmp_path)
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in root.rglob("*") if p.is_file()}
    # duplicate category refuses before anything runs
    dup = _run_batch(root, [_item("A", FA), _item("A", FB)], batch_id="b-dup",
                     stages=("copy",), keep=None)
    dup_body = _body(dup)
    assert dup_body["ok"] is False and "duplicate category" in dup_body["error"]
    # missing source + unsupported stage: blocked plan, zero jobs
    items = [{"category": "C", "sources": [{"path": "data/missing.csv", "version": "v1",
                                            "select": "all"}], "references": []}]
    result = _run_batch(root, items, batch_id="b-bad", stages=("copy", "text_qc"),
                        keep=None)
    envelope = _body(result)
    body = envelope["result"]
    assert body["executable"] is False and body["status"] == "blocked"
    # A blocked execution is a nonzero OS status with ok=false, diagnostics kept.
    assert result.returncode != 0 and envelope["ok"] is False
    after = {p: hashlib.sha256(p.read_bytes()).hexdigest()
             for p in root.rglob("*") if p.is_file() and "batches" not in str(p)}
    assert after == before  # zero jobs, zero writes


def test_business_isolation_identical_ids_and_batch_ids(tmp_path):
    rule_a = {}
    rows = "video_id,cat\n001,A\n001,B\n002,B\n"
    root1 = _workspace(tmp_path / "one", owner="biz1", rows=rows)
    root2 = _workspace(tmp_path / "two", owner="biz2", rows=rows)
    (root1 / "assets" / "keep.yaml").write_text(
        "prefilter:\n  rules:\n    - id: r\n      when: {not_null: {field: cat}}\n",
        encoding="utf-8")
    (root2 / "assets" / "dropall.yaml").write_text(
        "prefilter:\n  rules:\n    - id: r\n      when: {not_null: {field: video_id}}\n",
        encoding="utf-8")
    items = [_item("A", FA, "assets/keep.yaml"), _item("B", FB)]
    r1 = _run_batch(root1, items, batch_id="same", owner="biz1")
    items2 = [_item("A", FA, "assets/dropall.yaml"), _item("B", FB, "assets/dropall.yaml")]
    r2 = _run_batch(root2, items2, batch_id="same", owner="biz2")
    body1 = _body(r1)["result"]
    body2 = _body(r2)["result"]
    assert body1["business_distinct_ids"] == 2
    assert all(c["unique_ids"] == 0 for c in body2["categories"])
    # nothing crossed workspaces
    assert not (root1 / "workbench" / "batches" / "same").samefile(
        root2 / "workbench" / "batches" / "same")


def test_completed_resume_is_verified_no_op(tmp_path):
    root = _workspace(tmp_path)
    result = _run_batch(root, [_item("A", FA), _item("B", FB)],
                        batch_id="b-res", stages=("dedup",))
    assert result.returncode == 0
    before = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in root.rglob("*") if p.is_file()}
    resumed = _run_batch(root, [_item("A", FA), _item("B", FB)],
                         batch_id="b-res", stages=("dedup",),
                         extra=["--resume"])
    assert resumed.returncode == 0
    body = _body(resumed)["result"]
    assert body["status"] == "completed"
    after = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in root.rglob("*") if p.is_file()}
    assert before == after  # verified no-op: no overwrites


def test_status_is_read_only(tmp_path):
    root = _workspace(tmp_path)
    _run_batch(root, [_item("A", FA), _item("B", FB)], batch_id="b-st",
               stages=("dedup",))
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",)}
    env.update(CLEANING_TRUSTED_ROOT=str(root), CLEANING_TRUSTED_OWNER="biz",
               PYTHONPATH=str(N_ROOT / "src"))
    before = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    cmd = [sys.executable, "-B", "-m", "cleaning_core.cli", "batch",
           "--workspace-root", str(root), "--owner", "biz", "--batch-id", "b-st",
           "--id-column", "video_id", "--stages", "dedup", "--items", "-",
           "--status"]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, input="",
                       cwd=str(N_ROOT))
    assert r.returncode == 0
    body = _body(r)
    assert body["result"]["status"] == "completed"
    after = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    assert before == after


def test_preserves_exact_strings_and_unassigned(tmp_path):
    rows = ("video_id,cat\n001,A\n1,B\nNA,B\n002,B\n")
    root = _workspace(tmp_path, rows=rows)
    result = _run_batch(root, [_item("A", FA), _item("B", FB)],
                        batch_id="b-exact", stages=("dedup",))
    body = _body(result)["result"]
    by_cat = {c["category"]: c for c in body["categories"]}
    assert _ids(by_cat["B"]["output"]) == ["1", "NA", "002"]  # exact strings kept
    assert body["excluded_unrouted_rows"] == {}  # no unassigned rows here


def test_parquet_unicode_quoted_newlines_and_worker_equivalence(tmp_path):
    import pandas as pd
    root = _workspace(tmp_path, rows="")
    (root / "data" / "p.parquet").write_bytes(b"")
    pd.DataFrame({"video_id": ["001", "001", "002", "na"],
                  "cat": ["A", "B", "B", "B"]}).to_parquet(
        root / "data" / "p.parquet", index=False)
    (root / "data" / "u.csv").write_text(
        'video_id,cat\n"multi\nline",B\nÜnïcødé,B\n002,B\n', encoding="utf-8")
    items = [_item("A", FA, path="data/p.parquet"),
             {"category": "B",
              "sources": [{"path": "data/p.parquet", "version": "v1", "select": FB},
                          {"path": "data/u.csv", "version": "v1", "select": FB}],
              "references": [], "rule_file": None}]
    single = _run_batch(root, items, batch_id="b-1", jobs=1, chunk=1,
                        stages=("dedup",))
    para = _run_batch(root, items, batch_id="b-4", jobs=4, chunk=2,
                      stages=("dedup",))
    s1 = _body(single)["result"]
    s4 = _body(para)["result"]
    assert s1["status"] == s4["status"] == "completed"
    assert s1["business_distinct_ids"] == s4["business_distinct_ids"] == 5
    for c1, c4 in zip(s1["categories"], s4["categories"]):
        assert _ids(c1["output"]) == _ids(c4["output"])
    by_cat = {c["category"]: c for c in s1["categories"]}
    ids_b = _ids(by_cat["B"]["output"])
    assert sorted(ids_b) == sorted(["001", "002", "na", "multi\nline", "Ünïcødé"])
    assert by_cat["A"]["unique_ids"] == 1


def test_on_error_stop_and_continue_partial_nonzero(tmp_path):
    root = _workspace(tmp_path)
    # category BAD fails at runtime: prefilter rule on an absent field
    (root / "assets" / "badrule.yaml").write_text(
        "prefilter:\n  rules:\n    - id: bad\n"
        "      when: {exact: {field: nope, value: x}}\n", encoding="utf-8")
    bad = {"category": "BAD",
           "sources": [{"path": "data/m.csv", "version": "v1", "select": "all"}],
           "references": [], "rule_file": "assets/badrule.yaml"}
    good = _item("B", FB)
    stop = _run_batch(root, [bad, good], batch_id="b-stop",
                      stages=("prefilter",), keep=None)
    body = _body(stop)["result"]
    assert body["partial"] is True and body["status"] == "failed"
    by_cat = {c["category"]: c for c in body["categories"]}
    assert by_cat["BAD"]["failed"]
    cont = _run_batch(root, [bad, good], batch_id="b-cont",
                      stages=("prefilter",), keep=None,
                      extra=["--on-error", "continue"])
    body2 = _body(cont)["result"]
    assert body2["partial"] is True
    by_cat2 = {c["category"]: c for c in body2["categories"]}
    assert by_cat2["B"]["unique_ids"] == 2  # unaffected job finished
    assert body2["failed"]


def test_nested_layout_requires_explicit_children(tmp_path):
    root = tmp_path / "biz"
    child = root / "sub" / "biz"
    for name in ("data", "assets", "workbench", "delivery"):
        (child / name).mkdir(parents=True)
    (child / "data" / "m.csv").write_text("video_id,cat\n001,A\n001,B\n002,B\n",
                                          encoding="utf-8")
    item = {"category": "A",
            "sources": [{"path": "sub/biz/data/m.csv", "version": "v1",
                         "select": FB}],
            "references": [], "rule_file": None}
    # without the explicit allowlist: refused
    denied = _run_batch(root, [item], batch_id="b-n1", stages=("dedup",),
                        extra=["--unrouted", "exclude"])
    denied_body = _body(denied)
    assert denied_body["ok"] is False or \
        denied_body["result"].get("executable") is False
    # with the flag but WITHOUT the trusted launcher grant: still refused —
    # a task flag can only narrow the launcher allowlist, never widen it
    flag_only = _run_batch(root, [item], batch_id="b-n1b", stages=("dedup",),
                           extra=["--allow-nested-child", "sub/biz",
                                  "--unrouted", "exclude"])
    assert flag_only.returncode != 0 and         "trusted" in (flag_only.stdout + flag_only.stderr)
    # with the explicit launcher allowlist: accepted
    ok = _run_batch(root, [item], batch_id="b-n2", stages=("dedup",),
                    extra=["--allow-nested-child", "sub/biz",
                           "--unrouted", "exclude"],
                    children_grant="sub/biz")
    assert ok.returncode == 0, ok.stdout + ok.stderr
    body = _body(ok)["result"]
    assert body["status"] == "completed"
    by_cat = {c["category"]: c for c in body["categories"]}
    assert _ids(by_cat["A"]["output"]) == ["001", "002"]


def test_changed_reference_or_rule_refuses_resume(tmp_path):
    """A reference or rule changed in place is part of the batch identity:
    resume must refuse with no writes instead of returning stale completed
    IDs."""
    root = _workspace(tmp_path, rows="video_id,cat,text\n001,A,first\n001,B,second\n002,B,ok\n003,A,last\n")
    ref = root / "data" / "ref.csv"
    ref.write_text("video_id\n001\n", encoding="utf-8")
    rule = _rule(root, field="cat", value="ZZZ")
    a = _item("A", FA, references=["data/ref.csv"])
    b = _item("B", FB)
    first = _run_batch(root, [dict(a, rule_file=rule), b], batch_id="b-ident",
                       stages=("prefilter", "dedup"))
    assert first.returncode == 0, first.stdout + first.stderr
    before = {p: (p.stat().st_mtime_ns, p.read_bytes())
              for p in (root / "workbench").rglob("*") if p.is_file()}
    # changed reference content: resume refused, nothing rewritten
    ref.write_text("video_id\n003\n", encoding="utf-8")
    changed_ref = _run_batch(root, [dict(a, rule_file=rule), b],
                             batch_id="b-ident",
                             stages=("prefilter", "dedup"), extra=["--resume"])
    assert changed_ref.returncode != 0
    # restored reference, but changed rule content: same refusal
    ref.write_text("video_id\n001\n", encoding="utf-8")
    (root / "assets" / Path(rule).name).write_text(
        "prefilter:\n  rules:\n    - id: r\n      when: {exact: {field: cat, value: A}}\n",
        encoding="utf-8")
    changed_rule = _run_batch(root, [dict(a, rule_file=rule), b],
                              batch_id="b-ident",
                              stages=("prefilter", "dedup"), extra=["--resume"])
    assert changed_rule.returncode != 0
    after = {p: (p.stat().st_mtime_ns, p.read_bytes())
             for p in (root / "workbench").rglob("*") if p.is_file()}
    assert before == after


def test_ledger_predicate_evaluates_selected_membership_both_orders(tmp_path):
    """A rule on the ledger category evaluates the selected membership, never
    just the winning metadata row: with (001,A),(001,B),(002,B) deduped first,
    ledger routing plus an exclude-A rule gives empty A and B={001,002} under
    both input orders."""
    for tag, rows in (("in0", "video_id,cat\n001,A\n001,B\n002,B\n"),
                      ("in1", "video_id,cat\n001,B\n001,A\n002,B\n")):
        root = _workspace(tmp_path / tag, rows=rows)
        env = {k: v for k, v in os.environ.items()
               if k not in ("PYTHONPATH", "CLEANING_TRUSTED_BATCH_CHILDREN")}
        env.update(CLEANING_TRUSTED_ROOT=str(root), CLEANING_TRUSTED_OWNER="biz",
                   PYTHONPATH=str(N_ROOT / "src"))
        run = subprocess.run(
            [sys.executable, "-B", "-m", "cleaning_core.cli", "run",
             "--workspace-root", str(root), "--owner", "biz", "--run-id", tag,
             "--input", "data/m.csv", "--id-column", "video_id",
             "--stages", "dedup", "--dedup-keep", "first", "--no-references",
             "--category-column", "cat"], env=env, capture_output=True,
            text=True, cwd=str(N_ROOT))
        assert run.returncode == 0, run.stdout + run.stderr
        registered = str(root / "workbench" / "runs" / tag / "result.csv")
        rule = _rule(root, field="cat", value="A")
        items = [_item("A", {"ledger_column": "cat", "ledger_category": "A"},
                       rule=rule, path=registered),
                 _item("B", {"ledger_column": "cat", "ledger_category": "B"},
                       rule=rule, path=registered)]
        result = _run_batch(root, items, batch_id=f"b-ledger-{tag}",
                            stages=("prefilter", "dedup"))
        assert result.returncode == 0, result.stdout + result.stderr
        body = _body(result)["result"]
        by_cat = {c["category"]: c for c in body["categories"]}
        assert _ids(by_cat["A"]["output"]) == []
        assert _ids(by_cat["B"]["output"]) == ["001", "002"]


def test_duplicate_source_assignment_refused(tmp_path):
    root = _workspace(tmp_path)
    item = _item("A", FA)
    item["sources"] = item["sources"] * 2
    result = _run_batch(root, [item, _item("B", FB)], batch_id="b-dup",
                        stages=("copy",))
    body = _body(result)
    assert body["ok"] is False or body["result"].get("executable") is False


def _hard_exit_after_first_child(root, items, batch_id):
    """Run a batch in a subprocess that hard-exits right after the first
    completed child, simulating a crash between child publication and parent
    state update."""
    code = ("import os,sys\n"
            "from cleaning_core import cli\n"
            "from cleaning_core.pipeline.runner import Pipeline\n"
            "old = Pipeline.execute\n"
            "def stop(p, *a, **kw):\n"
            "    result = old(p, *a, **kw)\n"
            "    if result['status'] == 'completed': os._exit(73)\n"
            "    return result\n"
            "Pipeline.execute = stop\n"
            "sys.exit(cli.main(sys.argv[1:]))\n")
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONPATH", "CLEANING_TRUSTED_BATCH_CHILDREN")}
    env.update(CLEANING_TRUSTED_ROOT=str(root), CLEANING_TRUSTED_OWNER="biz",
               PYTHONPATH=str(N_ROOT / "src"))
    text = "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items)
    return subprocess.run(
        [sys.executable, "-B", "-c", code, "batch", "--workspace-root",
         str(root), "--owner", "biz", "--batch-id", batch_id, "--id-column",
         "video_id", "--stages", "dedup", "--dedup-keep", "first", "--jobs",
         "1", "--chunk-size", "1", "--on-error", "continue", "--items", "-"],
        input=text, env=env, capture_output=True, text=True, cwd=str(N_ROOT))


def test_hard_exit_leaves_discoverable_partial_state_and_resume_reconciles(tmp_path):
    root = _workspace(tmp_path, rows="video_id,cat\n001,A\n001,B\n002,B\n")
    a, b = _item("A", FA), _item("B", FB)
    crashed = _hard_exit_after_first_child(root, [a, b], "b-crash")
    assert crashed.returncode == 73, crashed.stdout + crashed.stderr
    added = list((root / "workbench" / "runs").glob("*/result.csv"))
    assert len(added) == 1
    prior = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in added}
    # partial state is discoverable and neither not_started nor completed
    status = _run_batch(root, [a, b], batch_id="b-crash",
                        stages=("dedup",), extra=["--status"])
    state = _body(status)
    assert state["result"]["status"] not in ("not_started", "completed", None)
    # resume reuses the completed child untouched and starts the other one
    resumed = _run_batch(root, [a, b], batch_id="b-crash", stages=("dedup",),
                         extra=["--resume", "--on-error", "continue"])
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    body = _body(resumed)["result"]
    assert body["status"] == "completed"
    assert body["business_distinct_ids"] == 2
    by_cat = {c["category"]: c for c in body["categories"]}
    assert by_cat["A"]["output"] or by_cat["B"]["output"]
    assert all((p.stat().st_mtime_ns, p.read_bytes()) == v
               for p, v in prior.items())


# ---------------------------------------------------------------- P0: stable lock

_PAUSE_CHILD = (
    "import sys,time\n"
    "from pathlib import Path\n"
    "from cleaning_core import cli\n"
    "from cleaning_core.pipeline.runner import Pipeline\n"
    "old = Pipeline.execute\n"
    "def pause(p, *a, **kw):\n"
    "    Path('ready').touch()\n"
    "    for _ in range(600):\n"
    "        if Path('release').exists(): break\n"
    "        time.sleep(0.05)\n"
    "    return old(p, *a, **kw)\n"
    "Pipeline.execute = pause\n"
    "sys.exit(cli.main(sys.argv[1:]))\n"
)


def _paused_batch(root, items, batch_id, cwd, *, resume=False, extra_env=None,
                  code=_PAUSE_CHILD):
    """Launch a batch whose first child pauses on a ready/release handshake."""
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONPATH", "CLEANING_TRUSTED_BATCH_CHILDREN",
                        "CLEANING_BATCH_SCRATCH_ROOT")}
    env.update(CLEANING_TRUSTED_ROOT=str(root), CLEANING_TRUSTED_OWNER="biz",
               PYTHONPATH=str(N_ROOT / "src"))
    env.update(extra_env or {})
    text = "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items)
    args = ["batch", "--workspace-root", str(root), "--owner", "biz",
            "--batch-id", batch_id, "--id-column", "video_id", "--stages",
            "dedup", "--dedup-keep", "first", "--jobs", "1", "--chunk-size",
            "1", "--on-error", "continue", "--items", "-"]
    if resume:
        args.append("--resume")
    proc = subprocess.Popen([sys.executable, "-B", "-c", code, *args],
                            stdin=subprocess.PIPE, env=env, cwd=str(cwd),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True)
    proc.stdin.write(text)
    proc.stdin.close()
    proc.stdin = None  # Python <=3.11 communicate() flushes closed stdin and raises ValueError
    return proc


def _wait_ready(cwd, timeout=20):
    import time
    marker = Path(cwd) / "ready"
    for _ in range(int(timeout / 0.05)):
        if marker.exists():
            return True
        time.sleep(0.05)
    return False


def _state_status(root, batch_id):
    path = root / "workbench" / "batches" / batch_id / "batch.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("status")


def test_midrun_input_change_fails_without_publishing_or_rebinding(tmp_path):
    """A source changed while a child is paused must fail the batch nonzero,
    publish no completed state, and leave the already-computed child output
    untouched (never rebound to the new bytes)."""
    import time
    root = _workspace(tmp_path, rows="video_id,cat\n001,A\n001,B\n002,B\n")
    cwd = tmp_path / "orch"
    cwd.mkdir()
    items = [_item("A", FA), _item("B", FB)]
    first = _paused_batch(root, items, "b-drift", cwd)
    try:
        assert _wait_ready(cwd), "first never reached the child"
        source = root / "data" / "m.csv"
        before = source.read_bytes()
        source.write_bytes(b"video_id,cat\n901,A\n901,B\n902,B\n")
    finally:
        (cwd / "release").touch()
        out, err = first.communicate(timeout=60)
    assert first.returncode != 0, out + err
    state = _state_status(root, "b-drift")
    assert state != "completed", state
    # the child output computed from the validated bytes is preserved
    outputs = list((root / "workbench" / "runs").glob("*/result.csv"))
    assert outputs and all(p.is_file() for p in outputs)
    # resume with the changed bytes refuses instead of blessing them
    resumed = _run_batch(root, items, batch_id="b-drift", stages=("dedup",),
                         extra=["--resume", "--on-error", "continue"])
    assert resumed.returncode != 0
    # restoring the validated bytes makes the resume complete
    source.write_bytes(before)
    resumed = _run_batch(root, items, batch_id="b-drift", stages=("dedup",),
                         extra=["--resume", "--on-error", "continue"])
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert _body(resumed)["result"]["status"] == "completed"


def test_resume_contender_with_other_scratch_root_fails_under_stable_lock(tmp_path, monkeypatch):
    """A --resume contender with a different CLEANING_BATCH_SCRATCH_ROOT must
    meet the SAME lock and fail while the original succeeds."""
    root = _workspace(tmp_path, rows="video_id,cat\n001,A\n001,B\n002,B\n")
    cwd = tmp_path / "orch"
    cwd.mkdir()
    items = [_item("A", FA), _item("B", FB)]
    other_scratch = tmp_path / "other-scratch"
    first = _paused_batch(root, items, "b-lock", cwd)
    try:
        assert _wait_ready(cwd), "first never reached the child"
        monkeypatch.setenv("CLEANING_BATCH_SCRATCH_ROOT",
                           str(tmp_path / "other-scratch"))
        second = _run_batch(root, items, batch_id="b-lock", stages=("dedup",),
                            extra=["--resume"])
    finally:
        (cwd / "release").touch()
        out, err = first.communicate(timeout=60)
    assert first.returncode == 0, out + err
    assert second.returncode != 0
    body = _body(second)
    assert body["ok"] is False and "lock" in str(body.get("error", "")).lower()


def test_lock_contention_during_cleanup(tmp_path):
    """A contender arriving while the original holds the lock during its
    final cleanup also fails; the original still completes."""
    import time
    root = _workspace(tmp_path, rows="video_id,cat\n001,A\n001,B\n002,B\n")
    cwd = tmp_path / "orch"
    cwd.mkdir()
    items = [_item("A", FA), _item("B", FB)]
    slow_cleanup = (
        "import sys,time\n"
        "from pathlib import Path\n"
        "from cleaning_core import cli\n"
        "from cleaning_core.pipeline import batch as batch_mod\n"
        "old = batch_mod.Batch._remove_scratch\n"
        "def slow(self):\n"
        "    Path('cleanup').touch()\n"
        "    for _ in range(600):\n"
        "        if Path('release').exists(): break\n"
        "        time.sleep(0.05)\n"
        "    old(self)\n"
        "batch_mod.Batch._remove_scratch = slow\n"
        "sys.exit(cli.main(sys.argv[1:]))\n"
    )
    first = _paused_batch(root, items, "b-cleanup", cwd, code=slow_cleanup)
    try:
        for _ in range(400):
            if (cwd / "cleanup").exists() or first.poll() is not None:
                break
            time.sleep(0.05)
        assert (cwd / "cleanup").exists(), "original never reached cleanup"
        contender = _run_batch(root, items, batch_id="b-cleanup",
                               stages=("dedup",), extra=["--resume"])
    finally:
        (cwd / "release").touch()
        out, err = first.communicate(timeout=60)
    assert first.returncode == 0, out + err
    assert contender.returncode != 0


def test_unknown_scratch_files_survive_completion(tmp_path):
    """Files in the scratch directory this batch did not create are left
    byte-identical; only owned staging files are removed on completion."""
    root = _workspace(tmp_path, rows="video_id,cat\n001,A\n001,B\n002,B\n")
    key = hashlib.sha256(
        f"b-keep|{root}".encode("utf-8")).hexdigest()[:16]
    scratch = Path.home() / ".cache" / f"cleaning-batch-{key}"
    scratch.mkdir(parents=True, exist_ok=True)
    marker = scratch / "unrelated.txt"
    marker.write_text("fixture", encoding="utf-8")
    try:
        result = _run_batch(root, [_item("A", FA)], batch_id="b-keep",
                            stages=("dedup",),
                            extra=["--unrouted", "exclude"])
        assert result.returncode == 0, result.stdout + result.stderr
        assert marker.is_file()
        assert marker.read_text(encoding="utf-8") == "fixture"
        leftovers = [p.name for p in scratch.iterdir()]
        assert not any(name.endswith((".csv", ".parquet", ".sqlite3"))
                       for name in leftovers)
    finally:
        marker.unlink(missing_ok=True)


# ------------------------------------------------- P1: bounded routing/index

def test_bounded_writers_many_categories_with_empty_and_order(tmp_path):
    """300 routed categories complete under a bounded open-writer cap with
    exact per-category order and a well-formed empty partition."""
    root = _workspace(tmp_path, rows="video_id,cat,text\n")
    rows = [f"{i:03d},c{i % 250},t" for i in range(1000)]
    rows.append("500,zzz,unrouted")
    (root / "data" / "m.csv").write_text("video_id,cat,text\n" + "\n".join(rows) + "\n",
                                          encoding="utf-8")
    items = [_item(f"c{k}", {"field": "cat", "value": f"c{k}"})
             for k in range(250)]
    items.append(_item("empty", {"field": "cat", "value": "nope"}))
    result = _run_batch(root, items, batch_id="b-fd", jobs=1, chunk=500,
                        stages=("copy",), keep=None,
                        extra=["--unrouted", "exclude"])
    body = _body(result)
    assert body["ok"] and body["result"]["status"] == "completed", \
        str(body)[:400]
    by_cat = {c["category"]: c for c in body["result"]["categories"]}
    for k in (0, 1, 249):
        expected = [f"{i:03d}" for i in range(1000) if i % 250 == k]
        assert _ids(by_cat[f"c{k}"]["output"]) == expected
    # the empty category is a valid, header-only output
    assert _ids(by_cat["empty"]["output"]) == []
    # unrouted rows are counted, not silently dropped
    assert body["result"]["excluded_unrouted_rows"] == {"data/m.csv": 1}


def test_membership_index_is_disk_backed_and_bounded(tmp_path):
    """Population-sized membership goes to a shared sqlite index on disk, not
    a Python set: constructing a one-million-membership index adds only a
    bounded amount of process memory."""
    import resource
    import tempfile
    from cleaning_core.pipeline.batch import _LedgerMembershipIndex
    with tempfile.TemporaryDirectory() as td:
        ledger = Path(td) / "ledger.csv"
        with ledger.open("w", encoding="utf-8", newline="") as fh:
            fh.write("video_id,category_column,category\n")
            for i in range(1_000_000):
                fh.write(f"{i:07d},cat,c{i % 4}\n")
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        index = _LedgerMembershipIndex(
            Path(td) / "index.sqlite3", ledger,
            [("cat", "c0"), ("cat", "c1")], id_column="video_id")
        try:
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            growth_mib = (peak - before) / 2 ** 20
            print(f"peak membership-index RSS growth: {growth_mib:.1f} MiB "
                  "for 1,000,000 memberships")
            # a population-sized Python set of these IDs would add hundreds
            # of MiB; the disk index adds a small bounded amount.
            assert growth_mib < 60, growth_mib
            assert index.contains(("cat", "c0"), "0000004")
            assert not index.contains(("cat", "c2"), "0000002")
        finally:
            index.close()


def test_parquet_null_vs_empty_and_single_run_predicate_equivalence(tmp_path):
    """Parquet nulls stay distinct from empty strings through routing, and a
    rule predicate returns the same IDs in an ordinary single run and in the
    batch engine."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    root = _workspace(tmp_path, rows="video_id,cat\n001,A\n002,B\n")
    pq.write_table(pa.table({
        "video_id": ["001", "002", "003"],
        "cat": ["A", "A", "A"],
        "value": [None, "", "x"],
    }), root / "data" / "m.parquet")
    # staged partition keeps None and "" distinct
    from cleaning_core.workspace import Workspace
    from cleaning_core.pipeline import batch as batch_mod
    items_text = json.dumps(
        {"category": "A", "references": [], "rule_file": None,
         "sources": [{"path": "data/m.parquet", "version": "v1",
                      "select": "all"}]})
    items = batch_mod.parse_items(items_text, workspace_root=str(root))
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    ws = Workspace(str(root), owner="biz").authorize_batch_inputs(scratch)
    b = batch_mod.Batch(ws, batch_id="p-null", id_column="video_id",
                        stages=["copy"], chunk_size=2, jobs=1,
                        on_error="continue", dedup_keep="first", items=items)
    b.scratch = scratch
    partitions = b._route_partitions()
    table = pq.read_table(partitions["A"])
    column = table.column("value").to_pylist()
    assert column[0] is None and column[1] == ""
    # single run vs batch: same predicate, same returned IDs
    rule = root / "assets" / "nullrule.yaml"
    rule.write_text("prefilter:\n  rules:\n    - id: r\n"
                    "      when: {exact: {field: value, value: ''}}\n",
                    encoding="utf-8")
    single = subprocess.run(
        [sys.executable, "-B", "-m", "cleaning_core.cli", "run",
         "--workspace-root", str(root), "--owner", "biz", "--run-id", "single",
         "--input", "data/m.parquet", "--id-column", "video_id",
         "--stages", "prefilter", "dedup", "--no-references",
         "--rule-file", "assets/nullrule.yaml",
         "--dedup-keep", "first"],
        env={**{k: v for k, v in os.environ.items()
                if k not in ("PYTHONPATH",)},
             "CLEANING_TRUSTED_ROOT": str(root),
             "CLEANING_TRUSTED_OWNER": "biz",
             "PYTHONPATH": str(N_ROOT / "src")},
        capture_output=True, text=True, cwd=str(N_ROOT))
    assert single.returncode == 0, single.stdout + single.stderr
    batch = _run_batch(root, [_item("A", "all", rule="assets/nullrule.yaml",
                                    path="data/m.parquet")],
                       batch_id="p-rule", stages=("prefilter", "dedup"),
                       keep="first")
    body = _body(batch)
    assert body["ok"], str(body)[:400]
    by_cat = {c["category"]: c for c in body["result"]["categories"]}
    single_out = root / "workbench" / "runs" / "single"
    if (single_out / "result.parquet").is_file():
        import pyarrow.parquet as pq
        single_ids = pq.read_table(single_out / "result.parquet").column(
            "video_id").to_pylist()
    else:
        single_ids = _ids(single_out / "result.csv")
    assert _ids(by_cat["A"]["output"]) == single_ids


def test_hard_exit_before_publication_retry_sees_only_new_ids(tmp_path):
    """A hard exit after routing but before partition assembly (no
    batch.json) leaves no reusable staged state: retrying the same batch
    with or without --resume on changed input returns exactly the new IDs,
    and a fresh batch id succeeds as control. Stale files of the dead
    attempt are never appended to or taken ownership of."""
    import pyarrow  # noqa: F401  (assert the engine the probes rely on)
    root = _workspace(tmp_path, rows="video_id,cat\n001,A\n002,B\n")
    cwd = tmp_path / "orch"
    cwd.mkdir()
    crash = (
        "import sys,os\n"
        "from cleaning_core import cli\n"
        "from cleaning_core.pipeline import batch\n"
        "batch._concatenate_partition = lambda *a, **kw: os._exit(73)\n"
        "sys.exit(cli.main(sys.argv[1:]))\n"
    )
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONPATH", "CLEANING_TRUSTED_BATCH_CHILDREN")}
    env.update(CLEANING_TRUSTED_ROOT=str(root), CLEANING_TRUSTED_OWNER="biz",
               PYTHONPATH=str(N_ROOT / "src"))
    text = json.dumps(_item("A", "all")) + "\n"
    args = ["batch", "--workspace-root", str(root), "--owner", "biz",
            "--batch-id", "b-crash2", "--id-column", "video_id",
            "--stages", "dedup", "--dedup-keep", "first", "--jobs", "1",
            "--chunk-size", "2", "--on-error", "continue", "--items", "-"]
    crashed = subprocess.run([sys.executable, "-B", "-c", crash, *args],
                             input=text, env=env, capture_output=True,
                             text=True, cwd=str(cwd))
    assert crashed.returncode == 73, crashed.stdout + crashed.stderr
    assert not (root / "workbench" / "batches" / "b-crash2" / "batch.json").exists()
    (root / "data" / "m.csv").write_bytes(b"video_id,cat\n901,A\n902,B\n")

    def ids_of(result):
        out = Path(result["categories"][0]["output"])
        assert out.is_relative_to(root)
        return _ids(out)

    # plain retry first: once state exists, a non-resume run must refuse
    for tag, extra in (("plain", []), ("resume", ["--resume"])):
        retry = subprocess.run(
            [sys.executable, "-B", "-m", "cleaning_core.cli", *args, *extra],
            input=text, env={**env, "PYTHONPATH": str(N_ROOT / "src")},
            capture_output=True, text=True, cwd=str(N_ROOT))
        assert retry.returncode == 0, retry.stdout + retry.stderr
        body = _body(retry)["result"]
        assert body["status"] == "completed"
        assert ids_of(body) == ["901", "902"], (tag, ids_of(body))

    fresh_args = ["batch", "--workspace-root", str(root), "--owner", "biz",
                  "--batch-id", "b-fresh-ids", "--id-column", "video_id",
                  "--stages", "dedup", "--dedup-keep", "first", "--jobs", "1",
                  "--chunk-size", "2", "--on-error", "continue", "--items", "-"]
    control = subprocess.run(
        [sys.executable, "-B", "-m", "cleaning_core.cli", *fresh_args],
        input=text, env={**env, "PYTHONPATH": str(N_ROOT / "src")},
        capture_output=True, text=True, cwd=str(N_ROOT))
    assert control.returncode == 0, control.stdout + control.stderr
    body = _body(control)["result"]
    assert body["status"] == "completed" and ids_of(body) == ["901", "902"]
