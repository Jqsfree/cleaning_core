"""Smoke test: installed CLI commands on synthetic data."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


from conftest import cli_env

_SRC = str(Path(__file__).resolve().parents[1] / "src")


def _cli(*args, cwd):
    # run from the checkout source tree so any interpreter with the
    # declared dependencies can execute the CLI without installation;
    # true installed-wheel coverage lives in test_installed_cli.py
    root = next(value for flag, value in zip(args, args[1:])
                if flag == "--workspace-root")
    env = cli_env(root)
    env["PYTHONPATH"] = _SRC + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return subprocess.run([sys.executable, "-B", "-m", "cleaning_core.cli", *args],
                          capture_output=True, text=True, cwd=cwd, env=env)


def test_cli_sample_merge_label_check(tmp_path):
    cwd = tmp_path
    # a synthetic workspace: sources under data/, outputs under workbench/
    root = cwd / "biz"
    for area in ("data", "assets", "delivery", "workbench"):
        (root / area).mkdir(parents=True)
    pool = root / "data" / "pool.csv"
    rows = ["id,stratum,score"] + [f"{i:04d},{'a' if i % 2 else 'b'},{i}" for i in range(20)]
    pool.write_text("\n".join(rows) + "\n", encoding="utf-8")
    result = _cli("sample", "--workspace-root", str(root), "--owner", "biz",
                  "--pool", str(pool), "--stratum", "stratum", "--seed", "3",
                  "--confidence", "0.9", "--margin", "0.1",
                  "--output-dir", str(root / "workbench" / "sample"), cwd=cwd)
    assert result.returncode == 0, result.stderr + result.stdout
    payload = json.loads(result.stdout)
    assert payload["ok"] and payload["result"]["n"] > 0

    a = root / "data" / "a.csv"
    a.write_text("id,k,label\n001,k1,T\n002,k2,F\n", encoding="utf-8")
    b = root / "data" / "b.csv"
    b.write_text("id,k,label\n001,k2,T\n003,k1,T\n", encoding="utf-8")
    result = _cli("merge", "--workspace-root", str(root), "--owner", "biz",
                  "--source", str(a), "--source", str(b), "--id-column", "id",
                  "--category-column", "k", "--policy", "priority",
                  "--output", str(root / "workbench" / "merged.csv"), cwd=cwd)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["result"]["merged_ids"] == 3

    labeled = root / "workbench" / "labeled.csv"
    labeled.write_text("id,label\n001,T\n002,F\n", encoding="utf-8")
    frozen = root / "workbench" / "frozen.csv"
    frozen.write_text("id\n001\n002\n", encoding="utf-8")
    result = _cli("label-check", "--workspace-root", str(root), "--owner", "biz",
                  "--labeled", str(labeled), "--frozen", str(frozen), cwd=cwd)
    assert result.returncode == 0
    payload = json.loads(result.stdout)
    assert payload["result"]["ids_equal"]
    # ID equality alone is count-only: verified identity needs the task-record
    # chain (see test_engineering_fixes.py), so it stays False here by design.
    assert payload["result"]["identity_verified"] is False


def test_cli_run_mock_end_to_end(tmp_path):
    cwd = tmp_path
    root = cwd / "biz"
    for d in ("data", "assets", "delivery"):
        (root / d).mkdir(parents=True)
    data = root / "data" / "input.csv"
    data.write_text("id,text\n001,hello\n002,world\n", encoding="utf-8")
    prompt = root / "assets" / "prompt.txt"
    prompt.write_text("Classify: {{text}}", encoding="utf-8")
    common = ["--workspace-root", str(root), "--owner", "biz", "--run-id", "r1",
              "--input", str(data), "--id-column", "id",
              "--stages", "prefilter", "dedup", "text_qc"]
    result = _cli("run", *common, cwd=cwd)
    # prefilter requires --rule-file: explicit failure, no writes
    assert result.returncode == 1
    assert "rule-file" in (result.stdout + result.stderr)
    rules = root / "assets" / "rules.yaml"
    rules.write_text("prefilter:\n  rules:\n  - id: keep_all\n    when:\n      not_null: {field: text}\n",
                     encoding="utf-8")
    result = _cli("run", *common, "--plan", cwd=cwd)
    assert result.returncode == 1
    # plan needs full QC options
    qc = ["--rule-file", str(rules), "--no-references", "--provider", "mock",
          "--model", "m", "--prompt", str(prompt), "--input-field", "text",
          "--label-protocol", "exact_tfu", "--routes", "T=accept", "F=reject", "U=review",
          "--workers", "1", "--max-inflight", "1", "--timeout", "5", "--retries", "0",
          "--sample", "0", "--seed", "1", "--requests-per-minute", "0",
          "--mock-response", "T"]
    result = _cli("run", *common, *qc, "--plan", cwd=cwd)
    assert result.returncode == 0, result.stderr + result.stdout
    plan = json.loads(result.stdout)
    assert plan["result"]["executable"] is True, plan["result"]["problems"]
    result = _cli("run", *common, *qc, cwd=cwd)
    assert result.returncode == 0, result.stderr + result.stdout
    manifest = json.loads(result.stdout)["result"]
    assert manifest["status"] == "completed"
    result = _cli("status", "--workspace-root", str(root), "--run-id", "r1",
                  "--input", str(data), cwd=cwd)
    assert result.returncode == 0 and json.loads(result.stdout)["result"]["status"] == "completed"
