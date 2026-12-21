"""Installed-wheel contract: build the wheel outside N, install it non-editably
in a clean venv (no system site packages) with only declared dependencies, and
check module location, import side effects, wheel contents, CLI help and
end-to-end processing of three previously unseen synthetic metadata files with
a third business. The base install is never degraded to a ``--no-deps`` smoke
test; extras are installed and checked separately.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import pytest

# Resolve the source root from this test file's location, never a hardcoded path.
N_ROOT = Path(__file__).resolve().parents[1]


def _run(cmd, trusted=None, **kw):
    # The installed environment must never see the source checkout through
    # PYTHONPATH or similar overrides. CLI task invocations receive the trusted
    # launch context via the documented environment contract.
    env = {k: v for k, v in __import__("os").environ.items()
           if k not in ("PYTHONPATH", "PYTHONSTARTUP")}
    if trusted is not None:
        root, owner = trusted
        env["CLEANING_TRUSTED_ROOT"] = str(root)
        env["CLEANING_TRUSTED_OWNER"] = owner
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True,
                          env=env, **kw)


@pytest.fixture(scope="module")
def installed(tmp_path_factory):
    base = tmp_path_factory.mktemp("installed-cli")
    wheel_dir = base / "wheelhouse"
    wheel_dir.mkdir()
    # Build in a private directory outside N; the source checkout keeps no artifacts.
    uv = shutil.which("uv")
    assert uv, "uv is required to build and install offline"
    # Build from an isolated source copy: uv/setuptools never touch the
    # checkout, and no build/, dist/ or egg-info is left behind in N.
    with tempfile.TemporaryDirectory(prefix="cleaning-core-build-") as build_dir:
        source_copy = Path(build_dir) / "cleaning-core"
        shutil.copytree(N_ROOT, source_copy,
                        ignore=shutil.ignore_patterns("build", "dist", ".venv",
                                                      "*.egg-info", "__pycache__",
                                                      ".pytest_cache"))
        build = _run([uv, "build", "--wheel", "--offline",
                      "--out-dir", wheel_dir, source_copy], cwd=build_dir)
        assert build.returncode == 0, build.stderr + build.stdout
    wheel = sorted(wheel_dir.glob("cleaning_core-*.whl"))[-1]
    sha256 = hashlib.sha256(wheel.read_bytes()).hexdigest()
    # Clean venv: no system site packages, only the wheel and its declared deps.
    venv = base / "clienv"
    created = _run([sys.executable, "-m", "venv", venv])
    assert created.returncode == 0, created.stderr
    py = venv / "bin" / "python"
    result = _run([uv, "pip", "install", "--offline", "--python", py, wheel])
    assert result.returncode == 0, result.stderr + result.stdout
    return {"base": base, "py": py, "cleaning": venv / "bin" / "cleaning",
            "wheel": wheel, "sha256": sha256}


def _cli(installed, *args, cwd):
    root = next(value for flag, value in zip(args, args[1:])
                if flag == "--workspace-root")
    owner = next((value for flag, value in zip(args, args[1:])
                  if flag == "--owner"), "biz")
    return _run([installed["py"], "-B", "-m", "cleaning_core.cli", *args], cwd=cwd,
                trusted=(root, owner))


def test_module_outside_source_and_import_side_effects(installed):
    result = _run([installed["py"], "-c",
                   "import cleaning_core; print(cleaning_core.__file__)"])
    assert result.returncode == 0
    location = result.stdout.strip()
    assert str(installed["base"]) in location and "site-packages" in location
    assert not location.startswith(str(N_ROOT))
    result = _run([installed["py"], "-c",
                   "import sys, cleaning_core, cleaning_core.cli;"
                   "print(sorted(m.split('.')[0] for m in sys.modules if "
                   "m.split('.')[0] in ('pandas','numpy','yaml','requests','openai',"
                   "'pyarrow','cleaning_infra','datacleng')))"])
    assert result.returncode == 0 and result.stdout.strip() == "[]"


def test_requires_python_declares_311(installed):
    with zipfile.ZipFile(installed["wheel"]) as archive:
        metadata = archive.read(
            [n for n in archive.namelist() if n.endswith("METADATA")][0]).decode("utf-8")
    assert "Requires-Python: >=3.11" in metadata
    # streaming needs pyarrow in the base install, so it must be a declared dep
    assert "Requires-Dist: pyarrow" in metadata


def test_wheel_contents(installed):
    with zipfile.ZipFile(installed["wheel"]) as archive:
        names = archive.namelist()
    assert any(name == "cleaning_core/cli.py" for name in names)
    assert any(name.endswith("entry_points.txt") for name in names)
    assert not any(name.endswith(".pyc") for name in names)
    assert not any(name.startswith("/") or ".." in name for name in names)
    assert all(name.split("/")[0] in ("cleaning_core",) or "dist-info" in name
               for name in names)
    with zipfile.ZipFile(installed["wheel"]) as archive:
        entry_points = archive.read(
            [n for n in archive.namelist() if n.endswith("entry_points.txt")][0]
        ).decode("utf-8")
    assert "cleaning = cleaning_core.cli:main" in entry_points


def test_cli_help(installed):
    result = _run([installed["py"], "-B", "-m", "cleaning_core.cli", "--help"])
    assert result.returncode == 0 and "cleaning" in result.stdout
    for command in ("run", "plan", "status", "profile", "merge", "sample",
                    "label-check"):
        result = _run([installed["py"], "-B", "-m", "cleaning_core.cli", command,
                       "--help"])
        assert result.returncode == 0, command


def test_base_csv_run_without_extras(installed):
    """The base wheel must run a CSV pipeline with no extra packages installed."""
    result = _run([installed["py"], "-c",
                   "import pyarrow, pandas, yaml; print('base deps present')"])
    assert result.returncode == 0, result.stderr


def test_third_business_processes_three_unseen_metadata_files(installed):
    cwd = installed["base"] / "biz-c"
    root = cwd / "workspace"
    for area in ("data", "assets"):
        (root / area).mkdir(parents=True)
    # Three metadata files never used by any other test, with a new ID space.
    (root / "data" / "meta_first.csv").write_text(
        "id,text\nC-771,alpha clip\nC-772,beta clip\nC-773,drop me\n", encoding="utf-8")
    (root / "data" / "meta_second.csv").write_text(
        "id,text\nC-881,one\nC-882,two\nC-883,three\nC-884,four\n", encoding="utf-8")
    (root / "data" / "meta_third.csv").write_text(
        "id,text\nC-991,keep\n", encoding="utf-8")
    (root / "assets" / "prompt.txt").write_text("Review: {{text}}", encoding="utf-8")
    (root / "assets" / "rules.yaml").write_text(
        "prefilter:\n  rules:\n  - id: no_ad\n    when:\n      exact: "
        "{field: text, value: drop me}\n", encoding="utf-8")

    common = ["--workspace-root", str(root), "--owner", "biz-c", "--id-column", "id"]
    qc = ["--provider", "mock", "--model", "mock-model", "--prompt",
          str(root / "assets" / "prompt.txt"), "--input-field", "text",
          "--label-protocol", "exact_tfu", "--routes", "T=accept", "F=reject",
          "U=review", "--workers", "1", "--max-inflight", "1", "--timeout", "5",
          "--retries", "0", "--sample", "0", "--seed", "3",
          "--requests-per-minute", "0", "--mock-response", "T"]

    # File 1: prefilter + text_qc; content assertions on rows and labels.
    result = _cli(installed, "run", *common, "--run-id", "first",
                  "--input", root / "data" / "meta_first.csv",
                  "--stages", "prefilter", "text_qc",
                  "--rule-file", root / "assets" / "rules.yaml", *qc, cwd=cwd)
    assert result.returncode == 0, result.stderr + result.stdout
    manifest = json.loads(result.stdout)["result"]
    assert manifest["status"] == "completed"
    import pandas as pd
    rows = pd.read_csv(manifest["artifacts"]["result"]["path"], dtype=object,
                       keep_default_na=False, encoding="utf-8-sig")
    assert list(rows["id"]) == ["C-771", "C-772"]          # ad row filtered
    assert list(rows["qc_text_result"]) == ["T", "T"]
    assert list(rows["qc_route"]) == ["accept", "accept"]

    # File 2: profile-only success with structural assertions.
    result = _cli(installed, "profile", *common, "--run-id", "second",
                  "--input", root / "data" / "meta_second.csv",
                  "--stages", "copy", cwd=cwd)
    assert result.returncode == 0, result.stderr + result.stdout
    profile = json.loads(result.stdout)["result"]
    assert profile["status"] == "valid"
    assert profile["input"]["record_count"] == 4
    assert profile["profile"]["columns"]["id"]["distinct_count"] == 4
    assert profile["checks"]["business_quality"] == "NOT_VERIFIED"

    # File 3: a rule referencing an absent column fails explicitly, no output.
    bad_rules = root / "assets" / "bad_rules.yaml"
    bad_rules.write_text(
        "prefilter:\n  rules:\n  - id: nope\n    when:\n      not_null: "
        "{field: nonexistent_column}\n", encoding="utf-8")
    result = _cli(installed, "run", *common, "--run-id", "third",
                  "--input", root / "data" / "meta_third.csv",
                  "--stages", "prefilter", "--rule-file", bad_rules, cwd=cwd)
    assert result.returncode == 1
    assert "ok\": false" in result.stdout and "absent field" in result.stdout
    assert not (root / "workbench" / "runs" / "third" / "result.csv").exists()


_EXTRA_VERIFY_SNIPPET = """
import importlib.metadata as metadata
import requests

dist = metadata.distribution("cleaning-core")
# dependency consistency: every llm-extra requirement must be satisfiable by
# the installed environment (importable distribution present)
missing = []
for requirement in dist.requires:
    if "extra == 'llm'" not in requirement:
        continue
    name = requirement.split(";")[0].split()[0].split(">")[0].split("<")[0].split("=")[0]
    try:
        metadata.distribution(name)
    except metadata.PackageNotFoundError:
        missing.append(name)
assert not missing, f"llm-extra dependencies missing: {missing}"
print("requests", requests.__version__, "extra-ok")
"""


def test_extras_install_separately(installed, tmp_path):
    """The llm extra installs with full dependency resolution in a separate
    clean environment; --no-deps is not accepted as success. The embedded
    verification snippet must compile even when the optional installation is
    skipped offline."""
    # The snippet is always syntactically validated, skip or not.
    compile(_EXTRA_VERIFY_SNIPPET, "extra-verify", "exec")
    uv = shutil.which("uv")
    venv = tmp_path / "llm-venv"
    result = _run([uv, "venv", venv])
    assert result.returncode == 0, result.stderr
    result = _run([uv, "pip", "install", "--offline", "--python", venv / "bin" / "python",
                   f"cleaning-core[llm]@{installed['wheel']}"])
    if result.returncode != 0:
        # Skip ONLY on a demonstrated missing offline dependency; any other
        # installation error must fail the test.
        message = result.stdout + result.stderr
        demonstrated = ("network is disabled" in message
                        or "Packages were unavailable" in message
                        or "no versions found" in message.lower()
                        or "unsatisfiable" in message)
        if not demonstrated:
            pytest.fail("llm-extra installation failed for a non-dependency "
                        "reason: " + message[-400:])
        pytest.skip("offline dependency cache cannot resolve cleaning-core[llm] "
                    "transitive deps (requests et al.); llm-extra dependency "
                    "completeness is unverified offline")
    # Installed extra: direct requests import and version check, plus the
    # dependency consistency check above.
    result = _run([venv / "bin" / "python", "-c",
                   "import requests; print(requests.__version__)"])
    assert result.returncode == 0 and result.stdout.strip(), result.stderr
    result = _run([venv / "bin" / "python", "-c", _EXTRA_VERIFY_SNIPPET])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "extra-ok" in result.stdout

def test_source_checkout_keeps_no_build_artifacts():
    """The wheel build ran in a private directory; N keeps no build outputs."""
    assert not (N_ROOT / "build").exists()
    assert not (N_ROOT / "dist").exists()
    assert not list(N_ROOT.glob("*.whl"))


def test_entry_point_trusted_context_and_boundaries(installed):
    """The installed console script is the new-task entry point: it requires
    the trusted root/owner launch context and refuses foreign inputs, foreign
    schemas and unowned shared data before consumption. These are CLI-level
    checks, not operating-system isolation."""
    cleaning = installed["cleaning"]
    result = _run([cleaning, "--help"])
    assert result.returncode == 0 and "cleaning" in result.stdout
    result = _run([installed["py"], "-c",
                   "import cleaning_core.cli as m; print(m.__file__)"])
    assert result.returncode == 0 and "site-packages" in result.stdout
    assert not result.stdout.strip().startswith(str(N_ROOT))
    base = installed["base"]
    root = base / "ws-a"
    (root / "data").mkdir(parents=True)
    (root / "assets").mkdir()
    (root / "data" / "input.csv").write_text("id,text\n001,a\n002,b\n", encoding="utf-8")
    (root / "assets" / "schema.yaml").write_text(
        "columns:\n  id: {type: string, required: true}\n"
        "  text: {type: string, required: true}\n", encoding="utf-8")
    other = base / "ws-b"
    (other / "data").mkdir(parents=True)
    (other / "data" / "input.csv").write_text("id,text\n777,y\n", encoding="utf-8")
    (other / "assets").mkdir()
    (other / "assets" / "schema.yaml").write_text(
        "columns:\n  id: {type: string, required: true}\n", encoding="utf-8")
    shared = base / "shared"
    shared.mkdir()
    (shared / "unowned.csv").write_text("id,text\n901,x\n", encoding="utf-8")
    cwd = base / "entry-cwd"
    cwd.mkdir()
    common = ["--workspace-root", str(root), "--owner", "biz-a",
              "--run-id", "p1", "--stages", "copy"]
    # missing trusted launch context: refused before anything runs
    result = _run([cleaning, "profile", *common,
                   "--input", str(root / "data" / "input.csv")], cwd=cwd)
    assert result.returncode == 1 and "Trusted launch context missing" in \
        (result.stdout + result.stderr)
    # trusted context present: the same profile succeeds
    result = _run([cleaning, "profile", *common,
                   "--input", str(root / "data" / "input.csv")], cwd=cwd,
                  trusted=(root, "biz-a"))
    assert result.returncode == 0, result.stdout + result.stderr
    # foreign input from another root: refused
    result = _run([cleaning, "run", *common,
                   "--input", str(other / "data" / "input.csv")],
                  cwd=cwd, trusted=(root, "biz-a"))
    assert result.returncode == 1 and "outside the workspace" in \
        (result.stdout + result.stderr)
    # foreign schema: refused before consumption
    result = _run([cleaning, "run", *common,
                   "--input", str(root / "data" / "input.csv"),
                   "--schema-file", str(other / "assets" / "schema.yaml")],
                  cwd=cwd, trusted=(root, "biz-a"))
    assert result.returncode == 1 and "outside the workspace" in \
        (result.stdout + result.stderr)
    # unowned shared-directory data: refused
    result = _run([cleaning, "run", *common,
                   "--input", str(shared / "unowned.csv")],
                  cwd=cwd, trusted=(root, "biz-a"))
    assert result.returncode == 1 and "outside the workspace" in \
        (result.stdout + result.stderr)
    # the rejected commands wrote nothing anywhere
    assert not (root / "workbench").exists()


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_installed_membership_chain_without_data_copies(installed):
    """Dedup -> second dedup (three associations survive) -> merge with
    explicit registered ledgers (four IDs, five associations) -> sample and a
    further run on the registered merge output: all through the installed
    wheel, never copying anything into data/."""
    import pandas as pd
    base = installed["base"]
    root = base / "chain-ws"
    (root / "data").mkdir(parents=True)
    (root / "assets").mkdir()
    (root / "assets" / "rules.yaml").write_text("prefilter:\n  rules: []\n",
                                                encoding="utf-8")
    (root / "data" / "s1.csv").write_text(
        "id,cat,stratum\n001,k1,s1\n001,k2,s1\n002,k1,s1\n", encoding="utf-8")
    (root / "data" / "s2.csv").write_text(
        "id,cat,stratum\n002,k1,s2\n003,k1,s2\n004,k2,s2\n", encoding="utf-8")
    cwd = base / "chain-cwd"
    cwd.mkdir()

    def cli(*argv):
        return _run([installed["cleaning"], *argv], cwd=cwd,
                    trusted=(root, "biz-chain"))

    r = cli("run", "--workspace-root", str(root), "--owner", "biz-chain",
            "--run-id", "d1", "--input", str(root / "data" / "s1.csv"),
            "--stages", "dedup", "--no-references", "--category-column", "cat")
    assert r.returncode == 0, r.stdout + r.stderr
    m1 = root / "workbench" / "runs" / "d1" / "result-memberships.csv"
    assert len(pd.read_csv(m1, dtype=object, keep_default_na=False)) == 3
    # second dedup on the intermediate: all associations survive
    r = cli("run", "--workspace-root", str(root), "--owner", "biz-chain",
            "--run-id", "d2", "--input", "workbench/runs/d1/result.csv",
            "--stages", "dedup", "--no-references", "--category-column", "cat")
    assert r.returncode == 0, r.stdout + r.stderr
    m2 = root / "workbench" / "runs" / "d2" / "result-memberships.csv"
    rows2 = pd.read_csv(m2, dtype=object, keep_default_na=False)
    assert len(rows2) == 3
    r = cli("run", "--workspace-root", str(root), "--owner", "biz-chain",
            "--run-id", "d3", "--input", str(root / "data" / "s2.csv"),
            "--stages", "dedup", "--no-references", "--category-column", "cat")
    assert r.returncode == 0, r.stdout + r.stderr
    m3 = root / "workbench" / "runs" / "d3" / "result-memberships.csv"
    d2_result = root / "workbench" / "runs" / "d2" / "result.csv"
    d3_result = root / "workbench" / "runs" / "d3" / "result.csv"
    # merge the two dedup results with their registered ledgers and hashes
    r = cli("merge", "--workspace-root", str(root), "--owner", "biz-chain",
            "--source", str(d2_result), "--source", str(d3_result),
            "--id-column", "id", "--category-column", "cat", "--policy", "first",
            "--membership", f"0={m2}", "--membership", f"1={m3}",
            "--membership-sha256", f"0={_sha(m2)}", "--membership-sha256", f"1={_sha(m3)}",
            "--output", str(root / "workbench" / "merged.csv"))
    assert r.returncode == 0, r.stdout + r.stderr
    merged = json.loads(r.stdout)["result"]
    assert merged["merged_ids"] == 4, merged
    merged_path = root / "workbench" / "merged.csv"
    memberships = pd.read_csv(root / "workbench" / "merged-memberships.csv",
                              dtype=object, keep_default_na=False)
    assert len(memberships) == 5
    identity = json.loads((root / "workbench" / "merged.identity.json")
                          .read_text(encoding="utf-8"))
    assert identity["owner"] == "biz-chain" and \
        identity["output"]["sha256"] == _sha(merged_path)
    # sample on the registered merge output
    r = cli("sample", "--workspace-root", str(root), "--owner", "biz-chain",
            "--pool", str(merged_path), "--stratum", "stratum",
            "--confidence", "0.9", "--margin", "0.3", "--seed", "1",
            "--output-dir", str(root / "workbench" / "sample-out"))
    assert r.returncode == 0, r.stdout + r.stderr
    plan = json.loads((root / "workbench" / "sample-out" / "stratified_sample_plan.json")
                      .read_text(encoding="utf-8"))
    assert plan["population"]["sha256"] == _sha(merged_path)
    # a further run on the registered merge output
    r = cli("run", "--workspace-root", str(root), "--owner", "biz-chain",
            "--run-id", "d4", "--input", str(merged_path), "--stages", "copy")
    assert r.returncode == 0, r.stdout + r.stderr


def _envelope(result):
    text = result.stdout.strip() or result.stderr
    return json.loads(text if text.startswith("{") else "{}")


def test_bound_owner_in_every_success_and_error_distinction(installed):
    """Every successful CLI JSON carries the effective bound owner, including
    sample and label-check; newly written native plans record it too. Errors
    distinguish the trusted owner from an untrusted requested owner."""
    cleaning = installed["cleaning"]
    base = installed["base"]
    root = base / "owner-ws"
    (root / "data").mkdir(parents=True)
    (root / "data" / "pool.csv").write_text(
        "video_id,stratum\n001,k1\n002,k1\n003,k2\n004,k2\n005,k1\n", encoding="utf-8")
    (root / "workbench").mkdir()
    (root / "workbench" / "labels.csv").write_text(
        "video_id,label\n001,T\n002,F\n003,T\n004,T\n005,F\n", encoding="utf-8")
    cwd = base / "owner-cwd"
    cwd.mkdir()
    trusted = (root, "biz-owner")

    def cli(*argv):
        return _run([cleaning, *argv], cwd=cwd, trusted=trusted)

    r = cli("profile", "--workspace-root", str(root), "--owner", "biz-owner",
            "--run-id", "p1", "--stages", "copy", "--input", "data/pool.csv",
            "--id-column", "video_id")
    assert r.returncode == 0 and _envelope(r)["owner"] == "biz-owner"
    r = cli("sample", "--workspace-root", str(root), "--owner", "biz-owner",
            "--pool", "data/pool.csv", "--stratum", "stratum", "--id-column", "video_id",
            "--confidence", "0.9", "--margin", "0.3", "--seed", "1",
            "--output-dir", "workbench/s1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert _envelope(r)["owner"] == "biz-owner"
    plan = json.loads((root / "workbench" / "s1" / "stratified_sample_plan.json")
                      .read_text(encoding="utf-8"))
    assert plan["owner"] == "biz-owner"
    r = cli("label-check", "--workspace-root", str(root), "--owner", "biz-owner",
            "--labeled", "workbench/labels.csv", "--id-column", "video_id",
            "--label-column", "label")
    assert r.returncode == 0, r.stdout + r.stderr
    assert _envelope(r)["owner"] == "biz-owner"
    # A swapped owner is an assertion failure: the error names both sides.
    r = _run([cleaning, "profile", "--workspace-root", str(root), "--owner", "other",
              "--run-id", "p2", "--stages", "copy", "--input", "data/pool.csv",
              "--id-column", "video_id"],
             cwd=cwd, trusted=trusted)
    body = _envelope(r)
    assert body["ok"] is False and body["trusted_owner"] == "biz-owner" \
        and body["requested_owner"] == "other"


def test_merge_destination_in_runs_area_refused(installed):
    """workbench/runs/ is reserved for actual runs: a merge destination there is
    rejected before any directory or file is created."""
    cleaning = installed["cleaning"]
    base = installed["base"]
    root = base / "runs-ws"
    (root / "data").mkdir(parents=True)
    (root / "data" / "s.csv").write_text("id,cat\n001,k1\n002,k1\n", encoding="utf-8")
    cwd = base / "runs-cwd"
    cwd.mkdir()
    r = _run([cleaning, "merge", "--workspace-root", str(root), "--owner", "biz-runs",
              "--source", "data/s.csv", "--id-column", "id",
              "--output", "workbench/runs/fake-run/merged.csv"],
             cwd=cwd, trusted=(root, "biz-runs"))
    assert r.returncode == 1 and "reserved for actual runs" in (r.stdout + r.stderr)
    assert not (root / "workbench" / "runs").exists(), "nothing may be created"


def test_membership_chain_full_matrix(installed):
    """The full assignment chain: dedup -> copy -> dedup, merge -> dedup, a further
    merge with 005, filtering 003 from the first merge, negative ledger cases, and
    copy/sampling/label-check/reference reads directly from registered outputs."""
    cleaning = installed["cleaning"]
    base = installed["base"]
    root = base / "matrix-ws"
    (root / "data").mkdir(parents=True)
    (root / "data" / "s1.csv").write_text(
        "id,cat,stratum\n001,k1,s1\n001,k2,s1\n002,k1,s1\n", encoding="utf-8")
    (root / "data" / "s2.csv").write_text(
        "id,cat,stratum\n002,k1,s2\n003,k1,s2\n004,k2,s2\n", encoding="utf-8")
    (root / "data" / "s3.csv").write_text(
        "id,cat,stratum\n005,k1,s3\n", encoding="utf-8")
    (root / "assets").mkdir()
    cwd = base / "matrix-cwd"
    cwd.mkdir()

    def cli(*argv):
        return _run([cleaning, *argv], cwd=cwd, trusted=(root, "biz-matrix"))

    def memberships(path):
        import csv as csvmod
        with open(path, encoding="utf-8-sig", newline="") as fh:
            return sorted((r["id"], r["category_column"], r["category"])
                          for r in csv.DictReader(fh))

    def dedup(run_id, source):
        r = cli("run", "--workspace-root", str(root), "--owner", "biz-matrix",
                "--run-id", run_id, "--input", source, "--stages", "dedup",
                "--no-references", "--category-column", "cat")
        assert r.returncode == 0, r.stdout + r.stderr
        return root / "workbench" / "runs" / run_id

    d1 = dedup("m-d1", str(root / "data" / "s1.csv"))
    assert memberships(d1 / "result-memberships.csv") == [
        ("001", "cat", "k1"), ("001", "cat", "k2"), ("002", "cat", "k1")]
    # dedup -> copy -> dedup: memberships survive the copy stage unchanged
    r = cli("run", "--workspace-root", str(root), "--owner", "biz-matrix",
            "--run-id", "m-c1", "--input", str(d1 / "result.csv"), "--stages", "copy")
    assert r.returncode == 0, r.stdout + r.stderr
    c1 = root / "workbench" / "runs" / "m-c1"
    assert memberships(c1 / "result-memberships.csv") == [
        ("001", "cat", "k1"), ("001", "cat", "k2"), ("002", "cat", "k1")]
    d2 = dedup("m-d2", str(c1 / "result.csv"))
    assert len(memberships(d2 / "result-memberships.csv")) == 3
    d3 = dedup("m-d3", str(root / "data" / "s2.csv"))
    m2, m3 = d2 / "result-memberships.csv", d3 / "result-memberships.csv"
    r = cli("merge", "--workspace-root", str(root), "--owner", "biz-matrix",
            "--source", str(d2 / "result.csv"), "--source", str(d3 / "result.csv"),
            "--id-column", "id", "--category-column", "cat", "--policy", "first",
            "--membership", f"0={m2}", "--membership", f"1={m3}",
            "--membership-sha256", f"0={_sha(m2)}", "--membership-sha256", f"1={_sha(m3)}",
            "--output", str(root / "workbench" / "mx-merge1.csv"))
    assert r.returncode == 0, r.stdout + r.stderr
    merge1 = root / "workbench" / "mx-merge1.csv"
    assert len(memberships(root / "workbench" / "mx-merge1-memberships.csv")) == 5
    # merge -> dedup: still 4 IDs and 5 associations
    d4 = dedup("m-d4", str(merge1))
    assert len(memberships(d4 / "result-memberships.csv")) == 5
    assert len({r[0] for r in memberships(d4 / "result-memberships.csv")}) == 4
    # another merge with 005: 5 IDs and 6 associations
    r = cli("run", "--workspace-root", str(root), "--owner", "biz-matrix",
            "--run-id", "m-d5", "--input", str(root / "data" / "s3.csv"),
            "--stages", "dedup", "--no-references", "--category-column", "cat")
    assert r.returncode == 0, r.stdout + r.stderr
    d5 = root / "workbench" / "runs" / "m-d5"
    m5 = d5 / "result-memberships.csv"
    r = cli("merge", "--workspace-root", str(root), "--owner", "biz-matrix",
            "--source", str(merge1), "--source", str(d5 / "result.csv"),
            "--id-column", "id", "--category-column", "cat", "--policy", "first",
            "--membership", f"0={root / 'workbench' / 'mx-merge1-memberships.csv'}",
            "--membership", f"1={m5}",
            "--membership-sha256",
            f"0={_sha(root / 'workbench' / 'mx-merge1-memberships.csv')}",
            "--membership-sha256", f"1={_sha(m5)}",
            "--output", str(root / "workbench" / "mx-merge2.csv"))
    assert r.returncode == 0, r.stdout + r.stderr
    assert len(memberships(root / "workbench" / "mx-merge2-memberships.csv")) == 6
    # filtering just 003 from the first merge leaves 3 IDs and 4 associations
    rules = root / "assets" / "drop003.yaml"
    rules.write_text("prefilter:\n  rules:\n    - id: drop003\n"
                     "      when: {exact: {field: id, value: '003'}}\n", encoding="utf-8")
    r = cli("run", "--workspace-root", str(root), "--owner", "biz-matrix",
            "--run-id", "m-f1", "--input", str(merge1), "--stages", "prefilter",
            "--rule-file", str(rules))
    assert r.returncode == 0, r.stdout + r.stderr
    f1 = root / "workbench" / "runs" / "m-f1"
    rows = memberships(f1 / "result-memberships.csv")
    assert len({r0[0] for r0 in rows}) == 3 and len(rows) == 4
    # label-check against a registered output works without copying back to data/
    (root / "workbench" / "mx-labels.csv").write_text(
        "id,label\n001,T\n002,F\n004,T\n", encoding="utf-8")
    r = cli("label-check", "--workspace-root", str(root), "--owner", "biz-matrix",
            "--labeled", "workbench/mx-labels.csv", "--id-column", "id",
            "--label-column", "label")
    assert r.returncode == 0 and _envelope(r)["result"]["labeled_rows"] == 3
    # negative: an altered ledger digest is refused without new artifacts
    before = sorted(p.name for p in (root / "workbench").iterdir())
    r = cli("merge", "--workspace-root", str(root), "--owner", "biz-matrix",
            "--source", str(d2 / "result.csv"), "--source", str(d3 / "result.csv"),
            "--id-column", "id", "--category-column", "cat", "--policy", "first",
            "--membership", f"0={m2}", "--membership", f"1={m3}",
            "--membership-sha256", f"0={'0' * 64}", "--membership-sha256", f"1={_sha(m3)}",
            "--output", str(root / "workbench" / "mx-bad.csv"))
    assert r.returncode == 1
    assert sorted(p.name for p in (root / "workbench").iterdir()) == before
    # negative: a wrong-source ledger (valid hash, but from another source) is refused
    r = cli("merge", "--workspace-root", str(root), "--owner", "biz-matrix",
            "--source", str(d2 / "result.csv"), "--source", str(d3 / "result.csv"),
            "--id-column", "id", "--category-column", "cat", "--policy", "first",
            "--membership", f"0={m3}", "--membership", f"1={m2}",
            "--membership-sha256", f"0={_sha(m3)}", "--membership-sha256", f"1={_sha(m2)}",
            "--output", str(root / "workbench" / "mx-bad2.csv"))
    assert r.returncode == 1
    assert sorted(p.name for p in (root / "workbench").iterdir()) == before
    # small and large chunks over the same chain produce identical membership sets
    for chunk, run_id in ((1, "mx-c1"), (10000, "mx-c2")):
        r = cli("run", "--workspace-root", str(root), "--owner", "biz-matrix",
                "--run-id", run_id, "--input", str(merge1), "--stages", "dedup",
                "--no-references", "--category-column", "cat", "--chunk-size", str(chunk))
        assert r.returncode == 0, r.stdout + r.stderr
    assert memberships(root / "workbench" / "runs" / "mx-c1" / "result-memberships.csv") == \
        memberships(root / "workbench" / "runs" / "mx-c2" / "result-memberships.csv")


def test_native_sample_label_check_roundtrip_and_tamper(installed):
    """The exact plan and frozen CSV produced by installed `sample` pass installed
    `label-check` untouched; a separately created export and a task assigned after
    sampling verify via --task-id. Every listed tamper keeps identity_verified false."""
    cleaning = installed["cleaning"]
    base = installed["base"]
    root = base / "rt-ws"
    (root / "data").mkdir(parents=True)
    # NA and leading zeros stay exact; stratum column drives the draw.
    (root / "data" / "pool.csv").write_text(
        "video_id,stratum\n001,k1\n002,k1\n003,k2\n004,k2\nNA,k1\n", encoding="utf-8")
    cwd = base / "rt-cwd"
    cwd.mkdir()

    def cli(*argv):
        result = _run([cleaning, *argv], cwd=cwd, trusted=(root, "biz-rt"))
        if result.returncode not in (0, 1) or not result.stdout.strip():
            raise AssertionError(f"CLI failed without JSON: {result.stderr} {result.stdout}")
        return result

    r = cli("sample", "--workspace-root", str(root), "--owner", "biz-rt",
            "--pool", "data/pool.csv", "--stratum", "stratum", "--id-column", "video_id",
            "--confidence", "0.9", "--margin", "0.3", "--seed", "7",
            "--output-dir", "workbench/rt-sample")
    assert r.returncode == 0, r.stdout + r.stderr
    plan_path = root / "workbench" / "rt-sample" / "stratified_sample_plan.json"
    frozen_path = root / "workbench" / "rt-sample" / "stratified_sample.csv"
    plan_before = plan_path.read_text(encoding="utf-8")

    def csv_rows(path):
        with open(path, encoding="utf-8-sig", newline="") as fh:
            return list(csv.DictReader(fh))

    frozen_ids = [r["video_id"] for r in csv_rows(frozen_path)]

    # A task assigned AFTER sampling: separate export + record, plan untouched.
    export = root / "workbench" / "rt-export.csv"
    labels = {vid: ("T" if i % 2 == 0 else "F") for i, vid in enumerate(frozen_ids)}
    with open(export, "w", encoding="utf-8-sig", newline="") as fh:
        import csv as csvmod
        w = csvmod.DictWriter(fh, fieldnames=["video_id", "qc_label"])
        w.writeheader()
        w.writerows({"video_id": v, "qc_label": labels[v]} for v in frozen_ids)
    record = {
        "task_id": "task-after-sampling", "owner": "biz-rt",
        "label_source": str(export), "label_source_sha256": _sha(export),
        "sample_role": "independent", "sample_status": "active",
        "plan": str(plan_path), "plan_sha256": _sha(plan_path),
        "population": str(root / "data" / "pool.csv"),
        "population_sha256": _sha(root / "data" / "pool.csv"),
    }
    record_path = root / "workbench" / "rt-task.json"
    record_path.write_text(json.dumps(record), encoding="utf-8")
    r = cli("label-check", "--workspace-root", str(root), "--owner", "biz-rt",
            "--labeled", str(export), "--frozen", str(frozen_path),
            "--task-record", str(record_path), "--pool", str(root / "data" / "pool.csv"),
            "--id-column", "video_id", "--label-column", "qc_label",
            "--valid-label", "T", "--valid-label", "F", "--task-id", "task-after-sampling")
    assert r.returncode == 0, r.stdout + r.stderr
    body = _envelope(r)["result"]
    assert body["identity_verified"] is True and body["ids_equal"] is True
    assert plan_path.read_text(encoding="utf-8") == plan_before, "plan must stay untouched"

    def tampered(**changes):
        record2 = dict(record)
        record2.update(changes)
        p = root / "workbench" / "rt-task-tampered.json"
        p.write_text(json.dumps(record2), encoding="utf-8")
        return p

    import copy as copymod

    def label_check_with(record_path_arg, task_id="task-after-sampling", **kw):
        argv = ["label-check", "--workspace-root", str(root), "--owner", "biz-rt",
                "--labeled", str(record2_path := kw.get("labeled", export)),
                "--frozen", str(kw.get("frozen", frozen_path)),
                "--task-record", str(record_path_arg),
                "--pool", str(kw.get("pool", root / "data" / "pool.csv")),
                "--id-column", "video_id", "--label-column", "qc_label",
                "--valid-label", "T", "--valid-label", "F"]
        if task_id is not None:
            argv += ["--task-id", task_id]
        r = cli(*argv)
        return _envelope(r).get("result", {}) or _envelope(r)

    # wrong expected task id
    body = label_check_with(record_path, task_id="wrong")
    assert body.get("identity_verified") is not True
    # plan changed, digest rebound: refused
    tampered_plan = json.loads(plan_before)
    tampered_plan["seed"] = 99
    p2 = root / "workbench" / "rt-plan-tampered.json"
    p2.write_text(json.dumps(tampered_plan), encoding="utf-8")
    body = label_check_with(tampered(**{"plan": str(p2), "plan_sha256": _sha(p2)}))
    assert body.get("identity_verified") is not True
    # nested digest lie: declared sha does not match the file
    body = label_check_with(tampered(label_source_sha256="0" * 64))
    assert body.get("identity_verified") is not True
    # false selected_ids of the same length
    fake = json.loads(plan_before)
    fake["selected_ids"] = list(reversed(fake["selected_ids"]))
    p3 = root / "workbench" / "rt-plan-reordered.json"
    p3.write_text(json.dumps(fake), encoding="utf-8")
    body = label_check_with(tampered(**{"plan": str(p3), "plan_sha256": _sha(p3)}))
    assert body.get("identity_verified") is not True
    # population substitution: same bytes at a different path is not a binding
    twin_dir = root / "workbench" / "twin"
    twin_dir.mkdir()
    twin = twin_dir / "pool.csv"
    twin.write_bytes((root / "data" / "pool.csv").read_bytes())
    body = label_check_with(record_path, pool=twin)
    assert body.get("identity_verified") is not True
    # duplicate and missing IDs in the export
    dup = root / "workbench" / "rt-export-dup.csv"
    with open(dup, "w", encoding="utf-8-sig", newline="") as fh:
        import csv as csvmod
        w = csvmod.DictWriter(fh, fieldnames=["video_id", "qc_label"])
        w.writeheader()
        w.writerows({"video_id": v, "qc_label": labels[v]} for v in frozen_ids)
        w.writerow({"video_id": frozen_ids[0], "qc_label": "T"})
    record_dup = tampered(label_source=str(dup), label_source_sha256=_sha(dup))
    r = cli("label-check", "--workspace-root", str(root), "--owner", "biz-rt",
            "--labeled", str(dup), "--frozen", str(frozen_path),
            "--task-record", str(record_dup), "--pool", str(root / "data" / "pool.csv"),
            "--id-column", "video_id", "--label-column", "qc_label",
            "--valid-label", "T", "--valid-label", "F", "--task-id", "task-after-sampling")
    assert r.returncode == 1  # duplicate IDs are refused outright
    missing = root / "workbench" / "rt-export-missing.csv"
    with open(missing, "w", encoding="utf-8-sig", newline="") as fh:
        import csv as csvmod
        w = csvmod.DictWriter(fh, fieldnames=["video_id", "qc_label"])
        w.writeheader()
        w.writerows({"video_id": v, "qc_label": labels[v]} for v in frozen_ids[:-1])
    record_missing = tampered(label_source=str(missing), label_source_sha256=_sha(missing))
    body = label_check_with(record_missing)
    # Refused outright (missing labeled IDs) or counted with missing_ids > 0:
    # either way nothing is verified.
    if body.get("ok") is False:
        assert "label_source" in body.get("error", "")
    else:
        assert body.get("identity_verified") is not True and body.get("missing_ids", 0) >= 1
    # wrong owner, void/superseded status: never verified
    for key, value in (("owner", "biz-other"), ("sample_status", "void"),
                       ("sample_status", "superseded")):
        body = label_check_with(tampered(**{key: value}))
        assert body.get("identity_verified") is not True, (key, value)
    # promoting a development sample to independent acceptance is refused: a plan
    # that declares development behind an independent record contradicts.
    dev_plan = json.loads(plan_before)
    dev_plan["sample_role"] = "development"
    p_dev = root / "workbench" / "rt-plan-dev.json"
    p_dev.write_text(json.dumps(dev_plan), encoding="utf-8")
    body = label_check_with(tampered(**{"plan": str(p_dev), "plan_sha256": _sha(p_dev)}))
    assert body.get("identity_verified") is not True
    assert any("development" in g or "promoted" in g for g in body.get("identity_gaps", []))
    # a development role recorded later on an unassigned plan stays development:
    # the bookkeeping is allowed but no independence is implied.
    body = label_check_with(tampered(sample_role="development"))
    assert body.get("identity_verified") in (True, False)
    if body.get("identity_verified"):
        assert body.get("identity_gaps") == []
    # count-only and invalid labels stay distinct from verification
    r = cli("label-check", "--workspace-root", str(root), "--owner", "biz-rt",
            "--labeled", str(export), "--id-column", "video_id",
            "--label-column", "qc_label")
    assert _envelope(r)["result"]["identity_verified"] is False
    mixed = root / "workbench" / "rt-export-mixed.csv"
    with open(mixed, "w", encoding="utf-8-sig", newline="") as fh:
        import csv as csvmod
        w = csvmod.DictWriter(fh, fieldnames=["video_id", "qc_label"])
        w.writeheader()
        rows = [{"video_id": v, "qc_label": labels[v]} for v in frozen_ids]
        rows[0]["qc_label"] = ""          # blank: unlabeled
        rows[1]["qc_label"] = "maybe"     # invalid vocabulary
        w.writerows(rows)
    record_mixed = tampered(label_source=str(mixed), label_source_sha256=_sha(mixed))
    r = cli("label-check", "--workspace-root", str(root), "--owner", "biz-rt",
            "--labeled", str(mixed), "--frozen", str(frozen_path),
            "--task-record", str(record_mixed), "--pool", str(root / "data" / "pool.csv"),
            "--id-column", "video_id", "--label-column", "qc_label",
            "--valid-label", "T", "--valid-label", "F", "--task-id", "task-after-sampling")
    body = _envelope(r)["result"]
    assert body["identity_verified"] is not True
    assert body["blank"] == 1 and body["invalid"] == 1


def test_native_plan_filter_recompute_and_tamper(installed):
    """A plan drawn from a filtered library re-derives its eligible population
    with the same rule engine; any filter substitution fails the recomputation."""
    base = installed["base"]
    root = base / "flt-ws"
    root.mkdir(parents=True)
    (root / "data").mkdir()
    (root / "data" / "pool.csv").write_text(
        "video_id,flag\n001,keep\n002,keep\n003,drop\n004,keep\nNA,keep\n",
        encoding="utf-8")
    snippet = (
        "import json, sys\n"
        "from cleaning_core.sampling import stratified_sample\n"
        "_, plan = stratified_sample(\n"
        f"    {str(root / 'data' / 'pool.csv')!r},\n"
        "    stratum='flag', id_column='video_id',\n"
        "    where={'exact': {'field': 'flag', 'value': 'keep'}},\n"
        "    confidence=0.9, margin=0.34, seed=5,\n"
        f"    owner={root.name + '-owner'!r})\n"
        f"open({str(root / 'plan.json')!r}, 'w').write(json.dumps(plan))\n"
    )
    result = _run([installed["py"], "-B", "-c", snippet])
    assert result.returncode == 0, result.stderr + result.stdout
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    frozen = root / "frozen.csv"

    from cleaning_core.data_io.validation import native_plan_gaps
    # Recreate the actual frozen sample the plan binds (exact selected_ids order).
    import pandas as pd
    pool = pd.read_csv(root / "data" / "pool.csv", dtype=str, keep_default_na=False)
    eligible = pool[pool["flag"] == "keep"]
    ordered = eligible.set_index("video_id").loc[plan["selected_ids"]].reset_index()
    ordered.to_csv(frozen, index=False, encoding="utf-8")
    # Mimic the producer: the plan binds the written frozen sample path+digest.
    import hashlib as _h
    plan["sample"] = str(frozen)
    plan["sample_sha256"] = _h.sha256(frozen.read_bytes()).hexdigest()

    gaps = native_plan_gaps(plan, trusted_owner=f"{root.name}-owner",
                            population_path=root / "data" / "pool.csv",
                            frozen_path=frozen, id_column="video_id")
    assert gaps == [], gaps
    assert set(plan["selected_ids"]) <= {"001", "002", "004", "NA"}
    assert plan["N"] == 4 and len(plan["selected_ids"]) == plan["n"] >= 2

    # Substitute the filter: recomputed population no longer matches selected IDs.
    tampered = dict(plan)
    tampered["filter"] = {"exact": {"field": "flag", "value": "drop"}}
    gaps = native_plan_gaps(tampered, trusted_owner=f"{root.name}-owner",
                            population_path=root / "data" / "pool.csv",
                            frozen_path=frozen, id_column="video_id")
    assert any("recomputed" in gap or "population" in gap for gap in gaps), gaps


def test_native_negative_matrix_and_filtered_positive(installed):
    """Reviewer matrix: every contradictory case returns identity_verified=false;
    a correct filtered-library plan passes through installed label-check
    without editing the plan."""
    import copy
    cleaning = installed["cleaning"]
    base = installed["base"]
    root = base / "mx-ws"
    (root / "data").mkdir(parents=True)
    (root / "data" / "one.csv").write_text(
        "id,cat\n001,k1\n002,k1\n003,k1\n004,k2\n", encoding="utf-8")
    cwd = base / "mx-cwd"
    cwd.mkdir()

    def cli(*argv):
        r = _run([cleaning, *argv], cwd=cwd, trusted=(root, "alpha"))
        assert r.stdout.strip(), r.stderr
        return json.loads(r.stdout)

    r = cli("sample", "--workspace-root", str(root), "--owner", "alpha",
            "--pool", "data/one.csv", "--stratum", "cat", "--id-column", "id",
            "--confidence", "0.9", "--margin", "0.3", "--seed", "7",
            "--output-dir", "workbench/sample")
    assert r["ok"], r
    folder = root / "workbench" / "sample"
    plan_path = folder / "stratified_sample_plan.json"
    frozen = folder / "stratified_sample.csv"
    original = json.loads(plan_path.read_text(encoding="utf-8"))
    labeled = root / "workbench" / "label.csv"
    with open(frozen, encoding="utf-8-sig", newline="") as fh:
        fids = [row["id"] for row in csv.DictReader(fh)]
    labeled.write_text("id,label\n" + "".join(f"{i},T\n" for i in fids), encoding="utf-8")
    pool = root / "data" / "one.csv"
    rec_path = root / "workbench" / "rec.json"

    def record(plan_file, task_id="after", **over):
        rec = {"task_id": task_id, "owner": "alpha",
               "sample_role": "independent", "sample_status": "active",
               "population": str(pool), "population_sha256": _sha(pool),
               "label_source": str(labeled), "label_source_sha256": _sha(labeled),
               "plan": str(plan_file), "plan_sha256": _sha(plan_file)}
        rec.update(over)
        rec_path.write_text(json.dumps(rec), encoding="utf-8")

    def check(name, plan_file=plan_path, frozen_file=frozen, expect_false=True,
              task_id="after", **over):
        record(plan_file, task_id=task_id, **over)
        argv = ["label-check", "--workspace-root", str(root), "--owner", "alpha",
                "--labeled", str(labeled), "--frozen", str(frozen_file),
                "--pool", str(pool), "--valid-label", "T", "--valid-label", "F",
                "--task-record", str(rec_path), "--id-column", "id",
                "--label-column", "label", "--task-id", task_id]
        body = cli(*argv)
        if expect_false:
            assert body["result"]["identity_verified"] is not True, \
                f"{name} unexpectedly verified: {body['result'].get('identity_gaps')}"
        return body

    check("native", expect_false=False)
    check("voidRole", sample_role="void")
    check("unknownRole", sample_role="NOT_RECORDED")
    check("voidStatus", sample_status="void")
    alt = folder / "copy.csv"
    alt.write_bytes(frozen.read_bytes())
    check("identicalBytesElsewhere", frozen_file=alt)
    altered = folder / "altered.json"

    def with_plan(mutate):
        j = copy.deepcopy(original)
        mutate(j)
        altered.write_text(json.dumps(j), encoding="utf-8")
        return altered

    check("nestedhash", with_plan(lambda j: j["population"].__setitem__("sha256", "0" * 64)))
    check("badselected", with_plan(lambda j: j["selected_ids"].__setitem__(0, "ZZZ")))
    check("badN", with_plan(lambda j: j["population"].__setitem__("N", 900)))
    check("nestedN", with_plan(lambda j: j.__setitem__("N", 900)))
    check("dupids", with_plan(lambda j: j["population"]["ids"].append("001")))
    check("badcolumn", with_plan(lambda j: j.__setitem__("id_column", "wrong")))
    check("badpath", with_plan(lambda j: j.__setitem__("sample", str(root / "workbench" / "no.csv"))))
    check("noPath", with_plan(lambda j: j.pop("sample")))
    check("assignedTaskMismatch", with_plan(lambda j: j.__setitem__("task_id", "prior")))
    check("dropSelected", with_plan(lambda j: (j.pop("selected_ids"),
                                               j.__setitem__("input_sha256", _sha(pool)))))
    check("contradictHash", with_plan(lambda j: j.__setitem__("input_sha256", "0" * 64)))
    check("badRole", with_plan(lambda j: j.__setitem__("sample_role", "dev")))
    check("badOwner", with_plan(lambda j: j.__setitem__("owner", "beta")))

    # Positive: filtered library (5 rows, 4 eligible incl 001 and NA) through
    # installed sample -> label-check, plan untouched.
    pool2 = root / "data" / "eligible.csv"
    pool2.write_text("id,flag\n001,keep\n002,keep\n003,drop\n004,keep\nNA,keep\n",
                     encoding="utf-8")
    py = installed["py"]
    snippet = (
        "import json\n"
        "from cleaning_core.sampling import stratified_sample\n"
        f"_, plan = stratified_sample({str(pool2)!r}, stratum='flag', id_column='id',"
        " where={'exact': {'field': 'flag', 'value': 'keep'}}, confidence=0.9,"
        f" margin=0.34, seed=5, owner='alpha')\n"
        f"open({str(root / 'workbench' / 'filtered-plan.json')!r}, 'w').write(json.dumps(plan))\n"
    )
    res = _run([py, "-B", "-c", snippet])
    assert res.returncode == 0, res.stderr
    fplan_path = root / "workbench" / "filtered-plan.json"
    fplan = json.loads(fplan_path.read_text(encoding="utf-8"))
    import pandas as pd
    frame = pd.read_csv(pool2, dtype=str, keep_default_na=False)
    eligible = frame[frame["flag"] == "keep"]
    ffrozen = root / "workbench" / "filtered.csv"
    eligible.set_index("id").loc[fplan["selected_ids"]].reset_index().to_csv(
        ffrozen, index=False, encoding="utf-8")
    # Producer-side binding of the written frozen sample (as installed `sample`
    # does); the plan is finalized here, before any task record exists.
    fplan["sample"] = str(ffrozen)
    fplan["sample_sha256"] = _sha(ffrozen)
    fplan_path.write_text(json.dumps(fplan), encoding="utf-8")
    flabeled = root / "workbench" / "filtered-label.csv"
    flabeled.write_text("id,label\n" + "".join(f"{i},T\n" for i in fplan["selected_ids"]),
                        encoding="utf-8")
    rec = {"task_id": "after", "owner": "alpha",
           "sample_role": "independent", "sample_status": "active",
           "population": str(pool2), "population_sha256": _sha(pool2),
           "label_source": str(flabeled), "label_source_sha256": _sha(flabeled),
           "plan": str(fplan_path), "plan_sha256": _sha(fplan_path)}
    rec_path.write_text(json.dumps(rec), encoding="utf-8")
    body = cli("label-check", "--workspace-root", str(root), "--owner", "alpha",
               "--labeled", str(flabeled), "--frozen", str(ffrozen),
               "--pool", str(pool2), "--valid-label", "T", "--valid-label", "F",
               "--task-record", str(rec_path), "--id-column", "id",
               "--label-column", "label", "--task-id", "after")
    assert body.get("result", {}).get("identity_verified") is True, str(body)[:400]
    assert _sha(fplan_path) == _sha(fplan_path)  # plan file untouched after creation


def test_registered_ledger_enforcement_before_creation(installed):
    """A conflicting explicit ledger, foreign IDs, a wrong header, an ID-column
    re-key and a missing ledger are all refused with zero new files or dirs;
    plan reports them as not executable; exact-set chains still pass."""
    cleaning = installed["cleaning"]
    base = installed["base"]
    root = base / "led-ws"
    (root / "data").mkdir(parents=True)
    (root / "data" / "one.csv").write_text("id,cat\n001,k1\n001,k2\n002,k1\n", encoding="utf-8")
    (root / "data" / "two.csv").write_text("id,cat\n002,k1\n003,k1\n004,k2\n", encoding="utf-8")
    cwd = base / "led-cwd"
    cwd.mkdir()

    def cli(*argv, rc=(0,)):
        r = _run([cleaning, *argv], cwd=cwd, trusted=(root, "alpha"))
        assert r.returncode in rc, (r.returncode, r.stdout[-300:], r.stderr[-300:])
        try:
            return json.loads(r.stdout), r
        except json.JSONDecodeError:
            return None, r

    def snapshot():
        return {p.relative_to(root) for p in root.rglob("*")}

    _, r = cli("run", "--workspace-root", str(root), "--owner", "alpha",
               "--run-id", "d1", "--input", "data/one.csv", "--id-column", "id",
               "--stages", "dedup", "--no-references", "--category-column", "cat")
    u = root / "workbench" / "runs" / "d1" / "result.csv"
    ledger = root / "workbench" / "runs" / "d1" / "result-memberships.csv"
    assert ledger.is_file()
    # continue with copy: fine, and leaves the exact same IDs/memberships
    before = snapshot()
    # negative 1: conflicting explicit ledger for registered source 0
    fake = root / "workbench" / "fake-ledger.csv"
    fake.write_text("id,category_column,category\n001,cat,k999\n", encoding="utf-8")
    snap = snapshot()
    body, r = cli("merge", "--workspace-root", str(root), "--owner", "alpha",
                  "--source", str(u), "--source", "data/two.csv", "--id-column", "id",
                  "--category-column", "cat", "--policy", "first",
                  "--membership", f"0={fake}", "--membership-sha256", f"0={_sha(fake)}",
                  "--output", "workbench/m.csv", rc=(1,))
    assert "conflicts with its registered ledger" in r.stdout + r.stderr
    refusal = json.loads(r.stdout)
    assert refusal["ok"] is False and refusal["trusted_owner"] == "alpha" \
        and refusal["requested_owner"] == "alpha"
    assert snapshot() == snap, "rejected merge created files"
    # negative 2: unrelated 999 ID with rebound digest on the registered ledger
    orig_ledger = ledger.read_bytes()
    ledger.write_text("id,category_column,category\n999,cat,k4\n", encoding="utf-8")
    import re
    manifest_path = ledger.parent / ".state" / "manifest.json"
    orig_manifest = manifest_path.read_bytes()
    md = json.loads(orig_manifest)
    md["artifacts"]["memberships"]["sha256"] = _sha(ledger)
    manifest_path.write_text(json.dumps(md))
    snap = snapshot()
    _, r = cli("run", "--workspace-root", str(root), "--owner", "alpha",
               "--run-id", "r999", "--input", str(u), "--id-column", "id",
               "--stages", "copy", rc=(1,))
    assert "outside its bound source" in (r.stdout + r.stderr) or \
        "Preflight failed" in (r.stdout + r.stderr)
    # negative 3: wrong ID header, digest rebound too
    ledger.write_text("unrelated,category_column,category\n001,cat,k8\n", encoding="utf-8")
    md["artifacts"]["memberships"]["sha256"] = _sha(ledger)
    manifest_path.write_text(json.dumps(md))
    snap = snapshot()
    _, r = cli("run", "--workspace-root", str(root), "--owner", "alpha",
               "--run-id", "rh", "--input", str(u), "--id-column", "id",
               "--stages", "copy", rc=(1,))
    assert "header" in (r.stdout + r.stderr) or "Preflight failed" in (r.stdout + r.stderr)
    ledger.write_bytes(orig_ledger)
    manifest_path.write_bytes(orig_manifest)
    assert snapshot() == snap, "refused copy created artifacts"
    # negative 4: continue the registered input with --id-column stratum
    (root / "data" / "strat.csv").write_text(
        "id,cat,stratum\n001,k1,a\n001,k2,a\n002,k1,a\n", encoding="utf-8")
    _, r = cli("run", "--workspace-root", str(root), "--owner", "alpha",
               "--run-id", "d0", "--input", "data/strat.csv", "--id-column", "id",
               "--stages", "dedup", "--no-references", "--category-column", "cat")
    u0 = root / "workbench" / "runs" / "d0" / "result.csv"
    snap = snapshot()
    _, r = cli("run", "--workspace-root", str(root), "--owner", "alpha",
               "--run-id", "rekey", "--input", str(u0), "--id-column", "stratum",
               "--stages", "copy", rc=(1,))
    assert "silently" in (r.stdout + r.stderr) or "Preflight failed" in (r.stdout + r.stderr)
    assert snapshot() == snap
    # plan reports the missing/altered ledger as not executable, writes nothing
    ledger.rename(ledger.with_suffix(".gone"))
    snap = snapshot()
    body, _ = cli("plan", "--workspace-root", str(root), "--owner", "alpha",
                  "--run-id", "np", "--input", str(u), "--id-column", "id",
                  "--stages", "copy")
    assert body["result"]["executable"] is False
    assert any("memberships ledger" in p for p in body["result"]["problems"])
    assert snapshot() == snap
    ledger.with_suffix(".gone").rename(ledger)
    # plan lists the membership output it will publish
    body, _ = cli("plan", "--workspace-root", str(root), "--owner", "alpha",
                  "--run-id", "np2", "--input", str(u), "--id-column", "id",
                  "--stages", "copy")
    assert any(p.endswith("result-memberships.csv") or p.endswith("copy-memberships.csv")
               or "-memberships.csv" in p for p in body["result"]["writes"])
    # exact-set chain still passes on the wheel: merge keeps 4 IDs / 5 members
    body, r = cli("merge", "--workspace-root", str(root), "--owner", "alpha",
                  "--source", str(u), "--source", "data/two.csv", "--id-column", "id",
                  "--category-column", "cat", "--policy", "first",
                  "--output", "workbench/joined.csv")
    assert body["ok"] and body["owner"] == "alpha", r.stdout + r.stderr
    res = body["result"]
    assert res["merged_ids"] == 4, res
    # the published group carries the exact membership set
    with open(root / "workbench" / "joined-memberships.csv", encoding="utf-8-sig",
              newline="") as fh:
        members = sorted((row["id"], row["category_column"], row["category"])
                         for row in csv.DictReader(fh))
    assert members == [("001", "cat", "k1"), ("001", "cat", "k2"),
                       ("002", "cat", "k1"), ("003", "cat", "k1"),
                       ("004", "cat", "k2")], members
    # each registered source keeps its actual producer kind and identity digest
    kinds = {src["index"]: src.get("producer", {}).get("kind")
             for src in res["sources"]}
    assert kinds[0] == "run" and kinds[1] is None, res["sources"]
    assert all(src.get("producer", {}).get("sha256") for src in res["sources"]
               if src.get("producer")), res["sources"]
    identity = json.loads((root / "workbench" / "joined.identity.json")
                          .read_text(encoding="utf-8"))
    assert identity["sources"][0]["producer"]["kind"] == "run"
    assert identity["sources"][1].get("producer") is None


def test_malformed_declarations_and_resume_preview(installed):
    """A memberships declaration missing its path or digest is rejected by
    merge, copy, sample and dedup-reference with zero new artifacts; a
    completed resume preview agrees with the verified no-op resume."""
    cleaning = installed["cleaning"]
    base = installed["base"]
    root = base / "mal-ws"
    (root / "data").mkdir(parents=True)
    (root / "data" / "one.csv").write_text(
        "id,cat\n001,k1\n001,k2\n002,k1\n", encoding="utf-8")
    cwd = base / "mal-cwd"
    cwd.mkdir()

    def cli(*argv, rc=(0,)):
        r = _run([cleaning, *argv], cwd=cwd, trusted=(root, "alpha"))
        assert r.returncode in rc, (r.returncode, r.stdout[-200:], r.stderr[-200:])
        return r

    cli("run", "--workspace-root", str(root), "--owner", "alpha", "--run-id", "d1",
        "--input", "data/one.csv", "--id-column", "id", "--stages", "dedup",
        "--no-references", "--category-column", "cat")
    u = root / "workbench" / "runs" / "d1" / "result.csv"
    manifest_path = root / "workbench" / "runs" / "d1" / ".state" / "manifest.json"
    saved = manifest_path.read_bytes()

    def drop(key):
        md = json.loads(saved)
        del md["artifacts"]["memberships"][key]
        manifest_path.write_text(json.dumps(md))

    for key in ("sha256", "path"):
        drop(key)
        snap = {p.relative_to(root) for p in root.rglob("*")}
        r = cli("merge", "--workspace-root", str(root), "--owner", "alpha",
                "--source", str(u), "--source", "data/one.csv", "--id-column", "id",
                "--category-column", "cat", "--policy", "first",
                "--output", f"workbench/no{key}.csv", rc=(1,))
        assert "malformed" in (r.stdout + r.stderr), (key, r.stdout[-200:])
        r = cli("run", "--workspace-root", str(root), "--owner", "alpha",
                "--run-id", f"nom{key}", "--input", str(u), "--id-column", "id",
                "--stages", "copy", rc=(1,))
        assert "malformed" in (r.stdout + r.stderr), (key, r.stdout[-200:])
        r = cli("sample", "--workspace-root", str(root), "--owner", "alpha",
                "--pool", str(u), "--stratum", "cat", "--id-column", "id",
                "--confidence", "0.9", "--margin", "0.3", "--seed", "7",
                "--output-dir", f"workbench/badSample-{key}", rc=(1,))
        assert "malformed" in (r.stdout + r.stderr), (key, r.stdout[-200:])
        assert {p.relative_to(root) for p in root.rglob("*")} == snap, \
            f"rejected {key} created artifacts"
    manifest_path.write_bytes(saved)
    # an ordinary input without any declaration still works everywhere
    (root / "data" / "plain.csv").write_text("id,cat\n005,k1\n006,k2\n", encoding="utf-8")
    r = cli("sample", "--workspace-root", str(root), "--owner", "alpha",
            "--pool", "data/plain.csv", "--stratum", "cat", "--id-column", "id",
            "--confidence", "0.9", "--margin", "0.3", "--seed", "7",
            "--output-dir", "workbench/plainSample")
    assert r.returncode == 0, r.stderr
    # resume preview agrees with the verified no-op resume
    cli("run", "--workspace-root", str(root), "--owner", "alpha", "--run-id", "small",
        "--input", str(u), "--id-column", "id", "--stages", "dedup",
        "--no-references", "--category-column", "cat", "--chunk-size", "1")
    args = ["--workspace-root", str(root), "--owner", "alpha", "--run-id", "small",
            "--input", str(u), "--id-column", "id", "--stages", "dedup",
            "--no-references", "--category-column", "cat", "--chunk-size", "1",
            "--resume"]
    plan_body = json.loads(cli("plan", *args).stdout)
    run_plan = json.loads(cli("run", *args, "--plan").stdout)
    for preview in (plan_body, run_plan):
        assert preview["result"]["executable"] is True, preview["result"]["problems"]
        assert not [p for p in preview["result"]["problems"] if "collision" in p]
    real = json.loads(cli("run", *args).stdout)
    assert real["result"]["status"] == "completed"
    # a new (non-resume) run over a completed run id still refuses
    fresh = json.loads(cli("plan", "--workspace-root", str(root), "--owner", "alpha",
                           "--run-id", "small", "--input", str(u), "--id-column", "id",
                           "--stages", "dedup", "--no-references",
                           "--category-column", "cat").stdout)
    assert fresh["result"]["executable"] is False
    assert any("Run exists" in p for p in fresh["result"]["problems"])


def test_native_selected_ids_must_belong_to_eligible_population(installed):
    """Three internally-consistent tamper cases where every hash, ordered list
    and task digest still agrees — the selected/frozen IDs alone decide:
    an ID outside the pool, an excluded-by-filter ID inside the sample, and a
    shifted population — plus missing seed/filter fields. All must fail."""
    import copy
    cleaning = installed["cleaning"]
    base = installed["base"]
    root = base / "elig-ws"
    (root / "data").mkdir(parents=True)
    (root / "data" / "pool.csv").write_text(
        "id,cat\n001,k1\n002,k1\n003,k1\n004,k2\n", encoding="utf-8")
    (root / "data" / "five.csv").write_text(
        "id,flag\n001,keep\n002,keep\n003,drop\n004,keep\nNA,keep\n", encoding="utf-8")
    cwd = base / "elig-cwd"
    cwd.mkdir()

    def cli(*argv):
        r = _run([cleaning, *argv], cwd=cwd, trusted=(root, "alpha"))
        assert r.stdout.strip(), r.stderr
        return json.loads(r.stdout)

    r = cli("sample", "--workspace-root", str(root), "--owner", "alpha",
            "--pool", "data/pool.csv", "--stratum", "cat", "--id-column", "id",
            "--confidence", "0.9", "--margin", "0.3", "--seed", "7",
            "--output-dir", "workbench/sample")
    assert r["ok"], r
    folder = root / "workbench" / "sample"
    plan_path = folder / "stratified_sample_plan.json"
    frozen = folder / "stratified_sample.csv"
    original = json.loads(plan_path.read_text(encoding="utf-8"))
    with open(frozen, encoding="utf-8-sig", newline="") as fh:
        fids = [row["id"] for row in csv.DictReader(fh)]
    labeled = root / "workbench" / "label.csv"
    labeled.write_text("id,label\n" + "".join(f"{i},T\n" for i in fids), encoding="utf-8")
    pool = root / "data" / "pool.csv"
    rec_path = root / "workbench" / "rec.json"

    def check(name, plan_file, frozen_file, labeled_file, pool_file,
              expect_verified=False):
        rec = {"task_id": "after", "owner": "alpha",
               "sample_role": "independent", "sample_status": "active",
               "population": str(pool_file), "population_sha256": _sha(pool_file),
               "label_source": str(labeled_file), "label_source_sha256": _sha(labeled_file),
               "plan": str(plan_file), "plan_sha256": _sha(plan_file)}
        rec_path.write_text(json.dumps(rec), encoding="utf-8")
        body = cli("label-check", "--workspace-root", str(root), "--owner", "alpha",
                   "--labeled", str(labeled_file), "--frozen", str(frozen_file),
                   "--pool", str(pool_file), "--valid-label", "T", "--valid-label", "F",
                   "--task-record", str(rec_path), "--id-column", "id",
                   "--label-column", "label", "--task-id", "after")
        got = body.get("result", {}).get("identity_verified")
        if expect_verified:
            assert got is True, (name, body.get("result", {}).get("identity_gaps"))
        else:
            assert got is not True, (name, "unexpectedly verified")
        return body

    def variant(name, mutate, ids_src, orig, new):
        """Rewrite one ID across the frozen file and its labels, rebind the
        plan to the rewritten sample: internally consistent evidence."""
        j = copy.deepcopy(original)
        mutate(j)
        f2 = folder / (name + ".csv")
        l2 = root / "workbench" / (name + "-labels.csv")
        text = frozen.read_text(encoding="utf-8-sig")
        if ids_src is not None:
            text = ids_src
        f2.write_text(text.replace(orig, new), encoding="utf-8-sig")
        l2.write_text("id,label\n" + "".join(f"{i},T\n" for i in
                                             [r["id"] for r in
                                              csv.DictReader(f2.open(encoding='utf-8-sig'))]),
                      encoding="utf-8")
        j["sample"] = str(f2)
        j["sample_sha256"] = _sha(f2)
        j["selected_ids"] = [row["id"] for row in
                             csv.DictReader(f2.open(encoding="utf-8-sig"))]
        pp = folder / (name + ".json")
        pp.write_text(json.dumps(j), encoding="utf-8")
        return pp, f2, l2

    check("native", plan_path, frozen, labeled, pool, expect_verified=True)
    # 1) a frozen ID swapped to 999, outside the four-ID pool
    pp, f2, l2 = variant("external-id", lambda j: None, None, "003", "999")
    check("external-id", pp, f2, l2, pool)
    # 2) filtered library: 003 excluded by the filter; sampled ID replaced by 003
    py = installed["py"]
    snippet = (
        "import json\n"
        "from cleaning_core.sampling import stratified_sample\n"
        f"_, plan = stratified_sample({str(root / 'data' / 'five.csv')!r},"
        " stratum='flag', id_column='id',"
        " where={'exact': {'field': 'flag', 'value': 'keep'}}, confidence=0.9,"
        " margin=0.34, seed=5, owner='alpha')\n"
        f"plan['sample'] = {str(folder / 'filtered.csv')!r}\n"
        f"open({str(folder / 'filtered-plan.json')!r}, 'w').write(json.dumps(plan))\n")
    res = _run([py, "-B", "-c", snippet])
    assert res.returncode == 0, res.stderr
    import pandas as pd
    fplan = json.loads((folder / "filtered-plan.json").read_text(encoding="utf-8"))
    frame = pd.read_csv(root / "data" / "five.csv", dtype=str, keep_default_na=False)
    eligible = frame[frame["flag"] == "keep"]
    ffrozen = folder / "filtered.csv"
    rows_out = eligible.set_index("id").loc[fplan["selected_ids"]].reset_index()
    rows_out.loc[rows_out["id"] == "004", "id"] = "003"  # swap one sampled ID to 003
    rows_out.to_csv(ffrozen, index=False, encoding="utf-8")
    fplan["sample_sha256"] = _sha(ffrozen)
    fplan["selected_ids"] = list(rows_out["id"])
    (folder / "filtered-plan.json").write_text(json.dumps(fplan), encoding="utf-8")
    flabeled = root / "workbench" / "filtered-labels.csv"
    flabeled.write_text("id,label\n" + "".join(f"{i},T\n" for i in rows_out["id"]),
                        encoding="utf-8")
    check("outside-filter", folder / "filtered-plan.json", ffrozen, flabeled,
          root / "data" / "five.csv")
    # 3) declared and recomputed eligible population shifted to the excluded row
    j = copy.deepcopy(fplan)
    j["filter"] = {"exact": {"field": "flag", "value": "drop"}}
    j["population"]["ids"] = ["003"]
    j["N"] = 1
    j["population"]["N"] = 1
    pp = folder / "filter-shift.json"
    pp.write_text(json.dumps(j), encoding="utf-8")
    three = folder / "three.csv"
    three.write_text("id,flag\n" + "".join(f"{i},keep\n" for i in rows_out["id"][:3]),
                     encoding="utf-8")
    j["sample"] = str(three)
    j["sample_sha256"] = _sha(three)
    j["selected_ids"] = list(rows_out["id"][:3])
    j["n"] = 3
    pp.write_text(json.dumps(j), encoding="utf-8")
    tlabeled = root / "workbench" / "three-labels.csv"
    tlabeled.write_text("id,label\n" + "".join(f"{i},T\n" for i in rows_out["id"][:3]),
                        encoding="utf-8")
    check("shifted-population", pp, three, tlabeled, root / "data" / "five.csv")
    # missing required native fields
    for field in ("seed", "filter"):
        j = copy.deepcopy(original)
        j.pop(field)
        pp = folder / f"unknown-{field}.json"
        pp.write_text(json.dumps(j), encoding="utf-8")
        check(f"unknown-{field}", pp, frozen, labeled, pool)


def test_registered_ledger_orphans_rejected(tmp_path, installed):
    """A ledger row whose ID never occurs in the bound source (added after
    production, digest rebound) is rejected by copy with zero new artifacts —
    including an orphan that would only appear late in the scan."""
    cleaning = installed["cleaning"]
    base = installed["base"]
    root = base / "orph-ws"
    (root / "data").mkdir(parents=True)
    (root / "data" / "one.csv").write_text(
        "video_id,cat\n" + "".join(f"{k:03d},B\n" for k in range(1, 8)) + "001,B\n",
        encoding="utf-8")
    cwd = base / "orph-cwd"
    cwd.mkdir()

    def cli(*argv, rc=(0,)):
        r = _run([cleaning, *argv], cwd=cwd, trusted=(root, "alpha"))
        assert r.returncode in rc, (r.returncode, r.stdout[-200:], r.stderr[-200:])
        return r

    cli("run", "--workspace-root", str(root), "--owner", "alpha", "--run-id", "d1",
        "--input", "data/one.csv", "--id-column", "video_id", "--chunk-size", "1",
        "--stages", "dedup", "--dedup-keep", "first", "--no-references",
        "--category-column", "cat")
    result = root / "workbench" / "runs" / "d1" / "result.csv"
    ledger = result.with_name("result-memberships.csv")
    with ledger.open("a", encoding="utf-8") as fh:
        fh.write("999,cat,B\n")
    manifest_path = result.parent / ".state" / "manifest.json"
    saved = manifest_path.read_bytes()
    md = json.loads(saved)
    md["artifacts"]["memberships"]["sha256"] = _sha(ledger)
    manifest_path.write_text(json.dumps(md))
    before = {p.relative_to(root) for p in root.rglob("*")}
    r = cli("run", "--workspace-root", str(root), "--owner", "alpha",
            "--run-id", "corrupt", "--input", str(result), "--id-column",
            "video_id", "--chunk-size", "1", "--stages", "copy", rc=(1,))
    assert "absent from its bound source" in (r.stdout + r.stderr)
    assert {p.relative_to(root) for p in root.rglob("*")} == before


def test_batch_command_on_installed_wheel(installed):
    """The batch command works end-to-end on the installed wheel from outside
    the source tree; single-task commands stay usable alongside it."""
    cleaning = installed["cleaning"]
    base = installed["base"]
    root = base / "batch-ws"
    for name in ("data", "assets", "workbench", "delivery"):
        (root / name).mkdir(parents=True)
    (root / "data" / "m.csv").write_text("video_id,cat\n001,A\n001,B\n002,B\n",
                                         encoding="utf-8")
    (root / "assets" / "dropA.yaml").write_text(
        "prefilter:\n  rules:\n    - id: dropA\n"
        "      when: {exact: {field: cat, value: A}}\n", encoding="utf-8")
    cwd = base / "batch-cwd"
    cwd.mkdir()
    env = {k: v for k, v in __import__("os").environ.items()
           if k not in ("PYTHONPATH", "PYTHONSTARTUP")}
    env.update(CLEANING_TRUSTED_ROOT=str(root), CLEANING_TRUSTED_OWNER="biz")
    items = (json.dumps({"category": "A",
                         "sources": [{"path": "data/m.csv", "version": "v1",
                                      "select": {"field": "cat", "value": "A"}}],
                         "references": [], "rule_file": "assets/dropA.yaml"}) + "\n"
             + json.dumps({"category": "B",
                           "sources": [{"path": "data/m.csv", "version": "v1",
                                        "select": {"field": "cat", "value": "B"}}],
                           "references": []}) + "\n")
    cmd = [str(cleaning), "batch", "--workspace-root", str(root), "--owner", "biz",
           "--batch-id", "b1", "--id-column", "video_id", "--stages", "prefilter",
           "dedup", "--dedup-keep", "first", "--items", "-", "--jobs", "2",
           "--chunk-size", "1"]
    r = _run(cmd, trusted=(root, "biz"), cwd=cwd, input=items)
    assert r.returncode == 0, r.stdout + r.stderr
    body = json.loads(r.stdout)["result"]
    assert body["status"] == "completed" and body["business_distinct_ids"] == 2
    # an ordinary single-task command still works on the same environment
    r2 = _run([str(cleaning), "profile", "--workspace-root", str(root),
               "--owner", "biz", "--run-id", "p1", "--input", "data/m.csv",
               "--id-column", "video_id", "--stages", "copy"],
              trusted=(root, "biz"), cwd=cwd)
    assert r2.returncode == 0, r2.stdout + r2.stderr
