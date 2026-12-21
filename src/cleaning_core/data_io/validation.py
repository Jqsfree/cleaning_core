"""Identity checks, integrity checks and explicit label counting.

Label semantics come from the caller. This module never decides business
pass/fail, customer acceptance or delivery authorization: it binds a labeled
copy to its frozen sample and population, and counts the labels that are there.
"""
from __future__ import annotations

import json
import re
from fractions import Fraction
from pathlib import Path

from cleaning_core.common.hashing import file_hash


def parse_verdict(raw):
    """Split a leading decision token off a label cell. A blank cell is "" and
    stays distinct from invalid vocabulary text; the vocabulary is the
    caller's business, not this module's."""
    value = (raw or "").strip()
    return value.split("|", 1)[0].strip().upper()


def sample_rows(path, id_column, columns):
    """Stream strict CSV rows, retaining exact ID strings and original order."""
    import csv
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames and len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"duplicate header in {path}")
        missing = [c for c in columns if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path} lacks columns {missing}")
        seen = set()
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"row width differs from header in {path}, line {reader.line_num}")
            value = row[id_column]
            if value != value.strip():
                raise ValueError(f"unexpected whitespace in {id_column} in {path}")
            if not value or value in seen:
                raise ValueError(f"duplicate {id_column} or empty ID in {path}: {value!r}")
            seen.add(value)
            yield value, row


def population_ids(path, id_column="id"):
    """Exact ID set of a population file, without type inference."""
    return {key for key, _ in sample_rows(Path(path), id_column, (id_column,))}


def sample_identity_gaps(plan, pool, registered_hash, frozen, *, project, pool_name,
                         id_column="id"):
    """Check a sampling plan against the actual population and frozen sample.

    Never executes anything recorded in historical plans; returns a list of
    human-readable gaps. An empty list means every recorded identity matches.
    """
    gaps = []
    if not registered_hash or not plan.get("input_sha256") or plan["input_sha256"] != registered_hash:
        gaps.append("plan population sha256 differs from the published pool identity or is missing")
    pool = Path(pool)
    if not pool.is_file():
        return gaps + [f"sampling population pool file is missing: {pool}"]
    if registered_hash != file_hash(pool):
        gaps.append("pool file changed since publication")
    frozen = Path(frozen)
    if not plan.get("sample_sha256") or plan["sample_sha256"] != file_hash(frozen):
        gaps.append("frozen sample differs from its plan sha256")
    if not project or not pool_name or plan.get("project") != project or plan.get("pool") != pool_name:
        gaps.append("sampling plan project or pool does not match the registered population")
    samples = population_ids(frozen, id_column)
    if not samples or type(plan.get("n")) is not int or plan["n"] != len(samples):
        gaps.append("plan n differs from the nonempty frozen sample")
    for key in ("sample_rows", "allocated_rows"):
        if key in plan and (type(plan[key]) is not int or plan[key] != len(samples)):
            gaps.append(f"plan {key} differs from frozen row count")
    if any(plan.get(key) not in (None, "") for key in ("filter", "where")):
        gaps.append("filtered population cannot be re-derived from the whole pool")
    else:
        ids = population_ids(pool, id_column)
        if type(plan.get("N")) is not int or plan["N"] != len(ids):
            gaps.append("plan N differs from the registered pool row count")
        if not samples <= ids:
            gaps.append("frozen sample contains IDs outside the sampled population")
    return gaps


def validate_label_counts(labeled_path, frozen_path=None, *, id_column="id",
                          label_column="label", valid_labels=("T", "F"),
                          task_gaps=None):
    """Count labels in a labeled sample and bind it to its frozen sample.

    Returns explicit counts: valid per-label counts, blank (unlabeled), invalid
    vocabulary, and, against a frozen sample, missing and extra IDs. Duplicate
    IDs are refused. ``identity_verified`` separates the raw counts from the
    binding verdict: it is True only when the labeled ID set equals the frozen
    sample's exact ID set AND the caller-supplied ``task_gaps`` is an empty
    list. Count-only use (no frozen sample, no task record) always reports
    ``identity_verified`` False with the raw counts intact: ID string equality
    alone never verifies a task binding. A rate computed from these counts is
    the caller's decision; the counts themselves are the only output.
    """
    valid_labels = [str(v).strip().upper() for v in valid_labels]
    rows = {video_id: (row[label_column] or "").strip().upper().split("|", 1)[0].strip()
            for video_id, row in sample_rows(labeled_path, id_column, (id_column, label_column))}
    stats = {"labeled_rows": len(rows),
             "label_counts": {label: sum(1 for v in rows.values() if v == label)
                              for label in valid_labels}}
    stats["blank"] = sum(1 for v in rows.values() if v == "")
    stats["invalid"] = sum(1 for v in rows.values() if v not in valid_labels + [""])
    stats["unlabeled"] = stats["blank"]
    if frozen_path is not None:
        frozen_ids = population_ids(frozen_path, id_column)
        stats["sample_rows"] = len(frozen_ids)
        stats["missing_ids"] = len(frozen_ids - set(rows))
        stats["unlabeled"] = stats["missing_ids"] + stats["blank"]
        stats["extra_ids"] = len(set(rows) - frozen_ids)
        stats["ids_equal"] = set(rows) == frozen_ids
        # The binding verdict is explicit and separate from the raw counts:
        # ID equality plus a fully verified task record, never one alone.
        if task_gaps is None:
            stats["identity_gaps"] = ["no task record supplied; ID equality alone "
                                      "does not verify the task binding"]
        else:
            stats["identity_gaps"] = list(task_gaps)
        stats["identity_verified"] = stats["ids_equal"] and not stats["identity_gaps"]
        if stats["invalid"] > 0:
            # Incomplete or invalid labeling never counts as a verified
            # identity, even when IDs and the task record line up.
            stats["identity_gaps"].append(
                "incomplete labeling: invalid=%d" % stats["invalid"])
            stats["identity_verified"] = False
    else:
        stats["identity_gaps"] = list(task_gaps or []) or \
            ["no frozen sample or task record supplied; counts are unbound"]
        stats["identity_verified"] = False
    return stats


_VOID_SAMPLE_STATUSES = {"", "unknown", "void", "superseded"}


def is_native_plan(plan):
    """A plan is native when it carries any native sampling marker.

    Detecting by complete markers (population binding, selected_ids or the
    within-stratum ranking rule) prevents a stripped native plan from falling
    back to weaker legacy checks: removing ``selected_ids`` alone keeps the
    plan native, and native required fields are then reported as missing.
    """
    if not isinstance(plan, dict):
        return False
    population = plan.get("population")
    if isinstance(population, dict) and (population.get("path") or population.get("sha256")):
        return True
    return "selected_ids" in plan or "within_stratum" in plan


def native_plan_gaps(plan, *, trusted_owner, population_path, frozen_path, id_column="id"):
    """Verify the native ``sample`` plan shape against the actual evidence files.

    Native plans (``population``/``selected_ids``) record the bound owner, the
    guarded canonical population path and digest, the population ID set, the
    recorded ID column, the guarded sample path and digest, the eligible
    population under the recorded filter (recomputed once with the same rule
    engine that produced the sample) and the chosen IDs in frozen order. The
    supplied ``--frozen`` file must BE the recorded sample path: an
    identical-byte copy elsewhere is a substitution. Exact ID strings
    (``001``, ``NA``) are preserved throughout; duplicates are never hidden by
    a set comparison.
    """
    import os

    gaps = []
    owner = plan.get("owner")
    if not isinstance(owner, str) or not owner.strip():
        gaps.append("native plan records no owner")
    elif trusted_owner is not None and owner != trusted_owner:
        gaps.append(f"native plan owner {owner!r} differs from the trusted launch "
                    f"owner {trusted_owner!r}")
    recorded_column = plan.get("id_column")
    if not isinstance(recorded_column, str) or not recorded_column.strip():
        gaps.append("native plan records no id_column")
    elif recorded_column != id_column:
        gaps.append(f"native plan id_column {recorded_column!r} differs from the "
                    f"supplied id column {id_column!r}")
    population = plan.get("population")
    if not isinstance(population, dict) or not population.get("path")             or not population.get("sha256"):
        return gaps + ["native plan population binding is incomplete"]
    if Path(os.path.realpath(population["path"])) != Path(os.path.realpath(population_path)):
        gaps.append("native plan population path is not the supplied population file")
    elif population["sha256"] != file_hash(population_path):
        gaps.append("native plan population sha256 differs from the actual file")
    ids = population.get("ids")
    if not isinstance(ids, list) or not all(isinstance(x, str) for x in ids):
        return gaps + ["native plan population.ids is missing or not a string list"]
    if len(ids) != len(set(ids)):
        gaps.append("native plan population.ids contains duplicate IDs")
    population_n = population.get("N")
    if type(population_n) is not int:
        gaps.append("native plan population.N is missing or not an integer")
    # The recorded sample binding is either {"path": ..., "sha256": ...} or a
    # path string with the digest in the plan's sample_sha256 field.
    sample = plan.get("sample")
    sample_path = sample.get("path") if isinstance(sample, dict) else                 sample if isinstance(sample, str) and sample.strip() else None
    sample_sha = sample.get("sha256") if isinstance(sample, dict)                 else plan.get("sample_sha256")
    if not sample_path or not isinstance(sample_sha, str) or not sample_sha.strip():
        gaps.append("native plan sample binding (path and digest) is missing")
    else:
        if Path(os.path.realpath(sample_path)) != Path(os.path.realpath(frozen_path)):
            gaps.append("native plan sample path is not the supplied frozen sample; "
                        "an identical-byte copy elsewhere is not a binding")
        if sample_sha != file_hash(frozen_path):
            gaps.append("native plan sample sha256 differs from the supplied frozen sample")
    # The eligible population is computed exactly once for all comparisons.
    rows = [row for _, row in sample_rows(population_path, id_column, (id_column,))]
    eligible = {row[id_column] for row in rows}
    if plan.get("filter"):
        import pandas as pd
        from cleaning_core.pipeline.rules import evaluate_series, validate_rules
        frame = pd.DataFrame([row for _, row in
                              sample_rows(population_path, id_column, (id_column,))],
                             dtype=object)
        try:
            validate_rules(frame.columns, {"rules": [{"id": "filter",
                                                      "when": plan["filter"]}]})
            mask = evaluate_series(frame, plan["filter"]).to_numpy(dtype=bool)
            eligible = {row[id_column] for row, keep in zip(frame.to_dict("records"), mask)
                        if keep}
        except Exception as exc:
            return gaps + [f"recorded filter cannot be recomputed: {exc}"]
    if type(population_n) is int and population_n != len(eligible):
        gaps.append(f"native plan population.N {population_n} differs from the "
                    f"eligible population size {len(eligible)}")
    if set(ids) != eligible:
        gaps.append("native plan population.ids differs from the eligible population")
    plan_n = plan.get("N")
    if type(plan_n) is not int or plan_n != len(eligible):
        gaps.append(f"native plan N differs from the eligible population size "
                    f"({plan_n!r} vs {len(eligible)})")
    # The producer always records the filter key; null means unfiltered.
    if "filter" not in plan:
        gaps.append("native plan filter field is missing (null allowed for an "
                    "unfiltered pool)")
    seed = plan.get("seed")
    if type(seed) is not int:
        gaps.append("native plan seed is missing or not an integer")
    selected = plan.get("selected_ids")
    if not isinstance(selected, list) or not all(isinstance(x, str) for x in selected):
        gaps.append("native plan selected_ids is missing or not a string list")
        selected = None
    try:
        frozen_ids = [key for key, _ in sample_rows(frozen_path, id_column, (id_column,))]
    except (OSError, ValueError) as exc:
        gaps.append(f"frozen sample unreadable: {exc}")
        frozen_ids = None
    if selected is not None and frozen_ids is not None:
        if selected != frozen_ids:
            gaps.append("native plan selected_ids differ from the frozen sample IDs "
                        "in frozen order")
        if len(selected) != len(set(selected)):
            gaps.append("native plan selected_ids contains duplicate IDs")
        # Every selected and frozen ID must belong to the recomputed eligible
        # population: matching the declared set alone would accept a sample
        # drawn from outside it.
        outside = sorted((set(selected) | set(frozen_ids)) - eligible)
        if outside:
            gaps.append("selected/frozen IDs outside the eligible population: "
                        f"{outside[:5]}")
        plan_n_count = plan.get("n")
        plan_n_size = plan.get("N")
        if type(plan_n_count) is not int or plan_n_count != len(frozen_ids)             or plan_n_count != len(selected):
            gaps.append(f"native plan n differs from the frozen sample row count "
                        f"({plan_n_count!r} vs {len(frozen_ids)} selected {len(selected)})")
        if type(plan_n_count) is int and type(plan_n_size) is int \
                and plan_n_count > plan_n_size:
            gaps.append(f"native plan n ({plan_n_count}) exceeds N ({plan_n_size})")
    # Internal consistency: the recorded ranking rule names the recorded seed.
    # A plan edited after sampling (e.g. a changed seed with the digest rebound)
    # breaks this agreement even though every file hash still matches.
    within = plan.get("within_stratum")
    if not isinstance(within, str) or not within.strip():
        gaps.append("native plan within_stratum ranking rule is missing")
    elif isinstance(plan.get("seed"), int) and f"'{plan['seed']}'" not in within:
        gaps.append("native plan seed disagrees with its recorded within-stratum "
                    "ranking rule; the plan was edited after sampling")
    return gaps


def task_record_gaps(record, *, trusted_owner, plan, plan_path, frozen_path,
                     population_path, labeled_path, labeled_source_path,
                     id_column="id", expected_task_id=None):
    """Verify a label task record against trusted evidence on resolved paths.

    Every path argument is the already workspace-guarded resolution done once
    by the caller; this function never reopens raw record strings from the
    current directory. Checks: owner against the trusted launch owner; the
    task identity and the sample role/status against the plan itself (a plan
    marked development/void cannot back an independent/active record); the
    record's declared digests against the actual resolved evidence files; the
    plan's population and sample hashes; the real N/n row counts under the
    declared ID column; and frozen IDs being a subset of the declared
    population. Returns explicit, de-duplicated human-readable gaps; an empty
    list means the whole chain verifies. Never decides business acceptance,
    never invents label vocabulary, never defaults to business labels.
    """
    gaps = []
    if not isinstance(record, dict):
        return ["task record is not a mapping"]
    from cleaning_core.common.hashing import file_hash
    for key in ("task_id", "owner", "label_source", "label_source_sha256",
                "sample_role", "sample_status", "plan", "plan_sha256",
                "population", "population_sha256"):
        value = record.get(key)
        if not isinstance(value, str) or not value.strip():
            gaps.append(f"task record field missing or empty: {key}")
    if record.get("owner") != trusted_owner:
        gaps.append("task record owner does not match the trusted launch owner")
    # Role and status must agree between the plan and the record: contradictory
    # evidence (development/void plan behind an independent/active record) is
    # reported precisely and never resolves into a verified identity.
    declared_role = str(record.get("sample_role") or "").strip().lower()
    declared_status = str(record.get("sample_status") or "").strip().lower()
    if declared_status in _VOID_SAMPLE_STATUSES:
        gaps.append(f"sample status does not support verification: {declared_status!r}")
    if declared_role in ("", "not_recorded"):
        gaps.append("record sample role is unassigned; unknown purpose cannot "
                    "support verification")
    elif declared_role in _VOID_SAMPLE_STATUSES:
        gaps.append(f"record sample role does not support verification: {declared_role!r}")
    if not isinstance(plan, dict):
        gaps.append("sampling plan is not a mapping")
        plan = {}
    plan_role = plan.get("sample_role")
    plan_status = plan.get("sample_status")
    # A native plan's NOT_RECORDED role/status is unassigned: the later task
    # record fills it in without implying independence. A pre-existing plan
    # role/status stays authoritative and must agree.
    plan_role_assigned = plan_role is not None and         str(plan_role).strip().upper() not in ("", "NOT_RECORDED")
    plan_status_assigned = plan_status is not None and         str(plan_status).strip() != ""
    if plan_role_assigned and str(plan_role).strip().lower() != declared_role:
        gaps.append(f"contradictory sample role: plan declares "
                    f"{str(plan_role)!r}, record declares {declared_role!r}")
    if plan_status_assigned and str(plan_status).strip().lower() != declared_status:
        gaps.append(f"contradictory sample status: plan declares "
                    f"{str(plan_status)!r}, record declares {declared_status!r}")
    if isinstance(plan_status, str) and \
            plan_status.strip().lower() in _VOID_SAMPLE_STATUSES:
        gaps.append(f"plan sample status does not support verification: "
                    f"{plan_status!r}")
    plan_task_id = plan.get("task_id")
    if isinstance(plan_task_id, str) and plan_task_id.strip():
        # A preassigned task ID stays authoritative: supplying --task-id can
        # never reconcile a plan that already names a different task.
        if plan_task_id != record.get("task_id"):
            gaps.append("plan task_id differs from the record's task identity")
        if expected_task_id is not None and plan_task_id != expected_task_id:
            gaps.append("plan task_id differs from the independently supplied "
                        "expected task id")
    elif expected_task_id is not None:
        # A task assigned after sampling: the plan stays untouched and the
        # expected ID is supplied independently at check time.
        if record.get("task_id") != expected_task_id:
            gaps.append("record task_id differs from the independently supplied "
                        "expected task id")
    else:
        gaps.append("plan does not carry the record's task identity "
                    "(plan task_id missing and no expected task id supplied)")
    if record.get("plan_sha256") and plan_path is not None and \
            record["plan_sha256"] != file_hash(plan_path):
        gaps.append("plan file hash differs from the record's plan_sha256")
    if record.get("population_sha256") and \
            record["population_sha256"] != file_hash(population_path):
        gaps.append("population file hash differs from the record's population_sha256")
    if record.get("label_source_sha256"):
        if record["label_source_sha256"] != file_hash(labeled_source_path):
            gaps.append("label export file hash differs from the record's "
                        "label_source_sha256")
        if labeled_path is not None and \
                record["label_source_sha256"] != file_hash(labeled_path):
            gaps.append("supplied labeled copy hash differs from the record's "
                        "label_source_sha256")
    recorded = plan.get("sample_sha256")
    if not recorded or recorded != file_hash(frozen_path):
        gaps.append("frozen sample hash differs from the plan's sample_sha256")
    native_plan = is_native_plan(plan)
    if native_plan:
        # A native plan stripped of a marker (e.g. selected_ids removed) stays
        # native: native_plan_gaps reports the missing required fields instead
        # of letting weaker legacy checks accept the plan.
        native_gaps = native_plan_gaps(plan, trusted_owner=trusted_owner,
                                       population_path=population_path,
                                       frozen_path=frozen_path, id_column=id_column)
        gaps.extend(native_gaps)
        population_sha = plan.get("population", {}).get("sha256")
        legacy_pool_claim = plan.get("input_sha256")
        if isinstance(legacy_pool_claim, str) and legacy_pool_claim.strip()                 and legacy_pool_claim != population_sha:
            gaps.append("duplicate population claim input_sha256 contradicts the "
                        "plan's population binding")
    else:
        recorded_pool = plan.get("input_sha256")
        if not recorded_pool or recorded_pool != file_hash(population_path):
            gaps.append("population hash differs from the plan's input_sha256")
    if not native_plan:
        try:
            population_count = len(population_ids(population_path, id_column))
            if type(plan.get("N")) is not int or plan["N"] != population_count:
                gaps.append(f"plan N differs from the actual population row count "
                            f"({plan.get('N')!r} vs {population_count})")
        except (OSError, ValueError) as exc:
            gaps.append(f"population unreadable: {exc}")
    if not native_plan:
        try:
            frozen_ids = population_ids(frozen_path, id_column)
            if type(plan.get("n")) is not int or plan["n"] != len(frozen_ids):
                gaps.append(f"plan n differs from the actual frozen sample row count "
                            f"({plan.get('n')!r} vs {len(frozen_ids)})")
            try:
                population_ids_set = population_ids(population_path, id_column)
                outside = sorted(frozen_ids - population_ids_set)
                if outside:
                    gaps.append(f"frozen sample IDs outside the declared population: "
                                f"{outside[:5]}")
            except (OSError, ValueError):
                pass  # already reported by the population unreadable gap
        except (OSError, ValueError) as exc:
            gaps.append(f"frozen sample unreadable: {exc}")
    seen = set()
    deduped = []
    for gap in gaps:
        if gap not in seen:
            seen.add(gap)
            deduped.append(gap)
    return deduped

def verify_population_binding(pool_csv, pool_meta_sha, plan, delivery_csv, *, id_column="id"):
    """Verify a delivery's ID set IS the sampled population (set equality only).

    The pool file itself is read and hashed against its registered identity.
    Returns ``{"pool_sha256", "pool_size", "delivery_size", "identical"}`` and
    explicit gaps. This is an identity check, not an acceptance decision.
    """
    gaps = []
    pool_csv, delivery_csv = Path(pool_csv), Path(delivery_csv)
    actual_sha = file_hash(pool_csv)
    if pool_meta_sha and actual_sha != pool_meta_sha:
        gaps.append(f"pool file changed since publication (registered {str(pool_meta_sha)[:12]}, "
                    f"actual {actual_sha[:12]})")
    if plan.get("filter"):
        gaps.append(f"sampling plan filtered the population ({plan['filter']!r}); the "
                    "filtered population cannot be re-derived from the pool file, so it "
                    "cannot certify this delivery")
    pool_ids = population_ids(pool_csv, id_column)
    delivery_ids = population_ids(delivery_csv, id_column)
    missing = pool_ids - delivery_ids
    extra = delivery_ids - pool_ids
    if missing:
        gaps.append(f"{len(missing)} sampled-population ID(s) missing from the delivery "
                    f"(e.g. {sorted(missing)[:3]})")
    if extra:
        gaps.append(f"{len(extra)} delivery ID(s) outside the sampled population "
                    f"(e.g. {sorted(extra)[:3]})")
    return {"pool_sha256": actual_sha, "pool_size": len(pool_ids),
            "delivery_size": len(delivery_ids), "identical": not (missing or extra)}, gaps
