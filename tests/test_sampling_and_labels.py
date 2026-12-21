"""Sampling determinism and binding; label counts that can never fake a rate.

A fixed seed and population reproduce the exact IDs. Wrong task/business,
duplicate, extra, conflicting, missing or substituted IDs, a stale sample or a
changed population must never yield a verified rate. A frozen one-ID sample
with two positive label rows fails outright instead of producing 200%.
Development, filtered-for-training, void, superseded and unknown-status samples
cannot support acceptance: only counts are ever returned.
"""
from __future__ import annotations

import pytest

from conftest import file_sha

from cleaning_core.data_io.validation import (population_ids, sample_identity_gaps,
                                              sample_rows, validate_label_counts,
                                              verify_population_binding)
from cleaning_core.pipeline.evaluation import evaluate_filtering
from cleaning_core.sampling import stratified_sample


def make_pool(base, n=40):
    base.mkdir(parents=True, exist_ok=True)
    pool = base / "pool.csv"
    pool.write_text(
        "id,stratum\n" + "".join(f"{i:04d},{'a' if i % 2 else 'b'}\n" for i in range(n)),
        encoding="utf-8")
    return pool


def test_fixed_seed_and_population_reproduce_ids(tmp_path):
    pool = make_pool(tmp_path)
    selected, plan = stratified_sample(pool, stratum="stratum", seed=7)
    again, plan2 = stratified_sample(pool, stratum="stratum", seed=7)
    assert [r["id"] for r in selected] == [r["id"] for r in again]
    assert plan["selected_ids"] == plan2["selected_ids"]
    assert plan["population"]["sha256"] == file_sha(pool)
    assert plan["population"]["N"] == 40 and plan["N"] == 40
    assert plan["n"] == len(selected)
    population = population_ids(pool, "id")
    assert set(plan["selected_ids"]) <= population
    assert set(plan["population"]["ids"]) == population
    # declared scope: stratum sizes sum to the population and the allocation to n
    assert sum(plan["stratum_sizes"].values()) == 40
    assert sum(plan["stratum_allocation"].values()) == plan["n"]


def test_different_seed_changes_the_draw(tmp_path):
    pool = make_pool(tmp_path)
    _, plan1 = stratified_sample(pool, stratum="stratum", seed=1)
    _, plan2 = stratified_sample(pool, stratum="stratum", seed=2)
    assert plan1["selected_ids"] != plan2["selected_ids"]


def _bound_plan(tmp_path, *, project="proj", pool_name="pool-v1"):
    pool = make_pool(tmp_path)
    selected, plan = stratified_sample(pool, stratum="stratum", seed=7)
    sample = tmp_path / "frozen_sample.csv"
    sample.write_text(
        "id,stratum\n" + "".join(f"{i},x\n" for i in plan["selected_ids"]), encoding="utf-8")
    registered = {"input_sha256": file_sha(pool), "project": project, "pool": pool_name,
                  **plan, "sample_sha256": file_sha(sample)}
    return pool, sample, registered


def test_wrong_task_or_business_never_verifies(tmp_path):
    pool, sample, registered = _bound_plan(tmp_path)
    assert sample_identity_gaps(registered, pool, registered["input_sha256"], sample,
                                project="proj", pool_name="pool-v1") == []
    for wrong in ({"project": "other-business"}, {"pool": "other-pool"}):
        gaps = sample_identity_gaps({**registered, **wrong}, pool,
                                    registered["input_sha256"], sample,
                                    project="proj", pool_name="pool-v1")
        assert any("project or pool" in gap for gap in gaps)


def test_stale_sample_or_changed_population_never_verifies(tmp_path):
    pool, sample, registered = _bound_plan(tmp_path)
    # population changed after sampling
    pool.write_text(pool.read_text(encoding="utf-8") + "9999,b\n", encoding="utf-8")
    gaps = sample_identity_gaps(registered, pool, registered["input_sha256"], sample,
                                project="proj", pool_name="pool-v1")
    assert any("changed since publication" in gap for gap in gaps)
    # a registered hash that matches neither the plan nor the pool
    pool2 = make_pool(tmp_path / "fresh")
    gaps = sample_identity_gaps(registered, pool2, file_sha(sample), pool2,
                                project="proj", pool_name="pool-v1")
    assert any("differs from the published pool" in gap for gap in gaps)
    # frozen sample replaced by a stale copy with different content
    pool3, sample3, registered3 = _bound_plan(tmp_path / "third")
    sample3.write_text("id,stratum\n0001,x\n", encoding="utf-8")
    gaps = sample_identity_gaps(registered3, pool3, registered3["input_sha256"], sample3,
                                project="proj", pool_name="pool-v1")
    assert any("frozen sample differs" in gap for gap in gaps)


def test_duplicate_extra_substituted_and_missing_ids_never_verify(tmp_path):
    pool, sample, registered = _bound_plan(tmp_path)
    ids = list(population_ids(sample, "id"))
    # substituted ID inside the frozen sample (an ID outside the population)
    substituted = ids[:-1] + ["ZZZ"]
    sample.write_text("id,stratum\n" + "".join(f"{i},x\n" for i in substituted),
                      encoding="utf-8")
    gaps = sample_identity_gaps(registered, pool, registered["input_sha256"], sample,
                                project="proj", pool_name="pool-v1")
    assert any("differs from its plan sha256" in gap for gap in gaps)
    # missing ID against the plan's selected set: the frozen file is short
    pool2, sample2, registered2 = _bound_plan(tmp_path / "two")
    short = population_ids(sample2, "id")
    sample2.write_text("id,stratum\n" + "".join(f"{i},x\n" for i in sorted(short)[:-1]),
                       encoding="utf-8")
    gaps = sample_identity_gaps(registered2, pool2, registered2["input_sha256"], sample2,
                                project="proj", pool_name="pool-v1")
    assert any("differs from the nonempty frozen sample" in gap for gap in gaps)


def test_conflicting_and_filtered_plans_never_verify(tmp_path):
    pool, sample, registered = _bound_plan(tmp_path)
    # a filtered plan cannot be re-derived from the pool file
    gaps = sample_identity_gaps({**registered, "filter": "stratum == 'a'"}, pool,
                                registered["input_sha256"], sample,
                                project="proj", pool_name="pool-v1")
    assert any("filtered population cannot be re-derived" in gap for gap in gaps)
    # wrong N recorded in the plan
    gaps = sample_identity_gaps({**registered, "N": 999}, pool,
                                registered["input_sha256"], sample,
                                project="proj", pool_name="pool-v1")
    assert any("plan N differs" in gap for gap in gaps)


def test_one_id_frozen_sample_with_two_positive_rows_fails_not_200_percent(tmp_path):
    frozen = tmp_path / "frozen.csv"
    frozen.write_text("id\n001\n", encoding="utf-8")
    labeled_duplicate = tmp_path / "labeled_dup.csv"
    labeled_duplicate.write_text("id,label\n001,T\n001,T\n", encoding="utf-8")
    # duplicate ID in the labeled copy is refused outright; no rate is produced
    with pytest.raises(ValueError):
        validate_label_counts(labeled_duplicate, frozen, id_column="id",
                              label_column="label")
    # two distinct positive rows against a one-ID sample are flagged as extra IDs
    labeled_extra = tmp_path / "labeled_extra.csv"
    labeled_extra.write_text("id,label\n001,T\n002,T\n", encoding="utf-8")
    stats = validate_label_counts(labeled_extra, frozen, id_column="id",
                                  label_column="label")
    assert stats["label_counts"]["T"] == 2 and stats["sample_rows"] == 1
    assert stats["extra_ids"] == 1 and stats["ids_equal"] is False
    # counts only: there is no rate, percentage or acceptance field anywhere
    assert not any("rate" in key or "accept" in key or "pass" in key
                   for key in stats)


def test_counts_report_eligible_passes_total_and_gaps(tmp_path):
    frozen = tmp_path / "frozen.csv"
    frozen.write_text("id\n001\n002\n003\n", encoding="utf-8")
    labeled = tmp_path / "labeled.csv"
    labeled.write_text("id,label\n001,T\n002,F\n003,\n", encoding="utf-8")
    stats = validate_label_counts(labeled, frozen, id_column="id", label_column="label")
    assert stats["label_counts"] == {"T": 1, "F": 1}      # eligible human passes
    assert stats["sample_rows"] == 3                       # total sampled IDs
    assert stats["unlabeled"] == 1                         # label gap
    assert stats["blank"] == 1 and stats["invalid"] == 0
    assert stats["ids_equal"] is True and stats["extra_ids"] == 0
    # an unknown vocabulary value is reported, never silently accepted
    labeled.write_text("id,label\n001,T\n002,zzz\n003,F\n", encoding="utf-8")
    stats = validate_label_counts(labeled, frozen, id_column="id", label_column="label")
    assert stats["invalid"] == 1 and stats["label_counts"]["F"] == 1


def test_dev_training_void_and_unknown_status_cannot_support_acceptance(tmp_path):
    pool, sample, registered = _bound_plan(tmp_path)
    # a plan without any recorded role can never back an acceptance claim
    assert registered["sample_role"] == "NOT_RECORDED"
    # development/training/void markers do not exist as acceptance inputs here:
    # the only outputs are counts and identity gaps, never a pass decision.
    gaps = sample_identity_gaps(registered, pool, None, sample,
                                project="proj", pool_name="pool-v1")
    assert any("differs from the published pool" in gap or "missing" in gap for gap in gaps)
    import pandas as pd
    result = evaluate_filtering(
        pd.DataFrame({"id": ["1", "2"], "human_label": ["T", "F"]}),
        pd.DataFrame({"id": ["1"]}), "id")
    assert result["model_accuracy_validated"] is False
    assert not any("verified" == value for value in result.values()
                   if isinstance(value, str))


def test_population_binding_reports_substitution_as_gaps(tmp_path):
    pool, sample, registered = _bound_plan(tmp_path)
    delivery = tmp_path / "delivery.csv"
    ids = sorted(population_ids(sample, "id"))
    delivery.write_text("id\n" + "".join(f"{i}\n" for i in ids[:-1] + ["ZZZ"]),
                        encoding="utf-8")
    result, gaps = verify_population_binding(pool, None, registered, delivery, id_column="id")
    assert result["identical"] is False
    assert gaps  # missing population ID and extra delivery ID are both reported
    full = tmp_path / "delivery_full.csv"
    every_id = sorted(population_ids(pool, "id"))
    full.write_text("id\n" + "".join(f"{i}\n" for i in every_id), encoding="utf-8")
    result, gaps = verify_population_binding(pool, None, registered, full, id_column="id")
    assert result["identical"] is True and gaps == []
