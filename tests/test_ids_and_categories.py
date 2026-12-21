"""Exact IDs, NA strings, quoted newlines, chunk sizes and (id, category) memberships.

"001" and "1" stay distinct everywhere; NA strings, case, long IDs and quoted
newlines survive CSV and Parquet across chunk sizes. (001,k1),(001,k2),(002,k1)
yields two unique IDs and three memberships, including after an explicit
first-record winner choice; a separate business keeps its own 001 independently.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from conftest import base_config, read_output_csv

from cleaning_core.data_io.csv import read_ids_exact
from cleaning_core.data_io.streaming import iter_frames
from cleaning_core.pipeline.dedup import deduplicate
from cleaning_core.pipeline.merge import merge_frames
from cleaning_core.pipeline.rules import prefilter
from cleaning_core.pipeline.runner import Pipeline

LONG_ID = "9" * 64


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 1000])
def test_exact_ids_and_na_strings_across_chunk_sizes(tmp_path, chunk_size):
    path = tmp_path / "ids.csv"
    path.write_text(
        "id,text\n001,keep zero\n1,single digit\nNA,literal NA\nna,lowercase\n"
        f"{LONG_ID},long\nAaa,case a\nAAA,case b\n002,\"quoted\ncell\"\n",
        encoding="utf-8")
    ids = read_ids_exact([path], column="id")
    assert {"001", "1", "NA", "na", LONG_ID, "Aaa", "AAA", "002"} <= ids
    assert "001" in ids and "1" in ids and "001" != "1"
    frames = list(iter_frames(path, chunk_size))
    joined = pd.concat(frames, ignore_index=True)
    assert list(joined["id"]) == ["001", "1", "NA", "na", LONG_ID, "Aaa", "AAA", "002"]
    assert joined.loc[joined["id"] == "002", "text"].iloc[0] == "quoted\ncell"
    assert joined.loc[joined["id"] == "NA", "text"].iloc[0] == "literal NA"


def test_parquet_string_ids_survive_numeric_refused(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    good = tmp_path / "good.parquet"
    pq.write_table(pa.table({"id": pa.array(["001", "1", "NA", LONG_ID], type=pa.string()),
                             "text": pa.array(["a", "b", "c", "d"])}), good)
    assert read_ids_exact([good], column="id") == {"001", "1", "NA", LONG_ID}
    numeric = tmp_path / "numeric.parquet"
    pq.write_table(pa.table({"id": pa.array([1, 2], type=pa.int64())}), numeric)
    with pytest.raises(ValueError):
        read_ids_exact([numeric], column="id")
    nulls = tmp_path / "nulls.parquet"
    pq.write_table(pa.table({"id": pa.array(["001", None], type=pa.string())}), nulls)
    with pytest.raises(ValueError):
        read_ids_exact([nulls], column="id")


def test_pipeline_copy_preserves_extreme_ids_across_chunk_sizes(tmp_path):
    ids = ["001", "1", "NA", LONG_ID]
    path = tmp_path / "biz" / "data" / "input.csv"
    path.parent.mkdir(parents=True)
    path.write_text("id,text\n" + "".join(f"{i},t-{i}\n" for i in ids), encoding="utf-8")
    for chunk_size in (1, 2, 1000):
        workspace = tmp_path / f"biz-{chunk_size}"
        (workspace / "data").mkdir(parents=True)
        path = workspace / "data" / "input.csv"
        path.write_text("id,text\n" + "".join(f"{i},t-{i}\n" for i in ids), encoding="utf-8")
        (workspace / "assets").mkdir()
        (workspace / "assets" / "rules.yaml").write_text(
            "prefilter:\n  rules:\n  - id: none\n    when:\n      empty: {field: text}\n",
            encoding="utf-8")
        manifest = Pipeline(base_config(workspace, stages=("prefilter",),
                                        chunk_size=chunk_size)).execute()
        output = read_output_csv(manifest["artifacts"]["result"]["path"])
        assert list(output["id"]) == ids


def test_dedup_membership_triple_and_first_record_choice(tmp_path):
    rows = pd.DataFrame({"id": ["001", "001", "002"], "k": ["k1", "k2", "k1"]})
    for chunk_size in (1, 2, 1000):
        kept, dropped, stats = deduplicate(rows, {"id_column": "id", "references": []}, ".")
        assert len(kept) == 2 and list(kept["id"]) == ["001", "002"]
        assert list(dropped["dedup_reason"]) == ["duplicate_in_batch"]
        assert stats["batch_duplicate_count"] == 1


def test_merge_three_memberships_two_ids_with_explicit_first_record():
    source1 = pd.DataFrame({"id": ["001", "002"], "k": ["k1", "k1"]})
    source2 = pd.DataFrame({"id": ["001"], "k": ["k2"]})
    merged, memberships, conflicts, stats = merge_frames(
        [source1, source2], id_column="id", category_columns=["k"], policy={"kind": "first"})
    assert list(merged["id"]) == ["001", "002"]
    assert merged.loc[merged["id"] == "001", "k"].iloc[0] == "k1"  # first record wins
    assert sorted(zip(memberships["id"], memberships["category"])) == \
        [("001", "k1"), ("001", "k2"), ("002", "k1")]  # all memberships survive
    assert stats["merged_ids"] == 2 and stats["membership_rows"] == 3
    assert any(entry["column"] == "k" and entry["id"] == "001" for entry in conflicts)
    with pytest.raises(ValueError):
        merge_frames([source1, source2], id_column="id", category_columns=["k"], policy=None)


def test_merge_csv_and_parquet_sources(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    csv_source = tmp_path / "s1.csv"
    csv_source.write_text("id,k,label\n001,k1,T\n002,k1,F\n003,k2,T\n", encoding="utf-8-sig")
    parquet_source = tmp_path / "s2.parquet"
    pq.write_table(pa.table({"id": pa.array(["001", "003"], type=pa.string()),
                             "k": pa.array(["k2", "k2"]),
                             "label": pa.array(["T", "T"])}), parquet_source)
    merged, memberships, conflicts, stats = merge_frames(
        [str(csv_source), str(parquet_source)], id_column="id",
        category_columns=["k"], label_columns=["label"], policy={"kind": "priority"})
    assert list(merged["id"]) == ["001", "002", "003"]
    assert sorted(zip(memberships["id"], memberships["category"])) == \
        [("001", "k1"), ("001", "k2"), ("002", "k1"), ("003", "k2")]
    assert len(conflicts) == 1 and conflicts[0]["id"] == "001"


def test_merge_missing_conflicting_fields_and_duplicate_source_ids(tmp_path):
    a = pd.DataFrame({"id": ["001"], "k": ["k1"]})
    b = pd.DataFrame({"id": ["002"]})
    conflict_labels_a = pd.DataFrame({"id": ["001", "002"], "label": ["T", "F"]})
    conflict_labels_b = pd.DataFrame({"id": ["001"], "label": ["F"]})
    with pytest.raises(ValueError):
        merge_frames([conflict_labels_a, conflict_labels_b], id_column="id",
                     label_columns=["label"], policy={"kind": "first"})
    duplicated = pd.DataFrame({"id": ["001", "001"]})
    with pytest.raises(ValueError):
        merge_frames([duplicated], id_column="id")
    with pytest.raises(ValueError):
        merge_frames([], id_column="id")
    empty_id = pd.DataFrame({"id": ["001", " "], "k": ["k1", "k2"]})
    with pytest.raises(ValueError):
        merge_frames([empty_id], id_column="id")
    # a category column missing from every source is refused; missing from one
    # source only stays tolerated (absent values), never guessed
    only_b = pd.DataFrame({"id": ["002"]})
    with pytest.raises(ValueError):
        merge_frames([only_b], id_column="id", category_columns=["k"],
                     policy={"kind": "first"})
    partial = pd.DataFrame({"id": ["001", "002"], "k": ["k1", "k1"]})
    merged, memberships, _, _ = merge_frames(
        [partial, only_b], id_column="id", category_columns=["k"],
        policy={"kind": "first"})
    assert len(merged) == 2


def test_reason_codes_for_dedup_and_prefilter():
    frame = pd.DataFrame({"id": ["001", "1", "001"], "score": ["5", "", "2"]})
    refs_frame = pd.DataFrame({"id": ["1"]})
    kept, dropped, stats = deduplicate(
        frame, {"id_column": "id",
                "references": [{"path": "unused", "required": False}]}, ".")
    # deduplicate() with no loadable references behaves as no history
    assert list(dropped["dedup_reason"]) == ["duplicate_in_batch"]
    config = {"rules": [{"id": "high_score", "when": {"numeric_range": {"field": "score",
                                                                       "min": 3}}},
                        {"id": "has_id1", "when": {"exact": {"field": "id", "value": "1"}}}]}
    kept, dropped, counts = prefilter(frame, config)
    assert list(dropped["filter_reasons"]) == ["high_score", "has_id1"]
    assert counts["incremental_filtered"] == {"high_score": 1, "has_id1": 1}
    assert counts["rule_overlaps"] == {"high_score&has_id1": 0}


def test_separate_business_keeps_own_001_independently(tmp_path):
    for name in ("one", "two"):
        workspace = tmp_path / name
        (workspace / "data").mkdir(parents=True)
        (workspace / "assets").mkdir()
        (workspace / "data" / "input.csv").write_text("id,text\n001,own data\n",
                                                      encoding="utf-8")
        (workspace / "assets" / "rules.yaml").write_text(
            "prefilter:\n  rules:\n  - id: none\n    when:\n      empty: {field: text}\n",
            encoding="utf-8")
        manifest = Pipeline(base_config(workspace)).execute()
        assert list(read_output_csv(manifest["artifacts"]["result"]["path"])["id"]) == ["001"]
