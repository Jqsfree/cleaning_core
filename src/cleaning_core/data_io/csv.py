"""CSV counting and strict video-row IO."""
from __future__ import annotations
import csv
import os
from pathlib import Path

from cleaning_core.common.inputs import require_files
from cleaning_core.data_io.external_dedup import read_csv_string_ids


def count_csv_data_lines(path: str) -> int | None:
    """逻辑数据行数（按 CSV 记录计，引号内换行不计；已减表头）。失败返回 None。

    不能用 ``\\n`` 计数：``title`` 等字段内含引号包裹的换行会把物理行数抬高，
    使正常文件被误判为「丢行」。

    但 CSV 解析本身也可能失败（如字段含 NUL 字节），此时退回物理行数近似：
    宁可粗略告警，也不要静默放过真实丢行。
    """
    try:
        with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
            return max(0, sum(1 for _ in csv.reader(f)) - 1)
    except OSError:
        return None
    except csv.Error:
        pass
    # csv 解析失败：退回物理行数（可能含引号内换行，仅作兜底告警）
    try:
        with open(path, "rb") as f:
            return max(0, sum(1 for _ in f) - 1)
    except OSError:
        return None


def read_video_rows(path: Path) -> tuple[list[str], list[dict]]:
    """Read strict CSV records, retaining ID strings and original ordering."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if not reader.fieldnames or "video_id" not in reader.fieldnames:
            raise ValueError(f"QC input requires a video_id column: {path}")
        header = list(reader.fieldnames)
        if len(header) != len(set(header)):
            raise ValueError("QC input requires unique column names")
        rows = []
        ids = set()
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("QC input row does not match its header")
            vid = row["video_id"]
            if not vid.strip() or vid in ids:
                raise ValueError("QC input requires unique nonempty video_id")
            ids.add(vid)
            rows.append(row)
    return header, rows


def atomic_write_csv(path: Path, header: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def _strict_parquet_ids(path, column):
    """Stream exact string IDs from Parquet; reject ambiguous numeric ID columns.

    Exact IDs must physically be strings: nullable integer/float columns cannot
    preserve leading zeros and risk precision loss above 2**53, so a numeric
    ID column is refused instead of coerced through pandas.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    with pq.ParquetFile(path) as source:
        if column not in source.schema_arrow.names:
            raise ValueError(f"Input lacks ID column {column}: {path}")
        dtype = source.schema_arrow.field(column).type
        if not (pa.types.is_string(dtype) or pa.types.is_large_string(dtype)):
            raise ValueError(f"Parquet ID column must physically be a string, got {dtype}: {path}")
        seen = set()
        for batch in source.iter_batches(batch_size=10000, columns=[column], use_threads=False):
            for value in batch.column(0).to_pylist():
                if value is None or not value.strip():
                    raise ValueError(f"Input contains null or empty IDs in {column}: {path}")
                seen.add(value)
        return seen


def read_ids_exact(paths, *, column="id"):
    """Read exact string IDs from CSV/Parquet without any type inference.

    Replaces the previous read_csv_ids inference: values stay literal strings,
    keeping NA strings, leading zeros, case and order; malformed headers and
    null/empty IDs are refused. Parquet ID columns must physically be strings.
    """
    result = set()
    for path in require_files(paths):
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix in (".parquet", ".pq"):
            result |= _strict_parquet_ids(path, column)
            continue
        if suffix != ".csv":
            raise ValueError(f"Unsupported ID input format: {path.suffix}")
        result |= read_csv_string_ids([path], column=column)
    return result
