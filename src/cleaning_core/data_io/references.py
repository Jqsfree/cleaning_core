"""Exact reference ID streaming and recorded-identity manifest checks."""
from pathlib import Path

from cleaning_core.common.hashing import file_references
from cleaning_core.common.inputs import require_files


def verify_manifest_reference(data, manifest, *, dataset=None):
    """Validate one explicit data reference against a delivery/run manifest.

    This only verifies recorded identity, never business acceptance.
    """
    import json
    data, manifest = require_files([Path(data), Path(manifest)])
    before = file_references([manifest, data])
    metadata = json.loads(manifest.read_text(encoding='utf-8'))
    if not isinstance(metadata, dict):
        raise ValueError('Reference manifest must be a mapping')
    if dataset is not None and metadata.get('dataset') != dataset:
        raise ValueError('Reference manifest dataset mismatch')
    if (('status' in metadata and metadata['status'] != 'completed') or
            ('validation_status' in metadata and metadata['validation_status'] != 'passed')):
        raise ValueError('Reference manifest is not completed/passed')

    def entries(value):
        if isinstance(value, dict):
            if {'path', 'sha256', 'size'} <= set(value):
                yield value
            else:
                for child in value.values():
                    yield from entries(child)
        elif isinstance(value, list):
            for child in value:
                yield from entries(child)

    candidates = []
    for key in ('file_manifest', 'output', 'outputs', 'artifacts'):
        for entry in entries(metadata.get(key)):
            path = Path(entry['path']).expanduser()
            resolved = [path.resolve()] if path.is_absolute() else [
                (manifest.parent / path).resolve(), path.resolve()]
            if data.resolve() in resolved:
                candidates.append(entry)
    if not candidates or any(entry['sha256'] != before[1]['sha256'] or
                             entry['size'] != before[1]['size'] for entry in candidates):
        raise ValueError('Reference manifest does not match the data file')
    if file_references([manifest, data]) != before:
        raise ValueError('Reference changed during manifest validation')
    return before


def read_ids_exact(paths, *, column="id"):
    """Exact string IDs from CSV/Parquet (see data_io.csv.read_ids_exact)."""
    from cleaning_core.data_io.csv import read_ids_exact as _read
    return _read(paths, column=column)


def iter_reference_ids(path, column, *, require_nonempty=False, chunk_size=10000):
    """Stream exact IDs from CSV/Parquet; Parquet ID columns must be strings."""
    if Path(path).suffix.lower() == ".csv":
        from cleaning_core.data_io.external_dedup import iter_csv_string_ids
        yield from iter_csv_string_ids([path], column=column, require_nonempty=require_nonempty)
    else:
        from cleaning_core.data_io.streaming import iter_frames
        import pyarrow as pa
        import pyarrow.parquet as pq
        with pq.ParquetFile(path) as source:
            if column not in source.schema_arrow.names:
                raise ValueError(f"Reference lacks ID column {column}: {path}")
            dtype = source.schema_arrow.field(column).type
            if not (pa.types.is_string(dtype) or pa.types.is_large_string(dtype)):
                raise ValueError(f"Reference ID column must be a string: {path}")
        count = 0
        for frame in iter_frames(path, chunk_size):
            if column not in frame:
                raise ValueError(f"Reference lacks ID column {column}: {path}")
            if frame[column].isna().any() or (frame[column].astype(str).str.strip() == "").any():
                raise ValueError(f"Reference contains empty IDs: {path}")
            for value in frame[column].astype(str):
                count += 1
                yield value
        if require_nonempty and not count:
            raise ValueError(f"Required delivery reference contains no IDs: {path}")
