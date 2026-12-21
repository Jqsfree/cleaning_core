"""Exact string-key CSV exclusion without type inference or internal deduplication."""
import csv
from contextlib import contextmanager
from pathlib import Path

from cleaning_core.common.inputs import require_files


@contextmanager
def _keyed_csv(path, column):
    require_files([path])
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.reader(handle, strict=True)
        columns = next(reader, None)
        if not columns or len(set(columns)) != len(columns) or column not in columns:
            raise ValueError('CSV needs unique headers including ' + column + ': ' + str(path))
        index = columns.index(column)

        def rows():
            for row in reader:
                if len(row) != len(columns):
                    raise ValueError('CSV row does not match header: ' + str(path))
                if not row[index].strip():
                    raise ValueError('CSV has an empty required ID: ' + str(path))
                yield row, row[index]

        yield columns, rows()


def iter_csv_string_ids(paths, *, column='video_id', require_nonempty=False):
    """Yield exact IDs without a temporary set; exhaust or close to release files.

    With require_nonempty=True each declared CSV must contain at least one ID.
    Invalid records retain the same strict validation as read_csv_string_ids.
    """
    for path in require_files(paths):
        seen = False
        with _keyed_csv(path, column) as (_, rows):
            for _, key in rows:
                seen = True
                yield key
        if require_nonempty and not seen:
            raise ValueError('Required delivery reference contains no IDs: ' + str(path))


def read_csv_string_ids(paths, *, column='video_id'):
    """Read exact IDs, retaining leading zeros and literal NA strings; reject empty IDs."""
    return set(iter_csv_string_ids(paths, column=column))


def exclude_csv_ids(source, target, reference_ids, *, column='video_id'):
    """Write a new CSV; caller stages it for atomic publication if parsing fails.

    Preserve header, cell strings and row order, including duplicates absent from
    reference_ids. CSV quoting/BOM are normalized, not the source file bytes.
    """
    count = removed = 0
    with _keyed_csv(source, column) as (columns, rows):
        with Path(target).open('x', encoding='utf-8-sig', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            for row, key in rows:
                count += 1
                if key in reference_ids:
                    removed += 1
                else:
                    writer.writerow(row)
    return {'input_count': count, 'removed_count': removed, 'retained_count': count - removed}
