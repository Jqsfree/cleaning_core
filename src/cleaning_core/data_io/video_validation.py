"""Read-only video identity checks, separate from business acceptance/publication."""
from contextlib import closing
from pathlib import Path
import csv
import sqlite3
import tempfile

from cleaning_core.common.hashing import file_references
from cleaning_core.pipeline.dedup import SQLiteDedup, reference_sources


def _video_batches(path, chunk_size):
    if path.suffix.lower() == '.csv':
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.reader(stream, strict=True)
            columns = next(reader, None)
            if not columns or len(set(columns)) != len(columns) or 'video_id' not in columns:
                raise ValueError('CSV requires unique headers including video_id')
            pending = []
            for row in reader:
                if len(row) != len(columns):
                    raise ValueError('CSV row does not match header')
                pending.append(dict(zip(columns, row)))
                if len(pending) == chunk_size:
                    yield pending
                    pending = []
            if pending:
                yield pending
    elif path.suffix.lower() in ('.parquet', '.pq'):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with pq.ParquetFile(path) as source:
            if 'video_id' not in source.schema_arrow.names:
                raise ValueError('Parquet requires video_id')
            dtype = source.schema_arrow.field('video_id').type
            if not (pa.types.is_string(dtype) or pa.types.is_large_string(dtype)):
                raise ValueError('Parquet video_id must physically be a string')
            columns = ['video_id']
            for batch in source.iter_batches(batch_size=chunk_size, columns=columns, use_threads=False):
                yield batch.to_pylist()
    else:
        raise ValueError('Video validation supports CSV/Parquet only')


def validate_video_delivery(source, *, dataset, references, base_dir=None,
                            min_count=None, max_count=None, chunk_size=10000):
    """Check video_id uniqueness, history collisions and quantity.

    references is an explicit list using existing dedup reference configuration;
    [] deliberately checks no history. Returns failed checks for normal violations,
    raises on malformed/unreadable inputs, tampering or invalid configuration.
    This report is not quality/cost approval and never publishes or changes data.
    """
    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError('dataset must be explicit')
    if not isinstance(references, list):
        raise ValueError('references must be an explicit list (or [])')
    for name, value in [('min_count', min_count), ('max_count', max_count)]:
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
            raise ValueError(name + ' must be a nonnegative integer or None')
    if min_count is not None and max_count is not None and min_count > max_count:
        raise ValueError('min_count exceeds max_count')
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError('chunk_size must be positive')
    source = Path(source).expanduser().resolve(strict=True)
    before = file_references([source])
    paths, provenance = reference_sources({'references': references}, Path(base_dir or source.parent))
    watched = [path for path, _ in paths]
    # Also watch manifest files from versioned references, not only their data.
    for item in provenance:
        if isinstance(item, dict):
            watched.extend(Path(entry['path']) for entry in item['files'])
    reference_before = file_references(watched)
    counts = dict(record_count=0, empty_id_count=0, duplicate_count=0,
                  historical_collision_count=0)
    with tempfile.TemporaryDirectory(prefix='video-validation-') as directory:
        with closing(sqlite3.connect(str(Path(directory) / 'index.sqlite3'))) as db:
            dedup = SQLiteDedup(db)
            dedup.load(paths, 'video_id', chunk_size)
            db.execute('CREATE TABLE candidates(value TEXT PRIMARY KEY) WITHOUT ROWID')
            for batch in _video_batches(source, chunk_size):
                for row in batch:
                    counts['record_count'] += 1
                    value = row['video_id']
                    if value is None or not value.strip():
                        counts['empty_id_count'] += 1
                        continue
                    cursor = db.execute('INSERT OR IGNORE INTO candidates VALUES(?)', (value,))
                    counts['duplicate_count'] += int(cursor.rowcount == 0)
                    counts['historical_collision_count'] += int(db.execute(
                        'SELECT 1 FROM historical_ids WHERE value=?', (value,)).fetchone() is not None)
                db.commit()
            unique = db.execute('SELECT COUNT(*) FROM candidates').fetchone()[0]
    if file_references([source]) != before or file_references(watched) != reference_before:
        raise ValueError('Input or history changed during video validation')
    # Revalidate manifests against dataset/version and hashes after the scan.
    after_paths, after_provenance = reference_sources(
        {'references': references}, Path(base_dir or source.parent), task_category=dataset)
    if after_paths != paths or after_provenance != provenance:
        raise ValueError('History reference scope changed during video validation')
    quantity = ((min_count is None or counts['record_count'] >= min_count) and
                (max_count is None or counts['record_count'] <= max_count))
    checks = {'nonempty_video_ids': counts['empty_id_count'] == 0,
              'unique_video_ids': counts['duplicate_count'] == 0,
              'no_historical_collisions': counts['historical_collision_count'] == 0,
              'quantity_in_range': quantity}
    return {**counts, 'unique_video_count': unique, 'dataset': dataset,
            'checks': checks, 'checks_passed': all(checks.values()),
            'source': before, 'references': provenance, 'reference_files': reference_before,
            'quantity_bounds': {'min_count': min_count, 'max_count': max_count},
            'quality_acceptance': 'NOT_VERIFIED'}
