"""Bounded record batches and immutable incremental CSV/Parquet publication."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pandas as pd

from cleaning_core.common.hashing import file_hash


def iter_frames(path, chunk_size=10000):
    """Preserve the existing CSV lexical/null semantics and Parquet native types."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("execution.chunk_size must be a positive integer")
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with pd.read_csv(path, dtype=object, keep_default_na=False, encoding="utf-8-sig",
                         chunksize=chunk_size) as reader:
            yield from reader
    elif path.suffix.lower() in (".parquet", ".pq"):
        import pyarrow.parquet as pq
        source = pq.ParquetFile(path)
        try:
            # Match whole-frame pandas conversion: nullable integer columns become
            # float64 and nullable booleans become object even in null-free batches.
            import pyarrow as pa
            nullable = set()
            unknown = []
            for i, field in enumerate(source.schema_arrow):
                if not (pa.types.is_integer(field.type) or pa.types.is_boolean(field.type)):
                    continue
                statistics = [source.metadata.row_group(r).column(i).statistics
                              for r in range(source.num_row_groups)]
                if any(s is None or s.null_count is None for s in statistics):
                    unknown.append(field.name)
                elif any(s.null_count for s in statistics):
                    nullable.add(field.name)
            if unknown:
                for batch in source.iter_batches(batch_size=chunk_size, columns=unknown, use_threads=False):
                    nullable.update(name for name, column in zip(batch.schema.names, batch.columns)
                                    if column.null_count)
            found = False
            for batch in source.iter_batches(batch_size=chunk_size, use_threads=False):
                found = True
                frame = batch.to_pandas()
                for name in nullable:
                    if name in frame:
                        if pd.api.types.is_extension_array_dtype(frame[name].dtype):
                            continue
                        dtype = "object" if pa.types.is_boolean(source.schema_arrow.field(name).type) else "float64"
                        frame[name] = frame[name].astype(dtype)
                yield frame
            if not found:
                import pyarrow as pa
                yield pa.Table.from_batches([], schema=source.schema_arrow).to_pandas()
        finally:
            source.close()
    else:
        raise ValueError(f"Unsupported data format: {path.suffix}")


class IncrementalFrameWriter:
    """Write fixed-schema batches privately, then publish without replacing a file.

    Unpublished temporary files are disposable. Durable recovery data belongs in the
    caller's committed chunk spool, never in a partially written CSV/Parquet footer.
    """
    def __init__(self, target, schema, *, allow_identical_existing=False):
        self.target = Path(target)
        # pandas metadata preserves extension dtypes such as nullable Int64 and
        # boolean. Dropping it silently changes a valid output's native schema.
        self.schema = schema
        self.allow_identical = allow_identical_existing
        if self.target.is_symlink():
            raise ValueError(f"Refusing symlinked output: {self.target}")
        fd, name = tempfile.mkstemp(prefix="." + self.target.name + "-", suffix=self.target.suffix,
                                    dir=self.target.parent)
        os.close(fd)
        self.temp = Path(name)
        self.count = 0
        self.header = False
        if self.target.suffix.lower() == ".csv":
            self.stream = self.temp.open("w", encoding="utf-8-sig", newline="")
        elif self.target.suffix.lower() in (".parquet", ".pq"):
            import pyarrow.parquet as pq
            self.stream = pq.ParquetWriter(self.temp, self.schema)
        else:
            self.temp.unlink()
            raise ValueError("Pipeline output must be CSV or Parquet")

    def write(self, frame):
        if list(frame.columns) != self.schema.names:
            raise ValueError("Incremental output columns changed")
        if self.target.suffix.lower() == ".csv":
            frame.to_csv(self.stream, index=False, header=not self.header)
            self.header = True
        else:
            import pyarrow as pa
            self.stream.write_table(pa.Table.from_pandas(frame, schema=self.schema, preserve_index=False))
        self.count += len(frame)

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None

    def publish(self):
        self.close()
        with self.temp.open("rb") as stream:
            os.fsync(stream.fileno())
        digest = file_hash(self.temp)
        if os.path.lexists(self.target):
            if (self.allow_identical and not self.target.is_symlink() and self.target.is_file()
                    and file_hash(self.target) == digest):
                self.temp.unlink()
                return digest
            raise FileExistsError(f"Refusing to overwrite output: {self.target}")
        os.link(self.temp, self.target)
        self.temp.unlink()
        directory = os.open(self.target.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return digest

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        self.temp.unlink(missing_ok=True)
