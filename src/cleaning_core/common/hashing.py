"""Complete SHA-256 hashes, never truncated provenance fingerprints."""
import hashlib
import threading
from pathlib import Path

_CACHE: dict[tuple[str, int, int, int, int], str] = {}
_CACHE_LOCK = threading.Lock()


def clear_file_hash_cache() -> None:
    """Drop the process-local content-hash cache (tests / long daemons)."""
    with _CACHE_LOCK:
        _CACHE.clear()


def file_hash(path, *, chunk_size=8 * 1024 * 1024, use_cache=True):
    """SHA-256 of file bytes.

    When ``use_cache`` is true (default), reuse a digest for the same
    ``(realpath, size, mtime_ns, ctime_ns, inode)`` within this process so
    stage/pipeline/merge do not re-read unchanged large CSVs and ZIPs. ``ctime``
    and the inode are part of the key because a rewrite that preserves size and
    mtime (``rsync -t``, unpacking with stored timestamps) changes neither.
    """
    if not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    path = Path(path)
    resolved = str(path.resolve())
    stat = path.stat()
    key = (
        resolved,
        stat.st_size,
        getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1e9)),
        getattr(stat, "st_ctime_ns", int(stat.st_ctime * 1e9)),
        getattr(stat, "st_ino", 0),
    )
    if use_cache:
        with _CACHE_LOCK:
            cached = _CACHE.get(key)
        if cached is not None:
            return cached
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(chunk_size), b""):
            digest.update(block)
    value = digest.hexdigest()
    if use_cache:
        with _CACHE_LOCK:
            _CACHE[key] = value
    return value


def file_references(paths):
    """Content identity for required, readable files (path, sha256, size)."""
    from .inputs import require_files
    return [{'path': str(path.resolve()), 'sha256': file_hash(path), 'size': path.stat().st_size}
            for path in require_files(paths)]
