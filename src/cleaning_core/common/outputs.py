"""Exclusive publication for independent production outputs.

Failed staging files are retained in .state for inspection, never auto-resumed.
All cooperating writers use the same nonblocking advisory lock.
"""
from contextlib import contextmanager
from pathlib import Path
import os
import tempfile

from cleaning_core.common.atomic import file_lock


def _prepare(destination, inputs):
    destination = Path(destination).expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Output already exists: " + str(destination))
    resolved = destination.resolve()
    for source in inputs:
        source = Path(source).resolve(strict=True)
        if resolved == source or resolved in source.parents or (source.is_dir() and source in resolved.parents):
            raise ValueError("Output overlaps an input")
    destination.parent.mkdir(parents=True, exist_ok=True)
    state = destination.parent / ".state"
    if state.is_symlink():
        raise ValueError("Output state must not be a symlink")
    state.mkdir(exist_ok=True)
    return destination, state


def _sync_directory(path):
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def protected_output(destination, *, inputs=()):
    """Yield a same-filesystem staging file, then publish without replacement."""
    destination, state = _prepare(destination, inputs)
    with file_lock(state / (destination.name + ".lock"), blocking=False):
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(str(destination))
        fd, name = tempfile.mkstemp(prefix=destination.stem + "-", suffix=destination.suffix, dir=state)
        os.close(fd)
        staging = Path(name)
        yield staging
        with staging.open("rb") as handle:
            os.fsync(handle.fileno())
        os.link(staging, destination)  # Atomic no-clobber, including competing non-cooperating files.
        _sync_directory(destination.parent)
        staging.unlink()


@contextmanager
def protected_directory(destination, *, inputs=()):
    """Publish one complete output group; an empty reservation blocks unsafe retries.

    On failure retain staging and the reserved destination. Inspect both manually;
    never infer that the reservation or orphan files constitute completed output.
    """
    destination, state = _prepare(destination, inputs)
    with file_lock(state / (destination.name + ".lock"), blocking=False):
        destination.mkdir()  # Exclusive reservation; never reuse an existing directory.
        identity = destination.stat()
        staging = Path(tempfile.mkdtemp(prefix=destination.name + "-", dir=state))
        yield staging
        for path in staging.rglob("*"):
            if path.is_symlink():
                raise ValueError("Staged output must not contain symlinks")
            if path.is_file():
                with path.open("rb") as handle:
                    os.fsync(handle.fileno())
        for directory in sorted((p for p in staging.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
            _sync_directory(directory)
        _sync_directory(staging)
        current = destination.lstat()
        if (identity.st_dev, identity.st_ino) != (current.st_dev, current.st_ino):
            raise ValueError("Output reservation changed")
        # POSIX rename can replace our empty reservation, never a nonempty directory.
        staging.rename(destination)
        _sync_directory(destination.parent)
