"""Atomic UTF-8 JSON replacement and Unix advisory locks.

JSON replacement intentionally overwrites an existing state file. A failed
serialization preserves its old bytes. Locks require POSIX fcntl, as before.
"""
from __future__ import annotations
import fcntl
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.'+path.name+'-', dir=str(path.parent))
    temp = Path(name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)

@contextmanager
def file_lock(path, *, blocking=True):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError as exc:
            raise ValueError('Another operation holds the lock: '+str(path)) from exc
        try: yield
        finally: fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def replace_owned_checkpoint(path, value, *, expected_identity=None):
    """Overwrite only a caller-owned checkpoint whose recorded identity matches.

    An absent file is created. An existing file with a different recorded
    ``identity`` is never replaced; the caller must choose a new run location.
    """
    path = Path(path)
    if path.exists():
        current = json.loads(path.read_text(encoding='utf-8'))
        if current.get('identity') != expected_identity:
            raise ValueError('Checkpoint identity mismatch; refusing to overwrite: ' + str(path))
    atomic_json(path, {**value, 'identity': expected_identity})
