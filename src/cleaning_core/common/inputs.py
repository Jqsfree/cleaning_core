"""Explicit required-input validation. Optional means absent is allowed, not unreadable."""
from pathlib import Path


def require_files(paths):
    result = [Path(path) for path in paths]
    for path in result:
        if not path.is_file():
            raise FileNotFoundError('Required input missing or not a regular file: ' + str(path))
        with path.open('rb') as stream:
            stream.read(1)
    return result


def read_id_list(path, *, required=True):
    path = Path(path)
    if not required and not path.exists() and not path.is_symlink():
        return set()
    require_files([path])
    with path.open(encoding='utf-8-sig') as stream:
        return {line.strip() for line in stream if line.strip()}
