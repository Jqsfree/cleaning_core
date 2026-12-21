"""Explicit file/version identity validation for delivery references.

Only explicitly named dataset/version directories are validated here. There is
no discovery of approved versions, no global reference set and no automatic
inclusion of historical deliveries: callers must pass an explicit, nonempty
version list, and this module only checks that each named version's manifest,
layout and data file identity match.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from cleaning_core.common.hashing import file_hash, file_references

DATA_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]*\.(?:csv|parquet|pq|jsonl|ndjson)", re.IGNORECASE)
_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


def _stat_key(path):
    stat = Path(path).stat()
    return (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)


def _data_reference(path, *, include_sha256):
    path = Path(path)
    if not path.is_file():
        raise ValueError("Delivery data file is missing: " + str(path))
    before = _stat_key(path)
    if include_sha256:
        result = {"path": str(path.resolve()), "size": before[0], "sha256": file_hash(path)}
    else:
        result = {"path": str(path.resolve()), "size": before[0]}
    if _stat_key(path) != before:
        raise ValueError("Delivery data file changed during preflight: " + str(path))
    return result


def _current_reference_files(references):
    current = []
    for reference in references:
        path = Path(reference["path"])
        if "sha256" in reference:
            current.append(_data_reference(path, include_sha256=True))
        else:
            current.append(_data_reference(path, include_sha256=False))
    return current


def delivery_reference_files(root, dataset, versions):
    """Validate explicit immutable versions without materializing their IDs."""
    if not isinstance(dataset, str) or not _COMPONENT.fullmatch(dataset):
        raise ValueError("Delivery dataset must be a safe category component")
    if not isinstance(versions, list) or not versions:
        raise ValueError("Explicit nonempty delivery versions are required")
    if any(not isinstance(v, str) or not _COMPONENT.fullmatch(v) for v in versions):
        raise ValueError("Delivery versions must be safe path components")
    if len(set(versions)) != len(versions):
        raise ValueError("Duplicate delivery versions")
    root = Path(root).resolve()
    dataset_dir = root / dataset
    paths, refs = [], []
    for version in versions:
        directory = dataset_dir / version
        legacy = directory / "manifest.json"
        hidden = directory / ".meta" / "manifest.json"
        if (directory / ".meta").is_symlink() or hidden.is_symlink() or legacy.is_symlink():
            raise ValueError("Delivery metadata must not redirect outside its version")
        if legacy.exists() and hidden.exists():
            raise ValueError("Ambiguous delivery metadata: two manifests")
        manifest_path = legacy if legacy.exists() else hidden
        if directory.is_symlink() or manifest_path.is_symlink():
            raise ValueError("Delivery references must not redirect to another category")
        if directory.resolve().parent != dataset_dir.resolve() or dataset_dir.resolve() != dataset_dir:
            raise ValueError("Delivery reference redirects outside its dataset")
        manifest_before = file_references([manifest_path])
        metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = metadata.get("file_manifest", [])
        if not isinstance(entries, list) or len(entries) != 1 or not isinstance(entries[0], dict):
            raise ValueError("Delivery requires one data file: " + str(directory))
        name = entries[0].get("path")
        if not isinstance(name, str) or not DATA_NAME.fullmatch(name) or ".." in name:
            raise ValueError("Unsupported or unsafe delivery data path: " + str(name))
        data_path = directory / name
        if data_path.is_symlink():
            raise ValueError("Delivery references must not redirect to another category")
        manifest_reference = file_references([manifest_path])[0]
        data_reference = _data_reference(data_path, include_sha256="sha256" in entries[0])
        before = [manifest_reference, data_reference]
        validation_status = metadata.get("validation_status")
        if (metadata.get("dataset") != dataset or metadata.get("version") != version
                or validation_status not in ("passed", "none", "not_verified", "NOT_VERIFIED")
                or before[0] != manifest_before[0]
                or entries[0].get("size") != before[1]["size"]
                or ("sha256" in entries[0] and entries[0].get("sha256") != before[1].get("sha256"))):
            raise ValueError("Invalid or changed delivery reference: " + str(directory))
        if _current_reference_files(before) != before:
            raise ValueError("Delivery reference changed during preflight")
        paths.append(data_path)
        refs.append({"dataset": dataset, "version": version, "files": before})
    return paths, refs


def load_delivery_ids(root, dataset, versions, *, column="id"):
    """Compatibility set API; streaming consumers use delivery_reference_files."""
    from cleaning_core.data_io.references import iter_reference_ids
    paths, refs = delivery_reference_files(root, dataset, versions)
    ids = {value for path in paths for value in iter_reference_ids(path, column, require_nonempty=True)}
    for ref in refs:
        if _current_reference_files(ref["files"]) != ref["files"]:
            raise ValueError("Delivery reference changed during preflight")
    return ids, refs
