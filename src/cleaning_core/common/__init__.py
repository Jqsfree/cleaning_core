"""Atomic publication, hashing, explicit inputs/outputs and text helpers."""
__all__ = ["atomic_json", "file_lock", "replace_owned_checkpoint", "file_hash",
           "file_references", "require_files", "read_id_list", "protected_output",
           "protected_directory", "build_text", "clean_text", "normalize_whitespace"]


def __getattr__(name):
    mapping = {
        "atomic_json": ("cleaning_core.common.atomic", "atomic_json"),
        "file_lock": ("cleaning_core.common.atomic", "file_lock"),
        "replace_owned_checkpoint": ("cleaning_core.common.atomic", "replace_owned_checkpoint"),
        "file_hash": ("cleaning_core.common.hashing", "file_hash"),
        "file_references": ("cleaning_core.common.hashing", "file_references"),
        "require_files": ("cleaning_core.common.inputs", "require_files"),
        "read_id_list": ("cleaning_core.common.inputs", "read_id_list"),
        "protected_output": ("cleaning_core.common.outputs", "protected_output"),
        "protected_directory": ("cleaning_core.common.outputs", "protected_directory"),
        "build_text": ("cleaning_core.common.text", "build_text"),
        "clean_text": ("cleaning_core.common.text", "clean_text"),
        "normalize_whitespace": ("cleaning_core.common.text", "normalize_whitespace"),
    }
    if name not in mapping:
        raise AttributeError(name)
    import importlib
    module, attr = mapping[name]
    return getattr(importlib.import_module(module), attr)
