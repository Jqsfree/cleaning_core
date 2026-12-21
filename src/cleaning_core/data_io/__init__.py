"""Format-specific IO, schema validation, profiling and reference validation."""
__all__ = ["count_csv_data_lines", "read_video_rows", "atomic_write_csv", "read_ids_exact",
           "validate_frame", "profile_frame", "StreamingProfile", "iter_frames",
           "IncrementalFrameWriter", "iter_csv_string_ids", "read_csv_string_ids",
           "exclude_csv_ids", "iter_reference_ids", "verify_manifest_reference",
           "validate_video_delivery", "delivery_reference_files", "load_delivery_ids",
           "validate_label_counts", "sample_rows", "population_ids"]


def __getattr__(name):
    mapping = {
        "count_csv_data_lines": ("cleaning_core.data_io.csv", "count_csv_data_lines"),
        "read_video_rows": ("cleaning_core.data_io.csv", "read_video_rows"),
        "atomic_write_csv": ("cleaning_core.data_io.csv", "atomic_write_csv"),
        "read_ids_exact": ("cleaning_core.data_io.csv", "read_ids_exact"),
        "validate_frame": ("cleaning_core.data_io.schema", "validate_frame"),
        "profile_frame": ("cleaning_core.data_io.profiling", "profile_frame"),
        "StreamingProfile": ("cleaning_core.data_io.profiling", "StreamingProfile"),
        "iter_frames": ("cleaning_core.data_io.streaming", "iter_frames"),
        "IncrementalFrameWriter": ("cleaning_core.data_io.streaming", "IncrementalFrameWriter"),
        "iter_csv_string_ids": ("cleaning_core.data_io.external_dedup", "iter_csv_string_ids"),
        "read_csv_string_ids": ("cleaning_core.data_io.external_dedup", "read_csv_string_ids"),
        "exclude_csv_ids": ("cleaning_core.data_io.external_dedup", "exclude_csv_ids"),
        "iter_reference_ids": ("cleaning_core.data_io.references", "iter_reference_ids"),
        "verify_manifest_reference": ("cleaning_core.data_io.references", "verify_manifest_reference"),
        "validate_video_delivery": ("cleaning_core.data_io.video_validation", "validate_video_delivery"),
        "delivery_reference_files": ("cleaning_core.data_io.delivery_refs", "delivery_reference_files"),
        "load_delivery_ids": ("cleaning_core.data_io.delivery_refs", "load_delivery_ids"),
        "validate_label_counts": ("cleaning_core.data_io.validation", "validate_label_counts"),
        "sample_rows": ("cleaning_core.data_io.validation", "sample_rows"),
        "population_ids": ("cleaning_core.data_io.validation", "population_ids"),
    }
    if name not in mapping:
        raise AttributeError(name)
    import importlib
    module, attr = mapping[name]
    return getattr(importlib.import_module(module), attr)
