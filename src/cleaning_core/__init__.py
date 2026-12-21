"""Small reusable cleaning primitives. Importing this package starts no work."""
from .common.hashing import file_hash, file_references
from .common.text import build_text, clean_text, normalize_whitespace
from .sampling import proportion_sample_size, sample_frame

__version__ = "0.1.0"
__all__ = ["file_hash", "file_references", "build_text", "clean_text",
           "normalize_whitespace", "sample_frame", "proportion_sample_size"]
