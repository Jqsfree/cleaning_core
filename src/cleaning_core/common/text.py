"""Text composition with the original pandas null and whitespace semantics."""
import re


def normalize_whitespace(value):
    return re.sub(r"\s+", " ", value).strip()


def build_text(row, fields=('title',)):
    import pandas as pd

    values = (str(row.get(field, '')) if pd.notna(row.get(field)) else ''
              for field in fields)
    return normalize_whitespace(' '.join(values))


def clean_text(value):
    """NFKC-normalized text without format characters (generic composition helper)."""
    import unicodedata
    return ''.join(c for c in unicodedata.normalize('NFKC', str(value or ''))
                   if unicodedata.category(c) != 'Cf').strip()
