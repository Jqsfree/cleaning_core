"""Business-neutral pipeline capabilities; orchestration remains in callers.

Dataframe APIs are imported lazily so lightweight QC parsing stays usable
without the optional pandas-heavy modules at import time.
"""

__all__ = ["deduplicate", "evaluate", "evaluate_filtering", "parse_label",
           "parse_response", "prefilter", "run_qc", "merge_frames"]


def __getattr__(name):
    if name == "deduplicate":
        from .dedup import deduplicate
        return deduplicate
    if name == "merge_frames":
        from .merge import merge_frames
        return merge_frames
    if name == "evaluate_filtering":
        from .evaluation import evaluate_filtering
        return evaluate_filtering
    if name in ("parse_label", "parse_response", "run_qc"):
        from . import qc
        return {"parse_label": qc.parse_label, "parse_response": qc.parse_response,
                "run_qc": qc.run_qc}[name]
    if name in ("evaluate", "prefilter"):
        from .rules import evaluate, prefilter
        return {"evaluate": evaluate, "prefilter": prefilter}[name]
    raise AttributeError(name)
