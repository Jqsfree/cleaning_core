"""Filtering outcome statistics with business-supplied label semantics.

Only counting and arithmetic live here: label values, their meaning and any
acceptance threshold belong to the caller. Results never establish business
quality by themselves (``model_accuracy_validated`` stays False).
"""
from __future__ import annotations


class EvaluationAccumulator:
    """Add disjoint input chunks with their exact final-retention membership."""

    def __init__(self, *, positive_label="T", negative_label="F", label_column="human_label",
                 baseline_rules=(), baseline_whitelist=None):
        self.positive_label = str(positive_label).upper()
        self.negative_label = str(negative_label).upper()
        if self.positive_label == self.negative_label:
            raise ValueError("positive and negative labels must differ")
        self.label_column = label_column
        self.baseline_rules = baseline_rules
        self.baseline_whitelist = baseline_whitelist
        self.counts = dict.fromkeys(("input_count", "final_retained_count", "filtered_count",
            "positive_count", "negative_count", "other_count", "filtered_positive_count",
            "filtered_negative_count"), 0)
        self.labeled = False

    def add(self, frame, removed):
        import numpy as np
        from .rules import evaluate_series
        removed = np.asarray(removed, dtype=bool)
        c = self.counts
        c["input_count"] += len(frame)
        c["filtered_count"] += int(removed.sum())
        c["final_retained_count"] += len(frame) - int(removed.sum())
        if self.label_column not in frame:
            return
        self.labeled = True
        labels = frame[self.label_column].astype(str).str.upper()
        positive, negative = (labels == self.positive_label).to_numpy(), \
                             (labels == self.negative_label).to_numpy()
        for name, mask in (("positive_count", positive), ("negative_count", negative),
                           ("other_count", ~(positive | negative)),
                           ("filtered_positive_count", positive & removed),
                           ("filtered_negative_count", negative & removed)):
            c[name] += int(mask.sum())

    def result(self):
        c = self.counts
        result = {name: c[name] for name in ("input_count", "final_retained_count", "filtered_count")}
        result.update(filter_rate=c["filtered_count"] / c["input_count"] if c["input_count"] else 0.0,
                      model_accuracy_validated=False)
        if not self.labeled:
            result["human_label_evaluation"] = "unavailable"
            return result
        for name in ("positive_count", "negative_count", "other_count",
                     "filtered_positive_count", "filtered_negative_count"):
            result[name] = c[name]
        if self.baseline_rules:
            result["baseline_rules_supplied"] = True
        return result


def evaluate_filtering(original, retained, row_id, *, input_count=None,
                       label_column="human_label", positive_label="T", negative_label="F"):
    """Count filtering outcomes against labels present in ``original``."""
    kept_ids = set(retained[row_id].tolist())
    removed_mask = ~original[row_id].isin(kept_ids)
    dropped = original.loc[removed_mask]
    count = len(original) if input_count is None else input_count
    result = {"input_count": count, "final_retained_count": len(retained),
              "filtered_count": len(dropped),
              "filter_rate": len(dropped) / len(original) if len(original) else 0.0,
              "model_accuracy_validated": False}
    if label_column not in original.columns:
        result["human_label_evaluation"] = "unavailable"
        return result
    positive_label, negative_label = positive_label.upper(), negative_label.upper()
    labels = original[label_column].astype(str).str.upper()
    normalized = labels.where(labels.isin([positive_label, negative_label]), "OTHER")
    removed = dropped[label_column].astype(str).str.upper()
    p_total, n_total = int((normalized == positive_label).sum()), int((normalized == negative_label).sum())
    p_removed, n_removed = int((removed == positive_label).sum()), int((removed == negative_label).sum())
    result.update({"positive_count": p_total, "negative_count": n_total,
                   "filtered_positive_count": p_removed, "filtered_negative_count": n_removed,
                   "positive_false_discard_rate": p_removed / p_total if p_total else None,
                   "negative_capture_rate": n_removed / n_total if n_total else None,
                   "human_other_count": int((normalized == "OTHER").sum())})
    return result
