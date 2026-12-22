"""Metrics for comparing the four models: PR-AUC (Average Precision) and F1."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve


def best_f1_threshold(y, score) -> float:
    """The score threshold (flag if score >= threshold) with the highest F1.
    Choose it on validation only, then apply it unchanged to the test period."""
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def evaluate(y, score, threshold: float, groups=None) -> pd.DataFrame:
    """PR-AUC, its random baseline (the fraud rate) and F1 at `threshold`: overall and,
    if `groups` is given, within each group (with the same threshold)."""
    y, score = np.asarray(y), np.asarray(score)
    parts = {"all": np.ones(len(y), dtype=bool)}
    if groups is not None:
        groups = np.asarray(groups)
        parts.update({g: groups == g for g in sorted(set(groups))})
    return pd.DataFrame([{
        "group": name, "n": int(m.sum()), "frauds": int(y[m].sum()), "fraud_rate": y[m].mean(),
        "pr_auc": average_precision_score(y[m], score[m]),
        "f1": f1_score(y[m], score[m] >= threshold, zero_division=0),
    } for name, m in parts.items()])
