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


# --------------------------------------------------------------------------- bootstrap
def _ap_function(y, score):
    """A fast function weights -> Average Precision for fixed labels and scores.
    Same result as sklearn's average_precision_score(y, score, sample_weight=weights)."""
    order = np.argsort(-score, kind="stable")
    y_sorted, s_sorted = y[order].astype(float), score[order]
    ends = np.r_[np.flatnonzero(np.diff(s_sorted)), len(score) - 1]   # last row of each tie

    def ap(w):
        w = w[order]
        tp, total = np.cumsum(w * y_sorted)[ends], np.cumsum(w)[ends]
        if tp[-1] == 0:
            return np.nan
        precision = np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)
        return float(np.sum(np.diff(tp, prepend=0.0) * precision) / tp[-1])
    return ap


def bootstrap_pr_auc(y, scores: dict, clusters, groups=None, n_boot: int = 1000,
                     seed: int = 0) -> pd.DataFrame:
    """Paired cluster bootstrap of PR-AUC.

    scores   : {model: scores}, all for the same rows as `y`.
    clusters : one label per row (the card node). Whole clusters are resampled, because
               transactions of one card are not independent. Rows with a missing label are
               clusters of their own.
    groups   : optional label per row (product group); results are also given within each.

    In every replicate all models are scored on the same resampled cards, so differences
    between columns of one row are paired. Returns one row per (group, replicate) and one
    column per model; replicate -1 is the value on the original data.
    """
    y = np.asarray(y)
    codes = pd.factorize(pd.Series(np.asarray(clusters, dtype=object)))[0].astype(np.int64)
    missing = codes < 0
    codes[missing] = codes.max() + 1 + np.arange(missing.sum())
    n_clusters = int(codes.max()) + 1

    parts = {"all": np.ones(len(y), dtype=bool)}
    if groups is not None:
        groups = np.asarray(groups)
        parts.update({g: groups == g for g in sorted(set(groups))})
    functions = {(g, k): _ap_function(y[m], np.asarray(s)[m])
                 for g, m in parts.items() for k, s in scores.items()}

    rng, rows = np.random.default_rng(seed), []
    for b in range(-1, n_boot):
        if b < 0:
            w = np.ones(len(y))
        else:
            w = np.bincount(rng.integers(0, n_clusters, n_clusters),
                            minlength=n_clusters)[codes].astype(float)
        for g, m in parts.items():
            rows.append({"group": g, "replicate": b, **{k: functions[g, k](w[m]) for k in scores}})
    return pd.DataFrame(rows).set_index(["group", "replicate"])


def interval(boot: pd.Series, level: float = 0.95) -> pd.DataFrame:
    """Value on the original data and percentile interval, for each group."""
    a = (1 - level) / 2
    rows = []
    for g, s in boot.groupby(level="group", sort=False):
        s = s.droplevel("group")
        r = s.drop(-1)
        rows.append({"group": g, "value": s.loc[-1], "low": r.quantile(a), "high": r.quantile(1 - a)})
    return pd.DataFrame(rows)
