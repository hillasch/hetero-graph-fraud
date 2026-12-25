"""Tests for hgfraud.evaluation."""

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, f1_score

from hgfraud.evaluation import (_ap_function, best_f1_threshold, bootstrap_pr_auc, evaluate,
                                interval)


def test_threshold_gives_the_highest_f1():
    rng = np.random.default_rng(0)
    y = (rng.random(400) < .2).astype(int)
    s = np.round(rng.random(400) + .4 * y, 2)                  # with ties
    best = max(f1_score(y, s >= t) for t in np.unique(s))
    assert f1_score(y, s >= best_f1_threshold(y, s)) == pytest.approx(best)


def test_evaluate_by_group():
    y = np.array([0, 1, 0, 1, 0, 0])
    s = np.array([.1, .9, .2, .3, .8, .1])
    out = evaluate(y, s, .5, ["C", "C", "C", "W", "W", "W"]).set_index("group")
    assert list(out.index) == ["all", "C", "W"]
    assert out.loc["C", "pr_auc"] == 1 and out.loc["C", "f1"] == 1
    assert out.loc["W", "pr_auc"] == average_precision_score(y[3:], s[3:]) and out.loc["W", "f1"] == 0
    assert out.loc["all", "n"] == 6 and out.loc["all", "frauds"] == 2


def test_weighted_average_precision_equals_sklearn():
    rng = np.random.default_rng(1)
    y = (rng.random(500) < .2).astype(int)
    s = np.round(rng.random(500) + .3 * y, 2)                  # with ties
    for w in (np.ones(500), rng.integers(0, 4, 500).astype(float)):
        assert _ap_function(y, s)(w) == pytest.approx(average_precision_score(y, s, sample_weight=w))


def test_bootstrap_is_paired_and_resamples_whole_cards():
    rng = np.random.default_rng(2)
    y = (rng.random(600) < .2).astype(int)
    a, noise = rng.random(600) + y, rng.random(600)
    cards = np.array([f"c{i // 3}" for i in range(600)], dtype=object)
    cards[:30] = None                                          # no card node
    b = bootstrap_pr_auc(y, {"a": a, "same": a, "noise": noise}, cards,
                         ["C", "W"] * 300, n_boot=50)
    assert (b["a"] == b["same"]).all()                         # paired: identical models never differ
    assert b.loc[("all", -1), "a"] == pytest.approx(average_precision_score(y, a))
    d = interval(b["a"] - b["noise"]).set_index("group")
    assert list(d.index) == ["all", "C", "W"]
    assert (d["low"] > 0).all() and (d["low"] <= d["value"]).all() and (d["value"] <= d["high"]).all()


def test_clustered_rows_give_wider_intervals():
    """Copies of a transaction add no information; resampling whole cards respects that."""
    rng = np.random.default_rng(3)
    y = np.repeat((rng.random(150) < .3).astype(int), 10)
    s = np.repeat(rng.random(150), 10) + .3 * y
    def width(clusters):
        r = interval(bootstrap_pr_auc(y, {"m": s}, clusters, n_boot=200)["m"]).iloc[0]
        return r["high"] - r["low"]
    assert width(np.repeat(np.arange(150), 10)) > 2 * width(np.arange(1500))
