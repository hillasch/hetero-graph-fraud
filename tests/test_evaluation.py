"""Tests for hgfraud.evaluation."""

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, f1_score

from hgfraud.evaluation import best_f1_threshold, evaluate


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
