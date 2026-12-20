"""Tests for hgfraud.graph_features: the leakage rules, on small hand-built data.

Run from the project folder:  pytest
"""

import networkx as nx
import numpy as np
import pandas as pd

from hgfraud.graph_features import (DAY, GRAPH_FEATURES, add_node_keys, component_sizes,
                                    compute_graph_features, past_count, past_sum_lagged)


def toy(rows):
    """rows: (TransactionDT, card, device or None, isFraud). Builds the columns the
    module needs, with card/device keys given directly."""
    df = pd.DataFrame(rows, columns=["TransactionDT", "card_key", "dev_family", "isFraud"])
    df.insert(0, "TransactionID", np.arange(1, len(df) + 1))
    df["TransactionAmt"] = 10.0
    df["P_emaildomain"] = "gmail.com"
    df["addr1"] = 100.0
    df["dev_family"] = df["dev_family"].astype(object)
    return df


def features(df, **kw):
    feats, info = compute_graph_features(df, np.ones(len(df), bool), **kw)
    return feats.set_index("TransactionID"), info


# ------------------------------------------------------------------ past only
def test_counts_use_only_earlier_transactions():
    g = toy([(0, "A", None, 0), (100, "A", None, 0), (200, "B", None, 0), (DAY + 150, "A", None, 0)])
    assert list(past_count(g, "card_key")) == [0, 1, 0, 2]
    # 24h window: card A's earlier rows (t=0, t=100) are more than 24h before DAY+150
    assert list(past_count(g, "card_key", DAY)) == [0, 1, 0, 0]


def test_features_do_not_change_when_future_rows_are_added():
    """Every feature of a transaction depends only on earlier transactions."""
    rng = np.random.default_rng(0)
    n = 400
    rows = [(int(t), f"c{rng.integers(30)}", (f"d{rng.integers(8)}" if rng.random() < .7 else None),
             int(rng.random() < .2)) for t in np.sort(rng.integers(0, 60 * DAY, n))]
    full = toy(rows)
    early = full[full["TransactionDT"] < 30 * DAY]
    fit_full = (full["TransactionDT"] < 10 * DAY).to_numpy()      # same fit rows in both runs
    fit_early = (early["TransactionDT"] < 10 * DAY).to_numpy()
    a, _ = compute_graph_features(full, fit_full)
    b, _ = compute_graph_features(early, fit_early)
    a = a.set_index("TransactionID").loc[b["TransactionID"]]
    pd.testing.assert_frame_equal(a.reset_index(), b.reset_index(drop=True), check_dtype=False)


# ------------------------------------------------------------------ label rules
def test_labels_are_used_only_after_the_lag():
    g = toy([(0, "A", "d1", 1), (5 * DAY, "B", "d1", 0), (15 * DAY, "C", "d1", 0)])
    s = past_sum_lagged(g, "dev_family", g["isFraud"].astype(float), 14 * DAY)
    assert list(s) == [0, 0, 1]          # the fraud at t=0 is visible only after 14 days


def test_device_risk_excludes_the_current_cards_own_transactions():
    # device d1 has only card A's history (a fraud); A comes back 20 days later
    f, info = features(toy([(0, "A", "d1", 1), (20 * DAY, "A", "d1", 0)]))
    assert f.loc[2, "dev_n_labeled"] == 0
    assert np.isclose(f.loc[2, "dev_risk"], info["p"])        # prior only, own fraud ignored
    assert f.loc[2, "dev_flagged_cards"] == 0


def test_device_risk_counts_other_cards_after_the_lag():
    rows = [(0, "A", "d1", 1), (DAY, "B", "d1", 0), (20 * DAY, "C", "d1", 0)]
    f, info = features(toy(rows), m=20)
    p = info["p"]
    assert f.loc[3, "dev_n_labeled"] == 2
    assert np.isclose(f.loc[3, "dev_risk"], (1 + 20 * p) / (2 + 20))
    assert f.loc[3, "dev_flagged_cards"] == 1               # card A, known 14 days after its fraud


def test_flagged_card_not_counted_before_it_is_known():
    rows = [(0, "A", "d1", 1), (10 * DAY, "C", "d1", 0)]      # only 10 days after A's fraud
    f, _ = features(toy(rows))
    assert f.loc[2, "dev_flagged_cards"] == 0


# ------------------------------------------------------------------ components and parameters
def test_union_find_matches_networkx():
    rng = np.random.default_rng(1)
    rows = [(i, f"c{rng.integers(60)}", (f"d{rng.integers(25)}" if rng.random() < .6 else None), 0)
            for i in range(500)]
    g = toy(rows)
    big = {"d0", "d1"}
    _, parent, n_cards = component_sizes(g, big)

    def root(x):
        while parent[x] != x:
            x = parent[x]
        return x

    uf = sorted(pd.Series([root(k) for k in parent if k[0] == "card"]).value_counts().tolist(), reverse=True)
    G = nx.Graph()
    G.add_nodes_from(("card", c) for c in g["card_key"].unique())
    G.add_edges_from((("card", c), ("dev", d)) for c, d in zip(g["card_key"], g["dev_family"])
                     if isinstance(d, str) and d not in big)
    nxs = sorted((sum(1 for n in comp if n[0] == "card") for comp in nx.connected_components(G)), reverse=True)
    assert uf == [s for s in nxs if s > 0]


def test_fit_mask_controls_learned_values():
    rows = [(i * 3600, f"c{i % 5}", "big" if i % 2 else "small", int(i % 7 == 0)) for i in range(300)]
    df = toy(rows)
    early = (df["TransactionDT"] < 50 * 3600).to_numpy()
    _, info_early = compute_graph_features(df, early, big_device_max_txn=100)
    _, info_all = compute_graph_features(df, np.ones(len(df), bool), big_device_max_txn=100)
    assert info_early["n_large_devices"] == 0             # 25 transactions each in the fit rows
    assert info_all["large_devices"] == {"big", "small"}  # 150 each over all rows
    assert info_early["n_fit_rows"] == 50


def test_output_columns_and_order():
    f, _ = compute_graph_features(toy([(0, "A", "d1", 0), (1, "B", None, 1)]), np.ones(2, bool))
    assert list(f.columns) == ["TransactionID"] + GRAPH_FEATURES
    assert len(GRAPH_FEATURES) == 23


def test_node_keys_follow_notebooks_02_and_04():
    raw = pd.DataFrame({
        "TransactionDT": [86400 * 10, 86400 * 12], "D1": [3.0, np.nan],
        "card1": [1000, 1000], "card2": [np.nan, 111.0], "card3": [150.0, 150.0],
        "card4": ["visa", "visa"], "card5": [226.0, 226.0], "card6": ["debit", "debit"],
        "DeviceInfo": ["Windows", None], "id_31": ["chrome 63.0 for android", "chrome 62.0"],
    })
    k = add_node_keys(raw)
    assert k.loc[0, "card_key"] == "1000|nan|150.0|visa|226.0|debit|7.0"   # D1n = 10 - 3
    assert pd.isna(k.loc[1, "card_key"])                                   # no D1 -> no card node
    assert k.loc[0, "dev_family"] == "Windows|chrome for android"          # version removed
    assert pd.isna(k.loc[1, "dev_family"])                                 # no DeviceInfo -> no node
