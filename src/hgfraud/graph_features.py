"""The 23 graph features of notebook 04, as one reusable function.

Graph: a bipartite graph of card nodes and device nodes (plus attribute nodes for
`addr1` and `P_emaildomain`, used only for novelty counts). The features are computed
cumulatively in time order, so every transaction sees only earlier transactions.

Leakage rules (see notebook 04 and the methods chapter):
- Features from earlier transactions (counts, switches, card arrivals, components)
  use all data in time order and no labels, exactly as a live system would.
- Anything learned from the data (`p` for smoothing the risk score, the list of large
  device nodes excluded from components) is learned on `fit_mask` only: the training
  period in the main run, training + validation in the final run.
- Labels enter only through the risk features, and only labels of transactions that
  happened more than `label_lag_days` before the current one (chargeback delay). The
  current card's own transactions are excluded from the device risk scores.

Usage
-----
>>> from hgfraud.graph_features import load_inputs, compute_graph_features
>>> df = load_inputs("data/raw")
>>> fit = df["day"] <= 109                      # training period
>>> feats, info = compute_graph_features(df, fit)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DAY = 86400

# Output columns, in the order of data/processed/graph_features.parquet.
GRAPH_FEATURES = [
    "card_txn_all", "card_txn_24h", "card_txn_7d", "card_hours_since_prev", "card_amt_ratio",
    "card_new_dev", "card_n_dev_before", "card_new_email", "card_n_email_before",
    "card_new_addr1", "card_n_addr1_before", "card_dev_switch", "card_dev_switches_24h",
    "dev_txn_all", "dev_txn_24h", "dev_n_cards_before", "dev_new_cards_24h",
    "dev_new_cards_7d", "dev_brand_new_cards_7d",
    "comp_n_cards",
    "dev_n_labeled", "dev_risk", "dev_flagged_cards",
]

TRANSACTION_COLS = ["TransactionID", "isFraud", "TransactionDT", "TransactionAmt",
                    "card1", "card2", "card3", "card4", "card5", "card6", "D1",
                    "addr1", "P_emaildomain"]
IDENTITY_COLS = ["TransactionID", "DeviceInfo", "id_31"]


# --------------------------------------------------------------------------- inputs
def _as_str(s: pd.Series) -> pd.Series:
    """str(value), with missing values as "nan" (as pandas 2 does), on any pandas version."""
    return s.astype(object).where(s.notna(), "nan").astype(str)


def load_inputs(raw_dir: str | Path = "data/raw") -> pd.DataFrame:
    """Read only the raw columns the graph needs, merge, and add the node keys."""
    raw_dir = Path(raw_dir)
    tx = pd.read_csv(raw_dir / "train_transaction.csv", usecols=TRANSACTION_COLS)
    ident = pd.read_csv(raw_dir / "train_identity.csv")
    ident.columns = [c.replace("-", "_") for c in ident.columns]   # test files use "id-31"
    df = tx.merge(ident[IDENTITY_COLS], on="TransactionID", how="left")
    return add_node_keys(df)


def add_node_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Card and device node keys, defined as in notebooks 02 and 04.

    card_key   = card1..card6 + D1n, where D1n = day - D1 (approximate card start day).
                 Missing D1 -> no card node.
    dev_family = DeviceInfo + browser family (id_31 without version numbers).
                 Missing DeviceInfo -> no device node.
    """
    out = df.copy()
    out["day"] = out["TransactionDT"] // DAY
    out["D1n"] = out["day"] - out["D1"]
    card_cols = ["card1", "card2", "card3", "card4", "card5", "card6", "D1n"]
    out["card_key"] = out[card_cols].apply(_as_str).agg("|".join, axis=1)
    out.loc[out["D1"].isna(), "card_key"] = pd.NA

    out["browser_family"] = (out["id_31"].str.replace(r"[\d\.]+", "", regex=True)
                             .str.replace(r"\s+", " ", regex=True).str.strip())
    out["dev_family"] = _as_str(out["DeviceInfo"]) + "|" + _as_str(out["browser_family"])
    out.loc[out["DeviceInfo"].isna(), "dev_family"] = pd.NA
    return out


# --------------------------------------------------------------------------- past-only helpers
def _sorted_by_key_time(g: pd.DataFrame, key: str):
    mask = g[key].notna().values
    codes = pd.factorize(g.loc[mask, key])[0].astype(np.int64)
    t = g.loc[mask, "TransactionDT"].values.astype(np.int64)
    order = np.lexsort((t, codes))                 # sort by key, then by time
    comp = codes[order] * 10**9 + t[order]         # one sortable number per row
    start = np.searchsorted(comp, codes[order] * 10**9)
    return mask, order, comp, start


def past_count(g: pd.DataFrame, key: str, window: int | None = None) -> np.ndarray:
    """Number of earlier transactions with the same value of `key`.

    window: in seconds (None = the whole history). Rows with a missing key get NaN.
    `g` must be sorted by (TransactionDT, TransactionID).
    """
    out = np.full(len(g), np.nan)
    mask, order, comp, start = _sorted_by_key_time(g, key)
    lower = start if window is None else np.searchsorted(comp, comp - window)
    counts = np.empty(len(comp))
    counts[order] = np.arange(len(comp)) - lower
    out[mask] = counts
    return out


def past_sum(g: pd.DataFrame, key: str, values, window: int | None = None) -> np.ndarray:
    """Sum of `values` over earlier transactions with the same value of `key`."""
    out = np.full(len(g), np.nan)
    mask, order, comp, start = _sorted_by_key_time(g, key)
    v = np.nan_to_num(np.asarray(values, dtype=float)[mask])
    lower = start if window is None else np.searchsorted(comp, comp - window)
    csum = np.concatenate([[0.0], np.cumsum(v[order])])
    res = np.empty(len(comp))
    res[order] = csum[np.arange(len(comp))] - csum[lower]
    out[mask] = res
    return out


def past_sum_lagged(g: pd.DataFrame, key: str, values, lag: int) -> np.ndarray:
    """Sum of `values` over transactions with the same `key` that happened more than
    `lag` seconds before the current one (used for labels: chargeback delay)."""
    out = np.full(len(g), np.nan)
    mask, order, comp, start = _sorted_by_key_time(g, key)
    v = np.nan_to_num(np.asarray(values, dtype=float)[mask])
    end = np.maximum(np.searchsorted(comp, comp - lag), start)  # first event at or after t - lag
    csum = np.concatenate([[0.0], np.cumsum(v[order])])
    res = np.empty(len(comp))
    res[order] = csum[end] - csum[start]
    out[mask] = res
    return out


# --------------------------------------------------------------------------- feature groups
def card_features(g: pd.DataFrame) -> pd.DataFrame:
    """Card activity (1-3) and card links to devices, e-mail and address (4-5)."""
    f = pd.DataFrame(index=g.index)
    f["card_txn_all"] = past_count(g, "card_key")
    f["card_txn_24h"] = past_count(g, "card_key", DAY)
    f["card_txn_7d"] = past_count(g, "card_key", 7 * DAY)
    f["card_hours_since_prev"] = g.groupby("card_key")["TransactionDT"].diff() / 3600
    prev_sum = g.groupby("card_key")["TransactionAmt"].cumsum() - g["TransactionAmt"]
    f["card_amt_ratio"] = g["TransactionAmt"] / (prev_sum / f["card_txn_all"])

    card_known = g["card_key"].notna()
    for other, name in [("dev_family", "dev"), ("P_emaildomain", "email"), ("addr1", "addr1")]:
        m = card_known & g[other].notna()
        first = pd.Series(0.0, index=g.index)
        first[m] = (~g.loc[m].duplicated(["card_key", other])).astype(float)
        f[f"card_new_{name}"] = first.where(m)
        f[f"card_n_{name}_before"] = (first.groupby(g["card_key"]).cumsum() - first).where(card_known)

    # device switch: current device differs from the card's last known device
    last_dev = (g.assign(_d=g.groupby("card_key")["dev_family"].ffill())
                .groupby("card_key")["_d"].shift())
    switch = (g["dev_family"].notna() & last_dev.notna() & (g["dev_family"] != last_dev)).astype(float)
    f["card_dev_switch"] = switch.where(card_known & g["dev_family"].notna())
    f["card_dev_switches_24h"] = past_sum(g, "card_key", switch, DAY)
    return f


def device_features(g: pd.DataFrame, card_new_dev: pd.Series, card_txn_all: pd.Series) -> pd.DataFrame:
    """Device activity (6), cards arriving on the device (7) and brand-new cards (8)."""
    f = pd.DataFrame(index=g.index)
    f["dev_txn_all"] = past_count(g, "dev_family")
    f["dev_txn_24h"] = past_count(g, "dev_family", DAY)
    pair_first = card_new_dev.fillna(0)            # first time this card is seen on this device
    f["dev_n_cards_before"] = past_sum(g, "dev_family", pair_first)
    f["dev_new_cards_24h"] = past_sum(g, "dev_family", pair_first, DAY)
    f["dev_new_cards_7d"] = past_sum(g, "dev_family", pair_first, 7 * DAY)
    card_first_ever = (card_txn_all == 0).astype(float)
    f["dev_brand_new_cards_7d"] = past_sum(g, "dev_family", card_first_ever, 7 * DAY)
    return f


def large_devices(g: pd.DataFrame, fit: np.ndarray, max_txn: int = 100) -> set:
    """Device nodes with more than `max_txn` transactions in the fit period.
    They stay ordinary nodes in all other features but do not link cards into components."""
    sizes = g.loc[fit, "dev_family"].value_counts()
    return set(sizes[sizes > max_txn].index)


def component_sizes(g: pd.DataFrame, big_devices: set) -> tuple[np.ndarray, dict, dict]:
    """Feature 9: number of cards in the card's connected component at transaction time.

    Incremental union-find in time order; cards are linked through device nodes that
    are not in `big_devices`. Returns (feature, parent, n_cards) so the final components
    can be checked against NetworkX.
    """
    parent, n_cards = {}, {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if n_cards[ra] < n_cards[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            n_cards[ra] += n_cards[rb]

    comp = np.full(len(g), np.nan)
    cards, devs = g["card_key"].values, g["dev_family"].values
    for i in range(len(g)):
        c = cards[i]
        if not isinstance(c, str):
            continue
        ck = ("card", c)
        if ck not in parent:
            parent[ck], n_cards[ck] = ck, 1
        dv = devs[i]
        if isinstance(dv, str) and dv not in big_devices:
            dk = ("dev", dv)
            if dk not in parent:
                parent[dk], n_cards[dk] = dk, 0
            union(ck, dk)
        comp[i] = n_cards[find(ck)]
    return comp, parent, n_cards


def risk_features(g: pd.DataFrame, p: float, lag: int, m: float = 20) -> pd.DataFrame:
    """Label-based features (10-11), using only labels older than `lag` seconds.

    dev_n_labeled     labelled transactions of *other* cards on the device
    dev_risk          (frauds + m*p) / (labelled + m), other cards only
    dev_flagged_cards other cards on the device already known as fraud cards
                      (a card is known `lag` seconds after its first fraud, in any product)
    """
    f = pd.DataFrame(index=g.index)
    dev_known = g["dev_family"].notna()
    both = dev_known & g["card_key"].notna()
    pair_key = (g["dev_family"] + "||" + g["card_key"]).where(both)
    gp = g.assign(pair_key=pair_key)

    y = g["isFraud"].astype(float)
    ones = np.ones(len(g))
    dev_frauds = past_sum_lagged(gp, "dev_family", y, lag)
    dev_n = past_sum_lagged(gp, "dev_family", ones, lag)
    own_frauds = np.nan_to_num(past_sum_lagged(gp, "pair_key", y, lag))
    own_n = np.nan_to_num(past_sum_lagged(gp, "pair_key", ones, lag))
    f["dev_n_labeled"] = dev_n - own_n
    f["dev_risk"] = (dev_frauds - own_frauds + m * p) / (f["dev_n_labeled"] + m)

    # when does each card become a "known fraud card"? `lag` after its first fraud
    first_fraud = g.loc[g["isFraud"] == 1].groupby("card_key")["TransactionDT"].min()
    card_flag_t = g["card_key"].map(first_fraud) + lag          # NaN = never known

    # one event per (device, card) pair: counts once the card has arrived and is known
    pairs = gp[gp["pair_key"].notna()].drop_duplicates("pair_key")[["dev_family", "card_key", "TransactionDT"]]
    pairs["flag_t"] = pairs["card_key"].map(first_fraud) + lag
    ev = pairs.dropna(subset=["flag_t"])
    ev_time = np.maximum(ev["TransactionDT"].values, ev["flag_t"].values).astype(np.int64)

    cats = pd.Index(g["dev_family"].dropna().unique())
    ev_comp = np.sort(cats.get_indexer(ev["dev_family"]).astype(np.int64) * 10**9 + ev_time)
    tx_code = cats.get_indexer(g.loc[dev_known, "dev_family"]).astype(np.int64)
    tx_t = g.loc[dev_known, "TransactionDT"].values.astype(np.int64)
    count = np.searchsorted(ev_comp, tx_code * 10**9 + tx_t) - np.searchsorted(ev_comp, tx_code * 10**9)

    # remove the current card if it was counted (arrived earlier and already known)
    pair_first_t = gp.groupby("pair_key")["TransactionDT"].transform("min")
    own = ((pair_first_t < g["TransactionDT"]) & (card_flag_t < g["TransactionDT"])).astype(int)
    f["dev_flagged_cards"] = np.nan
    f.loc[dev_known, "dev_flagged_cards"] = count - own[dev_known].values
    return f


# --------------------------------------------------------------------------- main entry point
def compute_graph_features(df: pd.DataFrame, fit_mask, label_lag_days: float = 14,
                           m: float = 20, big_device_max_txn: int = 100):
    """Compute the 23 graph features for every row of `df`.

    Parameters
    ----------
    df : output of `load_inputs` / `add_node_keys` (all periods; the features of each
         transaction use only earlier transactions).
    fit_mask : boolean array or Series aligned with `df`: the rows from which `p` and the
         list of large devices are learned (training period; training + validation for the
         final model).
    label_lag_days : labels are used only for transactions older than this (default 14).
    m : smoothing weight of `dev_risk` (default 20).
    big_device_max_txn : devices with more transactions than this in the fit period do not
         link cards into components (default 100).

    Returns
    -------
    feats : DataFrame with `TransactionID` and the 23 columns of GRAPH_FEATURES, in time
            order (sorted by TransactionDT, TransactionID).
    info  : dict with the learned values: p, the large devices, and the parameters.
    """
    required = {"TransactionID", "TransactionDT", "TransactionAmt", "isFraud",
                "card_key", "dev_family", "P_emaildomain", "addr1"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"missing columns (use load_inputs/add_node_keys): {sorted(missing)}")

    fit_mask = np.asarray(fit_mask, dtype=bool)
    if len(fit_mask) != len(df):
        raise ValueError("fit_mask must have one value per row of df")

    g = (df.assign(_fit=fit_mask)
         .sort_values(["TransactionDT", "TransactionID"]).reset_index(drop=True))
    fit = g["_fit"].values
    lag = int(label_lag_days * DAY)

    f = card_features(g)
    f = f.join(device_features(g, f["card_new_dev"], f["card_txn_all"]))

    big = large_devices(g, fit, big_device_max_txn)
    f["comp_n_cards"], _, _ = component_sizes(g, big)

    p = g.loc[fit & g["dev_family"].notna().values, "isFraud"].mean()
    f = f.join(risk_features(g, p, lag, m))

    feats = pd.concat([g[["TransactionID"]], f[GRAPH_FEATURES]], axis=1)
    info = {"p": float(p), "large_devices": big, "n_large_devices": len(big),
            "label_lag_days": label_lag_days, "m": m, "big_device_max_txn": big_device_max_txn,
            "n_fit_rows": int(fit.sum())}
    return feats, info
