"""Tests for hgfraud.feature_sets, on small synthetic data.

Run from the project folder:  pytest
"""

import numpy as np
import pandas as pd
import pytest

from hgfraud.feature_sets import (FORBIDDEN, N_COLUMNS, RARE_COLS, RAW_BASE, TEXT_COLS, VESTA_CDM,
                                  VESTA_V, add_row_features, build_base, build_v_features,
                                  check_matrix, load_base_inputs, load_model_data, model_columns)
from hgfraud.graph_features import DAY, GRAPH_FEATURES

N = 300


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """Raw CSVs and processed files; the files are saved in different row orders."""
    raw, proc = tmp_path_factory.mktemp("raw"), tmp_path_factory.mktemp("processed")
    rng = np.random.default_rng(0)
    derived = {"hour", "dow", "browser_family", "os_family", "amt_decimals"}
    ids = np.arange(1000, 1000 + N)
    tx = {"TransactionID": ids, "isFraud": rng.integers(0, 2, N),
          "TransactionDT": np.sort(rng.integers(DAY, 183 * DAY, N))}
    ident = {"TransactionID": ids}
    for c in [c for c in RAW_BASE if c not in derived] + VESTA_CDM + VESTA_V:
        target = ident if c.startswith(("id_", "Device")) else tx
        values = rng.choice(["a 1.0", "b 2.0"], N) if c in TEXT_COLS else rng.integers(1, 99, N) / 4
        target[c] = values
    tx["V1"] = ids                                      # lets us check the row alignment
    tx, ident = pd.DataFrame(tx), pd.DataFrame(ident)
    tx.to_csv(raw / "train_transaction.csv", index=False)
    ident[::2].rename(columns=lambda c: c.replace("id_", "id-")).to_csv(
        raw / "train_identity.csv", index=False)

    day = tx["TransactionDT"] // DAY
    keys = pd.DataFrame({"TransactionID": tx["TransactionID"], "day": day,
                         "split": pd.cut(day, [0, 109, 145, 182], labels=["train", "val", "test"]),
                         "product_group": "C", "card_key": "k", "device_key": "k"})
    keys.to_parquet(proc / "split_and_keys.parquet", index=False)
    base = build_base(load_base_inputs(raw), keys["split"].eq("train"))
    base.sample(frac=1, random_state=1).to_parquet(proc / "base_features.parquet", index=False)
    build_v_features(raw, proc / "v_features.parquet", chunksize=70)
    graph = pd.DataFrame(rng.random((N, len(GRAPH_FEATURES))), columns=GRAPH_FEATURES)
    graph["card_txn_all"] = tx["TransactionID"]
    graph.insert(0, "TransactionID", tx["TransactionID"])
    graph.sample(frac=1, random_state=2).to_parquet(proc / "graph_features.parquet", index=False)
    return proc, tx, keys


# ------------------------------------------------------------------ columns
def test_column_counts_and_no_forbidden_columns():
    for model, n in {1: 59, 2: 436, 3: 82, 4: 459}.items():
        cols = model_columns(model)
        assert len(cols) == len(set(cols)) == n == N_COLUMNS[model]
        assert not FORBIDDEN & set(cols)


def test_models_differ_only_in_the_added_groups():
    m = {k: set(model_columns(k)) for k in (1, 2, 3, 4)}
    assert m[2] - m[1] == set(VESTA_CDM + VESTA_V)
    assert m[3] - m[1] == set(GRAPH_FEATURES)
    assert m[4] == m[2] | m[3] and m[2] & m[3] == m[1]


def test_check_matrix_rejects_wrong_matrices(data):
    X, _, _ = load_model_data(1, data[0])
    with pytest.raises(ValueError, match="forbidden"):
        check_matrix(X.assign(TransactionDT=1.0), 1)
    with pytest.raises(ValueError, match="exactly"):
        check_matrix(X.drop(columns="card1"), 1)
    with pytest.raises(ValueError, match="infinite"):
        check_matrix(X.assign(card1=np.inf), 1)


# ------------------------------------------------------------------ rows
def test_rows_are_matched_by_transaction_id(data):
    proc, tx, _ = data
    X, y, meta = load_model_data(4, proc)
    ids = meta["TransactionID"].to_numpy()
    raw = tx.set_index("TransactionID").loc[ids]
    assert (X["V1"].to_numpy() == ids).all()                       # Vesta file
    assert (X["card_txn_all"].to_numpy() == ids).all()             # graph file
    assert (X["card1"].to_numpy() == raw["card1"].to_numpy()).all()  # base file
    assert (y.to_numpy() == raw["isFraud"].to_numpy()).all()


def test_all_models_get_the_same_rows_and_base_values(data):
    X1, y1, meta1 = load_model_data(1, data[0])
    for model in (2, 3, 4):
        X, y, meta = load_model_data(model, data[0])
        pd.testing.assert_frame_equal(X[RAW_BASE], X1)
        pd.testing.assert_series_equal(y, y1)
        pd.testing.assert_frame_equal(meta, meta1)


def test_test_period_is_loaded_only_on_request(data):
    proc, _, keys = data
    assert set(load_model_data(1, proc)[2]["split"]) == {"train", "val"}
    meta = load_model_data(1, proc, splits=("test",))[2]
    assert set(meta["split"]) == {"test"} and len(meta) == keys["split"].eq("test").sum()
    with pytest.raises(ValueError):
        load_model_data(1, proc, splits=("holdout",))


# ------------------------------------------------------------------ encoding
def raw_rows(id_31, card4):
    n = len(id_31)
    df = pd.DataFrame({c: np.ones(n) for c in RAW_BASE + VESTA_CDM if c not in TEXT_COLS})
    for c in TEXT_COLS:
        df[c] = "x"
    df["id_31"], df["card4"] = id_31, card4
    df["TransactionID"], df["isFraud"], df["TransactionDT"] = np.arange(n), 0, DAY
    return df


def test_categories_are_learned_on_the_fit_rows_only():
    # 25 fit rows with chrome 60, 5 with chrome 61; later 30 rows with the new chrome 70
    df = raw_rows(["chrome 60.0"] * 25 + ["chrome 61.0"] * 5 + ["chrome 70.0"] * 30,
                  ["visa"] * 30 + ["new network"] * 30)
    fit = np.arange(60) < 30
    a = build_base(df, fit)
    assert list(a["id_31"].cat.categories) == ["chrome 60.0", "rare"]
    assert (a["id_31"][25:] == "rare").all()                 # infrequent or unseen -> rare
    assert a["card4"][30:].isna().all()                      # unseen in other columns -> missing
    b = build_base(df, np.ones(60, bool))                    # final run: refit on all fit rows
    assert list(b["id_31"].cat.categories) == ["chrome 60.0", "chrome 70.0", "rare"]
    # rows after the fit period cannot change the encoding of the fit rows
    c = build_base(df[:30], fit[:30])
    pd.testing.assert_frame_equal(a[:30], c)


def test_unseen_versions_are_rare_even_if_no_fit_value_is_rare():
    df = raw_rows(["chrome 60.0"] * 30 + ["chrome 70.0"] * 5, ["visa"] * 35)
    out = build_base(df, np.arange(35) < 30)
    assert (out["id_31"][30:] == "rare").all()


def test_missing_values_stay_missing():
    df = raw_rows(["chrome 60.0"] * 25 + [None] * 5, ["visa"] * 29 + [None])
    out = build_base(df, np.ones(30, bool))
    assert out["id_31"].isna().sum() == 5 and out["browser_family"].isna().sum() == 5
    assert out["card4"].isna().sum() == 1


def test_row_features():
    df = raw_rows(["mobile safari 11.0"] * 4, ["visa"] * 4)
    df["TransactionAmt"] = [117.0, 49.5, 49.95, 30.858]
    df["TransactionDT"] = [DAY, 8 * DAY + 3600, 9 * DAY - 1, 2 * DAY]
    out = add_row_features(df)
    assert list(out["amt_decimals"]) == [0, 1, 2, 3]
    assert list(out["hour"]) == [0, 1, 23, 0] and list(out["dow"]) == [1, 1, 1, 2]
    assert set(out["browser_family"]) == {"mobile safari"}


def test_rare_columns_are_text_columns():
    assert set(RARE_COLS) <= set(TEXT_COLS) and len(TEXT_COLS) == 33
