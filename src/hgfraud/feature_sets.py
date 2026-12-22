"""The feature matrix of each of the four models.

    model 1  raw base                               59 columns
    model 2  raw base + Vesta (C, D, M, V)         436 columns
    model 3  raw base + graph features              82 columns
    model 4  raw base + Vesta + graph features     459 columns

The models differ only in these column groups; rows, encoding and row order are the same.

Rules
-----
- The raw base holds raw columns and features computed from the transaction's own row.
  Nothing engineered by Vesta and nothing that needs other transactions.
- Category lists and the "rare" grouping are learned on `fit_mask` only: the training
  period in the main run, training + validation in the final run (as in `graph_features`).
- `TransactionID`, `TransactionDT`, `isFraud`, `split`, `day`, `product_group` and the node
  keys never enter a feature matrix (`check_matrix` raises if they do).
- The test period is loaded only when asked for explicitly: `splits=("test",)`.

Usage
-----
>>> from hgfraud.feature_sets import load_model_data
>>> X, y, meta = load_model_data(3, "../data/processed")       # train + validation
>>> is_train = meta["split"].eq("train")
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from hgfraud.graph_features import DAY, GRAPH_FEATURES

# --------------------------------------------------------------------------- column groups
RAW_BASE = (["TransactionAmt", "ProductCD"]
            + [f"card{i}" for i in range(1, 7)]
            + ["addr1", "addr2", "dist1", "dist2", "P_emaildomain", "R_emaildomain"]
            + [f"id_{i:02d}" for i in range(1, 39)]
            + ["DeviceType", "DeviceInfo"]
            + ["hour", "dow", "browser_family", "os_family", "amt_decimals"])
VESTA_CDM = ([f"C{i}" for i in range(1, 15)] + [f"D{i}" for i in range(1, 16)]
             + [f"M{i}" for i in range(1, 10)])
VESTA_V = [f"V{i}" for i in range(1, 340)]

MODEL_GROUPS = {
    1: (RAW_BASE,),
    2: (RAW_BASE, VESTA_CDM, VESTA_V),
    3: (RAW_BASE, GRAPH_FEATURES),
    4: (RAW_BASE, VESTA_CDM, VESTA_V, GRAPH_FEATURES),
}
MODEL_NAMES = {1: "raw base", 2: "base + Vesta", 3: "base + graph", 4: "base + Vesta + graph"}
N_COLUMNS = {1: 59, 2: 436, 3: 82, 4: 459}

FORBIDDEN = {"TransactionID", "TransactionDT", "isFraud", "split", "day", "D1n", "product_group",
             "card_key", "device_key", "dev_family"}

# Text columns (encoded as categories). Numeric ID columns (card1, addr1, ...) stay numeric.
TEXT_COLS = (["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"]
             + [f"M{i}" for i in range(1, 10)]
             + ["id_12", "id_15", "id_16", "id_23", "id_27", "id_28", "id_29", "id_30", "id_31",
                "id_33", "id_34", "id_35", "id_36", "id_37", "id_38"]
             + ["DeviceType", "DeviceInfo", "browser_family", "os_family"])
RARE_COLS = ["DeviceInfo", "id_31", "id_33", "id_30", "browser_family", "os_family"]

META_COLS = ["TransactionID", "split", "product_group", "day"]


def model_columns(model: int) -> list[str]:
    """The feature columns of a model (1-4), in a fixed order."""
    if model not in MODEL_GROUPS:
        raise ValueError(f"model must be 1, 2, 3 or 4, got {model!r}")
    return [c for group in MODEL_GROUPS[model] for c in group]


# --------------------------------------------------------------------------- building the base
def load_base_inputs(raw_dir: str | Path = "data/raw") -> pd.DataFrame:
    """Raw transaction columns (without V1-V339) merged with the identity table."""
    raw_dir = Path(raw_dir)
    v = set(VESTA_V)
    tx = pd.read_csv(raw_dir / "train_transaction.csv", usecols=lambda c: c not in v)
    ident = pd.read_csv(raw_dir / "train_identity.csv")
    ident.columns = [c.replace("-", "_") for c in ident.columns]
    return tx.merge(ident, on="TransactionID", how="left", validate="one_to_one")


def add_row_features(df: pd.DataFrame) -> pd.DataFrame:
    """The five derived base features; each uses only the transaction's own row."""
    out = df.copy()
    out["hour"] = (out["TransactionDT"] % DAY) // 3600
    out["dow"] = (out["TransactionDT"] // DAY) % 7
    out["browser_family"] = (out["id_31"].str.replace(r"[\d\.]+", "", regex=True)
                             .str.replace(r"\s+", " ", regex=True).str.strip())
    out["os_family"] = (out["id_30"].str.replace(r"[\d\._]+", "", regex=True)
                        .str.replace(r"\s+", " ", regex=True).str.strip())
    milli = (out["TransactionAmt"] * 1000).round().astype("int64")
    out["amt_decimals"] = sum((milli % k != 0).astype("int8") for k in (1000, 100, 10)).astype("int8")
    return out


def encode_categories(df: pd.DataFrame, fit_mask, min_count: int = 20) -> pd.DataFrame:
    """Encode the text columns as categories learned on the `fit_mask` rows only.

    In RARE_COLS, values with fewer than `min_count` fit rows (or unseen there) become
    "rare". In the other text columns, unseen values become missing.
    """
    fit = np.asarray(fit_mask, dtype=bool)
    if len(fit) != len(df):
        raise ValueError("fit_mask must have one value per row of df")
    out = df.copy()
    for c in TEXT_COLS:
        s = out[c].astype(object)
        if c in RARE_COLS:
            counts = s[fit].value_counts()
            s = s.where(s.isin(counts[counts >= min_count].index) | s.isna(), "rare")
        cats = set(s[fit].dropna().unique())
        if c in RARE_COLS:
            cats.add("rare")          # also when no fit value is rare: unseen values need it
        cats = sorted(cats)
        out[c] = pd.Categorical(s.where(s.isin(cats)), categories=cats)
    return out


def build_base(raw: pd.DataFrame, fit_mask, min_count: int = 20) -> pd.DataFrame:
    """TransactionID, isFraud, the 59 raw-base columns and the 38 C/D/M columns.

    raw: output of `load_base_inputs`. With `fit_mask` = training period this reproduces
    data/processed/base_features.parquet (notebook 03), apart from `split`/`product_group`.
    """
    df = add_row_features(raw)[["TransactionID", "isFraud"] + RAW_BASE + VESTA_CDM]
    return encode_categories(df, fit_mask, min_count)


def build_v_features(raw_dir: str | Path, out_path: str | Path, chunksize: int = 50_000) -> None:
    """Save V1-V339 (unchanged, as float32) to parquet, in chunks to keep memory low."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_path = Path(out_path)
    tmp = out_path.with_name(out_path.name + ".tmp")     # never leave a half-written file
    writer = None
    try:
        for chunk in pd.read_csv(Path(raw_dir) / "train_transaction.csv", chunksize=chunksize,
                                 usecols=["TransactionID"] + VESTA_V,
                                 dtype={c: "float32" for c in VESTA_V}):
            t = pa.Table.from_pandas(chunk[["TransactionID"] + VESTA_V], preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(tmp, t.schema)
            writer.write_table(t)
    finally:
        if writer is not None:
            writer.close()
    tmp.replace(out_path)


# --------------------------------------------------------------------------- loading a model
def _read_aligned(path: Path, columns: list[str], ids: pd.Series, batch: int = 40) -> pd.DataFrame:
    """Read `columns` for the transactions in `ids`, in the order of `ids`.
    (The files are not all saved in the same row order, so rows are matched by ID.)
    Numeric columns become float32. Columns are read in batches to keep memory low."""
    index = pd.Index(pd.read_parquet(path, columns=["TransactionID"])["TransactionID"])
    if not index.is_unique:
        raise ValueError(f"duplicate TransactionID in {path.name}")
    pos = index.get_indexer(ids)
    if (pos < 0).any():
        raise ValueError(f"{(pos < 0).sum()} transactions are missing from {path.name}")
    numeric = [c for c in columns if c not in TEXT_COLS]
    text = [c for c in columns if c in TEXT_COLS]
    values = np.empty((len(ids), len(numeric)), dtype="float32", order="F")
    for i in range(0, len(numeric), batch):
        t = pd.read_parquet(path, columns=numeric[i:i + batch])
        for j, c in enumerate(t.columns, start=i):
            values[:, j] = t[c].to_numpy(dtype="float32", na_value=np.nan)[pos]
    out = pd.DataFrame(values, columns=numeric, copy=False)
    if text:
        t = pd.read_parquet(path, columns=text).take(pos).reset_index(drop=True)
        out = pd.concat([out, t], axis=1)[columns]
    return out


def check_matrix(X: pd.DataFrame, model: int) -> None:
    """Raise if X is not exactly the feature matrix of `model`."""
    bad = FORBIDDEN & set(X.columns)
    if bad:
        raise ValueError(f"forbidden columns in the feature matrix: {sorted(bad)}")
    if not X.columns.is_unique:
        raise ValueError("duplicate columns in the feature matrix")
    if list(X.columns) != model_columns(model) or X.shape[1] != N_COLUMNS[model]:
        raise ValueError(f"model {model} must have exactly its {N_COLUMNS[model]} columns")
    for c in X.columns:
        is_cat = isinstance(X[c].dtype, pd.CategoricalDtype)
        if is_cat != (c in TEXT_COLS):
            raise TypeError(f"{c}: unexpected dtype {X[c].dtype}")
        if not is_cat and np.isinf(X[c].to_numpy()).any():
            raise ValueError(f"{c}: infinite values")


def load_model_data(model: int, processed_dir: str | Path = "data/processed",
                    splits: tuple[str, ...] = ("train", "val"),
                    base_file: str = "base_features.parquet",
                    graph_file: str = "graph_features.parquet",
                    v_file: str = "v_features.parquet"):
    """The feature matrix, labels and row information of one model.

    splits : periods to load. The default leaves the test period out.
    base_file, graph_file : pass the files built with `fit_mask` = training + validation
        for the final run.

    Returns
    -------
    X    : the model's columns (numeric as float32, text as category)
    y    : isFraud
    meta : TransactionID, split, product_group, day (for evaluation only, never as features)
    All three have the same rows in the same order, for every model.
    """
    if isinstance(splits, str):
        splits = (splits,)
    unknown = set(splits) - {"train", "val", "test"}
    if unknown or not splits:
        raise ValueError(f"splits must be taken from train, val, test; got {splits!r}")
    columns = model_columns(model)
    d = Path(processed_dir)

    meta = pd.read_parquet(d / "split_and_keys.parquet", columns=META_COLS)
    meta["split"] = meta["split"].astype(str)
    meta["product_group"] = meta["product_group"].astype(str)
    meta = (meta[meta["split"].isin(splits)].sort_values(["day", "TransactionID"])
            .reset_index(drop=True))
    ids = meta["TransactionID"]

    base_cols = [c for c in columns if c in set(RAW_BASE + VESTA_CDM)]
    base = _read_aligned(d / base_file, ["isFraud"] + base_cols, ids)
    y = base.pop("isFraud").astype("int8")
    parts = [base]
    if model in (2, 4):
        parts.append(_read_aligned(d / v_file, VESTA_V, ids))
    if model in (3, 4):
        parts.append(_read_aligned(d / graph_file, GRAPH_FEATURES, ids))

    X = pd.concat(parts, axis=1)
    check_matrix(X, model)
    return X, y, meta
