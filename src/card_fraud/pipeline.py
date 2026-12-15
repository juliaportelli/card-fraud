"""Load the data and build the features once, the same way for every command."""

import logging
from dataclasses import dataclass

import pandas as pd

from card_fraud.data import get_raw, load_reference_tables, load_window
from card_fraud.features import BASE, VELOCITY, build_features
from card_fraud.splits import chronological_masks, file_sha256

logger = logging.getLogger(__name__)

# The model variants a run can train. "velocity" is the given model (19
# features); "base" is the simpler model the gate compares it with;
# "no-credit-limit" drops the card attribute that can act as a card
# identifier (notebook Trap 1, task C1).
VARIANTS = {
    "velocity": BASE + VELOCITY,
    "base": list(BASE),
    "no-credit-limit": [c for c in BASE + VELOCITY if c != "credit_limit"],
}

RAW_FILES = ["transactions_data.csv", "train_fraud_labels.json"]


@dataclass
class Prepared:
    tx: pd.DataFrame
    cards: pd.DataFrame
    X: pd.DataFrame
    y: pd.Series
    masks: dict


def load_dataset(config: dict):
    """Transactions in the window (cached as parquet) and the cards table."""
    paths, dates = config["paths"], config["data"]
    tx = load_window(
        raw_dir=paths["raw_dir"],
        processed_dir=paths["processed_dir"],
        window_start=dates["window_start"],
        window_end=dates["window_end"],
    )
    cards, _users, _mcc = load_reference_tables(paths["raw_dir"])
    return tx, cards


def prepare(config: dict, features: bool = True) -> Prepared:
    """The window, the 19 features, the labels and the three splits."""
    tx, cards = load_dataset(config)
    y = tx["is_fraud"]
    X = build_features(tx, cards) if features else None
    masks = chronological_masks(tx, y, config)
    logger.info(
        "Training %d | validation %d | holdout %d labelled rows",
        masks["train"].sum(), masks["valid"].sum(), masks["holdout"].sum(),
    )
    return Prepared(tx=tx, cards=cards, X=X, y=y, masks=masks)


def data_fingerprints(config: dict) -> dict:
    """SHA-256 of the raw files the model learns from (cf. evidence/dataset_checksums.txt)."""
    return {
        name: file_sha256(get_raw(name, config["paths"]["raw_dir"]))
        for name in RAW_FILES
    }


def feature_schema(X: pd.DataFrame, columns: list[str]) -> dict:
    """dtype and categories of each model input, as the API validates them."""
    schema = {}
    for col in columns:
        if isinstance(X[col].dtype, pd.CategoricalDtype):
            schema[col] = {
                "dtype": "category",
                "categories": [str(c) for c in X[col].cat.categories],
            }
        else:
            schema[col] = {"dtype": str(X[col].dtype), "categories": None}
    return schema
