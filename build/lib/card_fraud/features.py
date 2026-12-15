"""The given model's 19 features (Task 02 notebook, Section 3).

The base features are built by two small functions, ``transaction_features``
and ``card_features``, which are used both by ``build_features`` (training)
and by the API (serving). Training and serving therefore derive
``log_abs_amount``, ``is_refund``, ``hour``, ``dow``, ``has_error`` and the
mapped categories with the same code, so they cannot drift apart.

The velocity features need the card's history. Offline they are computed by
``build_features``; in production they would come from a feature store, so
the API receives them as inputs.
"""

import numpy as np
import pandas as pd


BASE = [
    "amount",
    "log_abs_amount",
    "is_refund",
    "hour",
    "dow",
    "use_chip",
    "mcc",
    "errors",
    "has_error",
    "merchant_state",
    "card_type",
    "card_brand",
    "has_chip",
    "credit_limit",
]

VELOCITY = [
    "secs_since_prev",
    "card_txn_count_prior",
    "amount_vs_card_mean_prior",
    "new_merchant_for_client",
    "n_24h_prior",
]

# Raw fields each base-feature function needs.
TRANSACTION_FIELDS = ["amount", "date", "use_chip", "mcc", "errors", "merchant_state"]
CARD_FIELDS = ["card_type", "card_brand", "has_chip", "credit_limit"]

# Columns that must never be model inputs (notebook Section 6, task C1):
# client attributes that fingerprint the client or are protected, and
# card_on_dark_web, which has no as-of date (leakage of unknown size).
FORBIDDEN_FEATURES = [
    "credit_score",
    "yearly_income",
    "total_debt",
    "current_age",
    "gender",
    "card_on_dark_web",
]


def transaction_features(tx: pd.DataFrame) -> pd.DataFrame:
    """Base features from the transaction itself (notebook code, unchanged)."""
    X = pd.DataFrame(index=tx.index)
    X["amount"] = tx.amount
    X["log_abs_amount"] = np.log1p(tx.amount.abs())
    X["is_refund"] = (tx.amount < 0).astype(int)
    X["hour"] = tx.date.dt.hour
    X["dow"] = tx.date.dt.dayofweek
    X["use_chip"] = tx.use_chip.astype("category")
    X["mcc"] = tx.mcc.astype("category")
    X["errors"] = tx.errors.replace("", "none").astype("category")
    X["has_error"] = (X.errors != "none").astype(int)
    X["merchant_state"] = (
        tx.merchant_state
        .replace("", "online/none")
        .astype("category")
    )
    return X


def card_features(card: pd.DataFrame) -> pd.DataFrame:
    """Base features from the card's static record (notebook code, unchanged).

    ``card`` holds the raw cards-table values for each transaction's card,
    aligned with the transactions' index.
    """
    X = pd.DataFrame(index=card.index)
    X["card_type"] = card.card_type.astype("category")
    X["card_brand"] = card.card_brand.astype("category")
    X["has_chip"] = card.has_chip.map({"YES": 1, "NO": 0})
    X["credit_limit"] = card.credit_limit
    return X


def build_features(
    tx: pd.DataFrame,
    cards: pd.DataFrame,
) -> pd.DataFrame:
    """Reproduce the lecturer's original 19 features.

    Requires transactions in their original card/date order.
    """
    # ---- base ----
    card = pd.DataFrame(
        {col: tx.card_id.map(cards[col]) for col in CARD_FIELDS},
        index=tx.index,
    )
    X = pd.concat(
        [transaction_features(tx), card_features(card)], axis=1
    )[BASE]

    # ---- velocity (tx is sorted by card_id, date) ----
    g = tx.groupby("card_id", sort=False)

    X["secs_since_prev"] = (
        g.date.diff().dt.total_seconds().fillna(1e7)
    )
    X["card_txn_count_prior"] = g.cumcount()

    prior_sum = g.amount.cumsum() - tx.amount

    X["amount_vs_card_mean_prior"] = (
        tx.amount.abs()
        / (
            prior_sum.abs()
            / X.card_txn_count_prior.clip(lower=1)
            + 1
        )
    )

    first_seen = (
        tx.groupby(["client_id", "merchant_id"], sort=False)
        .date.transform("min")
    )
    X["new_merchant_for_client"] = (
        tx.date == first_seen
    ).astype(int)

    # Transactions in the previous 24 hours on this card
    secs = (
        tx.date.values
        .astype("datetime64[s]")
        .astype(np.int64)
    )
    card_ids = tx.card_id.values
    n24 = np.zeros(len(tx))

    starts = np.r_[
        0,
        np.flatnonzero(card_ids[1:] != card_ids[:-1]) + 1,
        len(tx),
    ]

    for s, e in zip(starts[:-1], starts[1:]):
        ts = secs[s:e]
        n24[s:e] = (
            np.arange(e - s)
            - np.searchsorted(ts, ts - 86400, side="left")
        )

    X["n_24h_prior"] = n24

    return X


def merchant_region(merchant_state: str) -> str:
    """Monitoring label: online, US (two-letter state) or foreign merchant.

    Same rule as the notebook's regime table (Section 2).
    """
    if merchant_state in ("", "online/none"):
        return "online"
    if len(merchant_state) == 2:
        return "us"
    return "foreign"
