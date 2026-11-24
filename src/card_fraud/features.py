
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


def build_features(
    tx: pd.DataFrame,
    cards: pd.DataFrame,
) -> pd.DataFrame:
    """Reproduce the lecturer's original 19 features.

    Requires transactions in their original card/date order.
    """
    X = pd.DataFrame(index=tx.index)

    # ---- base ----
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
    X["card_type"] = (
        tx.card_id.map(cards.card_type).astype("category")
    )
    X["card_brand"] = (
        tx.card_id.map(cards.card_brand).astype("category")
    )
    X["has_chip"] = (
        tx.card_id.map(cards.has_chip).map({"YES": 1, "NO": 0})
    )
    X["credit_limit"] = tx.card_id.map(cards.credit_limit)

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
    card = tx.card_id.values
    n24 = np.zeros(len(tx))

    starts = np.r_[
        0,
        np.flatnonzero(card[1:] != card[:-1]) + 1,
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
