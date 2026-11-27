"""Build /predict request bodies from the dataset.

Used by the replay traffic generator and the serving-consistency test, so
both send exactly what a caller in production would send: the raw
transaction, the card's raw record and the velocity features.
"""

import numpy as np
import pandas as pd

from card_fraud.features import CARD_FIELDS


def _plain(value):
    """numpy scalar -> plain Python value, for JSON."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def request_body(tx_row: pd.Series, card_row: pd.Series, X_row: pd.Series) -> dict:
    """One request body for one transaction.

    tx_row: a row of load_window's output; card_row: the card's row of the
    cards table from load_reference_tables; X_row: the transaction's row of
    build_features (only the velocity columns are used).
    """
    return {
        "transaction_id": str(int(tx_row["id"])),
        "transaction": {
            "amount": float(tx_row["amount"]),
            "timestamp": pd.Timestamp(tx_row["date"]).isoformat(),
            "use_chip": str(tx_row["use_chip"]),
            "mcc": str(tx_row["mcc"]),
            "errors": str(tx_row["errors"]),
            "merchant_state": str(tx_row["merchant_state"]),
        },
        "card": {col: _plain(card_row[col]) for col in CARD_FIELDS},
        "history": {
            "secs_since_prev": float(X_row["secs_since_prev"]),
            "card_txn_count_prior": int(X_row["card_txn_count_prior"]),
            "amount_vs_card_mean_prior": float(X_row["amount_vs_card_mean_prior"]),
            "new_merchant_for_client": int(X_row["new_merchant_for_client"]),
            "n_24h_prior": int(X_row["n_24h_prior"]),
        },
    }


def request_bodies(tx: pd.DataFrame, cards: pd.DataFrame, X: pd.DataFrame, index) -> list[dict]:
    """Request bodies for the transactions at ``index`` (labels of tx and X)."""
    return [
        request_body(tx.loc[i], cards.loc[tx.at[i, "card_id"]], X.loc[i])
        for i in index
    ]
