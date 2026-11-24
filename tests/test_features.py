
import pandas as pd

from card_fraud.features import build_features


def test_velocity_features_use_previous_transactions():
    tx = pd.DataFrame({
        "id": [1, 2, 3],
        "card_id": [10, 10, 10],
        "client_id": [20, 20, 20],
        "merchant_id": [30, 30, 31],
        "date": pd.to_datetime([
            "2015-01-01 10:00:00",
            "2015-01-01 11:00:00",
            "2015-01-01 12:00:00",
        ]),
        "amount": [50.0, -20.0, 30.0],
        "use_chip": ["Chip Transaction"] * 3,
        "mcc": ["5411"] * 3,
        "errors": [""] * 3,
        "merchant_state": [""] * 3,
    })

    cards = pd.DataFrame({
        "card_type": ["Debit"],
        "card_brand": ["Visa"],
        "has_chip": ["YES"],
        "credit_limit": [1000.0],
    }, index=pd.Index([10], name="id"))

    features = build_features(tx, cards)

    assert features["card_txn_count_prior"].tolist() == [0, 1, 2]
    assert features["secs_since_prev"].tolist() == [
        10_000_000.0, 3600.0, 3600.0
    ]
    assert features["n_24h_prior"].tolist() == [0.0, 1.0, 2.0]
    assert features["is_refund"].tolist() == [0, 1, 0]
    assert features["new_merchant_for_client"].tolist() == [1, 0, 1]
