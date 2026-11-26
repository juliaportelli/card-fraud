import pandas as pd

from card_fraud.features import BASE, VELOCITY, build_features


def test_velocity_features_use_previous_transactions(tiny_tx, tiny_cards):
    features = build_features(tiny_tx, tiny_cards)

    assert features["card_txn_count_prior"].tolist() == [0, 1, 2]
    assert features["secs_since_prev"].tolist() == [
        10_000_000.0, 3600.0, 3600.0
    ]
    assert features["n_24h_prior"].tolist() == [0.0, 1.0, 2.0]
    assert features["is_refund"].tolist() == [0, 1, 0]
    assert features["new_merchant_for_client"].tolist() == [1, 0, 1]


def test_build_features_returns_the_19_features(tiny_tx, tiny_cards):
    features = build_features(tiny_tx, tiny_cards)

    assert list(features.columns) == BASE + VELOCITY
    assert len(features.columns) == 19


def test_build_features_does_not_modify_its_input(tiny_tx, tiny_cards):
    """Side-effect test: building features must not change tx or cards."""
    tx_before = tiny_tx.copy()
    cards_before = tiny_cards.copy()

    build_features(tiny_tx, tiny_cards)

    pd.testing.assert_frame_equal(tiny_tx, tx_before)
    pd.testing.assert_frame_equal(tiny_cards, cards_before)


def test_velocity_ignores_later_transactions(tiny_tx, tiny_cards):
    """As-of check: adding a later transaction leaves earlier rows unchanged."""
    before = build_features(tiny_tx, tiny_cards)

    later = tiny_tx.iloc[[2]].copy()
    later["id"] = 4
    later["date"] = pd.Timestamp("2015-01-01 13:00:00")
    extended = pd.concat([tiny_tx, later], ignore_index=True)

    after = build_features(extended, tiny_cards)

    pd.testing.assert_frame_equal(
        after.iloc[:3][VELOCITY],
        before[VELOCITY],
    )


def test_tied_timestamps_are_counted_in_input_order(tiny_cards):
    """Unlisted quirk: 60,477 rows share a card and timestamp.

    For tied rows the velocity features depend on which row comes first
    (evidence/feature_summary.json, tie_ordering_test). This pins the
    behaviour of the given code: the first tied row has no prior, the
    second counts the first as prior, with a gap of 0 seconds.
    """
    tx = pd.DataFrame({
        "id": [1, 2],
        "card_id": [10, 10],
        "client_id": [20, 20],
        "merchant_id": [30, 31],
        "date": pd.to_datetime(["2015-01-01 10:00:00"] * 2),
        "amount": [50.0, 30.0],
        "use_chip": ["Chip Transaction"] * 2,
        "mcc": ["5411"] * 2,
        "errors": [""] * 2,
        "merchant_state": [""] * 2,
    })

    features = build_features(tx, tiny_cards)

    assert features["card_txn_count_prior"].tolist() == [0, 1]
    assert features["secs_since_prev"].tolist() == [10_000_000.0, 0.0]
    assert features["n_24h_prior"].tolist() == [0.0, 1.0]


def test_card_date_sort_keeps_tied_rows_in_id_order():
    """Guard for load_window: sorting by card and date must be stable,

    so tied rows keep their original (transaction id) order and the
    velocity features are reproducible from run to run.
    """
    tx = pd.DataFrame({
        "id": [5, 1, 2, 3, 4],
        "card_id": [11, 10, 10, 10, 10],
        "date": pd.to_datetime([
            "2015-01-01 09:00:00",
            "2015-01-01 10:00:00",
            "2015-01-01 10:00:00",
            "2015-01-01 08:00:00",
            "2015-01-01 10:00:00",
        ]),
    })

    ordered = tx.sort_values(["card_id", "date"]).reset_index(drop=True)

    assert ordered["id"].tolist() == [3, 1, 2, 4, 5]
