import pandas as pd

from card_fraud.data import parse_amounts, attach_fraud_labels


def test_missing_fraud_labels_are_preserved():
    labels = pd.Series({
        101: "Yes",
        102: "No",
    })

    ids = pd.Series([101, 102, 103])

    result = attach_fraud_labels(ids, labels)

    assert result.iloc[0] == 1
    assert result.iloc[1] == 0
    assert pd.isna(result.iloc[2])
    assert str(result.dtype) == "Int8"


def test_negative_amounts_are_preserved():
    amounts = pd.Series(["$25.50", "$-64.00", "$0.00"])

    result = parse_amounts(amounts)

    assert result.tolist() == [25.50, -64.00, 0.00]