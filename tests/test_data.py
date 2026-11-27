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

def test_card_secrets_are_never_loaded(tmp_path):
    """Card numbers, CVVs and expiry dates are excluded at read time, and the
    clients' exact location too (dataset card: PII)."""
    from card_fraud.data import load_reference_tables

    (tmp_path / "cards_data.csv").write_text(
        "id,client_id,card_brand,card_type,card_number,expires,cvv,has_chip,"
        "num_cards_issued,credit_limit,acct_open_date,year_pin_last_changed,"
        "card_on_dark_web\n"
        "1,7,Visa,Debit,4344676511950444,12/2022,623,YES,2,$24295,09/2002,2008,No\n"
    )
    (tmp_path / "users_data.csv").write_text(
        "id,current_age,retirement_age,birth_year,birth_month,gender,address,"
        "latitude,longitude,per_capita_income,yearly_income,total_debt,"
        "credit_score,num_credit_cards\n"
        "7,53,66,1966,11,Female,462 Rose Lane,34.15,-117.76,$29278,$59696,"
        "$127613,787,5\n"
    )
    (tmp_path / "mcc_codes.json").write_text('{"5411": "Grocery Stores"}')

    cards, users, mcc_names = load_reference_tables(tmp_path)

    assert {"card_number", "cvv", "expires"}.isdisjoint(cards.columns)
    assert {"address", "latitude", "longitude"}.isdisjoint(users.columns)
    assert cards.loc[1, "credit_limit"] == 24295.0
    assert mcc_names["5411"] == "Grocery Stores"
