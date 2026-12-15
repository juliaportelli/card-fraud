"""Validate the data before anything trains on it (Session 05, task C2).

A data contract on the loaded transaction window and the cards table, written
with pandera, plus checks on the split itself. Several checks turn the data
card's quirks (Entry 1) into rules, so that a change which silently breaks a
quirk fails here, loudly, before training:

- refunds keep their sign: a share of negative amounts must be present;
- unlabelled rows stay missing: about a third of rows have no label, and
  they must not be filled in as legitimate;
- card secrets are never loaded: card_number, cvv and expires must be absent.

Exit code 0 if every check passes, 1 otherwise.
"""

import logging
import os
import sys

import pandas as pd
import pandera.pandas as pa

from card_fraud.config import load_config
from card_fraud.data import CARD_SECRET_COLUMNS
from card_fraud.logging_setup import setup_logging
from card_fraud.splits import check_split, chronological_masks

logger = logging.getLogger(__name__)

USE_CHIP_VALUES = ["Swipe Transaction", "Chip Transaction", "Online Transaction"]

# Bounds on the quirks, from the Entry 1 data check: 4.90 % refunds and
# 33.0 % unlabelled rows in the 2015-2018 window. Wide enough for a
# different window, narrow enough to catch a sign or a label being lost.
REFUND_SHARE = (0.01, 0.10)
UNLABELLED_SHARE = (0.20, 0.45)


def _share_between(series_test, low, high, what):
    def check(df):
        share = float(series_test(df).mean())
        if not low <= share <= high:
            logger.error("%s share is %.4f, expected between %.2f and %.2f", what, share, low, high)
        return low <= share <= high
    return pa.Check(check, name=f"{what} share between {low} and {high}")


def transaction_schema(window_start: str, window_end: str,
                       refund_share=REFUND_SHARE, unlabelled_share=UNLABELLED_SHARE):
    """What a valid transaction window looks like."""
    return pa.DataFrameSchema(
        {
            "id": pa.Column("int64", unique=True),
            # Any datetime unit: the parquet cache stores ms, a fresh CSV read gives s.
            "date": pa.Column(
                None,
                [
                    pa.Check(lambda s: pd.api.types.is_datetime64_any_dtype(s),
                             element_wise=False, name="is a datetime"),
                    pa.Check.ge(pd.Timestamp(window_start)),
                    pa.Check.lt(pd.Timestamp(window_end)),
                ],
            ),
            "client_id": pa.Column("int64", pa.Check.ge(0)),
            "card_id": pa.Column("int64", pa.Check.ge(0)),
            "merchant_id": pa.Column("int64", pa.Check.ge(0)),
            "amount": pa.Column(
                float,
                pa.Check(lambda s: pd.Series(pd.notna(s) & (s.abs() < float("inf")), index=s.index),
                         name="finite"),
            ),
            "use_chip": pa.Column(str, pa.Check.isin(USE_CHIP_VALUES)),
            # MCC codes are 4 digits; codes below 1000 (e.g. 742) lose the leading zero.
            "mcc": pa.Column(str, pa.Check.str_matches(r"^\d{3,4}$")),
            "errors": pa.Column(str),
            "merchant_state": pa.Column(str),
            "is_fraud": pa.Column("Int8", pa.Check.isin([0, 1]), nullable=True),
        },
        checks=[
            _share_between(lambda df: df["amount"] < 0, *refund_share, "refund (negative amount)"),
            _share_between(lambda df: df["is_fraud"].isna(), *unlabelled_share, "unlabelled"),
        ],
        strict=False,
        coerce=False,
    )


def cards_schema():
    """The cards table: no secrets, a valid credit limit."""
    return pa.DataFrameSchema(
        {
            "card_type": pa.Column(str),
            "card_brand": pa.Column(str),
            "has_chip": pa.Column(str, pa.Check.isin(["YES", "NO"])),
            "credit_limit": pa.Column(float, pa.Check.ge(0)),
        },
        checks=[
            pa.Check(lambda df: not set(CARD_SECRET_COLUMNS) & set(df.columns),
                     name="card secrets never loaded"),
        ],
        strict=False,
    )


def validate_frames(tx: pd.DataFrame, cards: pd.DataFrame, config: dict, **bounds) -> list[str]:
    """Every problem found, as text. Empty list: the data is valid."""
    problems = []
    dates = config["data"]
    for name, schema, frame in [
        ("transactions", transaction_schema(dates["window_start"], dates["window_end"], **bounds), tx),
        ("cards", cards_schema(), cards),
    ]:
        try:
            schema.validate(frame, lazy=True)
            logger.info("%s: %d rows valid", name, len(frame))
        except pa.errors.SchemaErrors as err:
            cases = err.failure_cases
            logger.error("%s failed validation:\n%s", name, cases.head(20).to_string())
            problems.append(f"{name}: {len(cases)} failing check(s)")

    unknown_cards = int((~tx["card_id"].isin(cards.index)).sum())
    if unknown_cards:
        problems.append(f"{unknown_cards} transactions refer to a card missing from the cards table")

    if not problems:
        masks = chronological_masks(tx, tx["is_fraud"], config)
        problems += [f"split: {p}" for p in check_split(tx, masks, config)]
    return problems


def main():
    setup_logging(os.environ.get("LOG_LEVEL", "INFO"))
    config = load_config()
    try:
        from card_fraud.pipeline import load_dataset
        tx, cards = load_dataset(config)
    except Exception:
        logger.exception("Cannot validate: the data could not be loaded")
        sys.exit(1)

    problems = validate_frames(tx, cards, config)
    for problem in problems:
        logger.error("Validation failed: %s", problem)
    if not problems:
        logger.info("All data checks passed")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
