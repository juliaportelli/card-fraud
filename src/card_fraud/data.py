import json
import logging
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.csv as pc


logger = logging.getLogger(__name__)

KAGGLE_HANDLE = "computingvictor/transactions-fraud-datasets"


def parse_amounts(values: pd.Series) -> pd.Series:
    """Convert currency strings while preserving negative amounts."""
    return (
        values.astype(str)
        .str.replace("$", "", regex=False)
        .astype(float)
    )


def attach_fraud_labels(
    transaction_ids: pd.Series,
    labels: pd.Series,
) -> pd.Series:
    """Attach fraud labels without treating missing labels as legitimate."""
    return (
        transaction_ids
        .map(labels)
        .map({"Yes": 1, "No": 0})
        .astype("Int8")
    )

def get_raw(filename: str, raw_dir: Path) -> Path:
    """Return a local dataset file or download it from Kaggle."""
    local = raw_dir / filename

    if local.exists():
        return local

    import kagglehub
    return Path(
        kagglehub.dataset_download(KAGGLE_HANDLE, path=filename)
    )


def load_window(
    raw_dir: Path,
    processed_dir: Path,
    window_start: str,
    window_end: str,
) -> pd.DataFrame:
    """Load the original transaction window, preserving fraud labels."""
    processed_dir.mkdir(parents=True, exist_ok=True)

    cache = processed_dir / "fraud_2015_2018.parquet"

    if cache.exists():
        tx = pd.read_parquet(cache)
        logger.info("Loaded %d transactions from cache %s", len(tx), cache)
        return tx

    t = time.time()

    convert = pc.ConvertOptions(
        column_types={
            "zip": pa.string(),
            "mcc": pa.string(),
            "errors": pa.string(),
            "amount": pa.string(),
            "merchant_state": pa.string(),
        },
        auto_dict_encode=True,
    )

    tx = pc.read_csv(
        get_raw("transactions_data.csv", raw_dir),
        convert_options=convert,
    ).to_pandas()

    tx["date"] = pd.to_datetime(tx["date"])

    tx["amount"] = parse_amounts(tx["amount"]).abs()

    with open(get_raw("train_fraud_labels.json", raw_dir)) as f:
        labels = pd.Series(json.load(f)["target"])

    labels.index = labels.index.astype("int64")

    tx["is_fraud"] = attach_fraud_labels(tx["id"], labels)

    tx = (
        tx[
            (tx.date >= pd.Timestamp(window_start))
            & (tx.date < pd.Timestamp(window_end))
        ]
        .sort_values(["card_id", "date"])
        .reset_index(drop=True)
    )

    for col in [
        "use_chip",
        "merchant_city",
        "merchant_state",
        "mcc",
        "errors",
    ]:
        tx[col] = (
            tx[col]
            .astype(str)
            .replace({"None": "", "nan": ""})
        )

    tx.to_parquet(cache)

    logger.info("Loaded %d transactions and cached in %.0fs", len(tx), time.time() - t)

    return tx


# Columns never read from the reference tables: card secrets and the
# client's exact location. They are excluded at read time (usecols), so they
# never enter memory, rather than being loaded and then dropped.
CARD_SECRET_COLUMNS = ["card_number", "cvv", "expires"]
USER_LOCATION_COLUMNS = ["address", "latitude", "longitude"]


def load_reference_tables(raw_dir: Path):
    """Load card, client and merchant reference tables, without secrets."""
    cards = pd.read_csv(
        get_raw("cards_data.csv", raw_dir),
        usecols=lambda col: col not in CARD_SECRET_COLUMNS,
    ).set_index("id")

    users = pd.read_csv(
        get_raw("users_data.csv", raw_dir),
        usecols=lambda col: col not in USER_LOCATION_COLUMNS,
    ).set_index("id")

    with open(get_raw("mcc_codes.json", raw_dir)) as f:
        mcc_names = json.load(f)

    for col in ["credit_limit"]:
        cards[col] = (
            cards[col]
            .str.replace("$", "", regex=False)
            .astype(float)
        )

    for col in [
        "per_capita_income",
        "yearly_income",
        "total_debt",
    ]:
        users[col] = (
            users[col]
            .str.replace("$", "", regex=False)
            .astype(float)
        )

    return cards, users, mcc_names
