"""Forward-in-time splits and the frozen holdout (Session 05).

Every command that needs the splits (training, the gate, validation and the
monitoring report) builds them here, so they cannot disagree on which rows
are training rows and which are the holdout.

The holdout is every labelled transaction of 2016, the task card's
forward-in-time test year. Its fingerprint is the SHA-256 of a canonical text
table of (id, date, is_fraud), sorted by id. It is computed from the data, not
from a file on disk, so it is the same on every machine and in CI, whatever
the file format or library versions, and it changes if a single holdout row
or label changes.
"""

import hashlib

import pandas as pd

HOLDOUT_COLUMNS = ["id", "date", "is_fraud"]


def training_mask(tx: pd.DataFrame, y: pd.Series, config: dict) -> pd.Series:
    """Labelled rows before train_end and, if train_start is set, on or after it."""
    dates = config["data"]
    keep = y.notna() & (tx.date < pd.Timestamp(dates["train_end"]))
    if dates.get("train_start"):
        keep &= tx.date >= pd.Timestamp(dates["train_start"])
    return keep


def chronological_masks(tx: pd.DataFrame, y: pd.Series, config: dict) -> dict:
    """The three forward-in-time splits, labelled rows only.

    train:   Jan-Oct 2015 (or from train_start), fits the model
    valid:   Nov-Dec 2015, chooses the operating point
    holdout: 2016, frozen; only says pass or fail
    """
    dates = config["data"]
    labelled = y.notna()
    valid = (
        labelled
        & (tx.date >= pd.Timestamp(dates["train_end"]))
        & (tx.date < pd.Timestamp(dates["valid_end"]))
    )
    return {
        "train": training_mask(tx, y, config),
        "valid": valid,
        "holdout": holdout_mask(tx, y, config),
    }


def holdout_mask(tx: pd.DataFrame, y: pd.Series, config: dict) -> pd.Series:
    """Labelled rows in [holdout.start, holdout.end)."""
    h = config["holdout"]
    return (
        y.notna()
        & (tx.date >= pd.Timestamp(h["start"]))
        & (tx.date < pd.Timestamp(h["end"]))
    )


def capacity(config: dict, start: str, end: str) -> int:
    """Alerts the analysts can review between two dates (30 a day)."""
    days = (pd.Timestamp(end) - pd.Timestamp(start)).days
    return int(days * config["operations"]["analyst_capacity_per_day"])


def holdout_capacity(config: dict) -> int:
    """k for precision and recall at capacity on the holdout (10,980 for 2016)."""
    return capacity(config, config["holdout"]["start"], config["holdout"]["end"])


def canonical_table(tx: pd.DataFrame, mask: pd.Series) -> str:
    """The holdout as canonical text: id, date, is_fraud, sorted by id."""
    frame = tx.loc[mask, HOLDOUT_COLUMNS].sort_values("id")
    frame = frame.assign(is_fraud=frame["is_fraud"].astype("int64"))
    return frame.to_csv(
        index=False,
        date_format="%Y-%m-%d %H:%M:%S",
        lineterminator="\n",
    )


def fingerprint(tx: pd.DataFrame, mask: pd.Series) -> str:
    """SHA-256 of the canonical holdout table."""
    return hashlib.sha256(canonical_table(tx, mask).encode("utf-8")).hexdigest()


def file_sha256(path, chunk_size: int = 1 << 24) -> str:
    """SHA-256 of a file's bytes, read in chunks (the raw files are large)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_split(tx: pd.DataFrame, masks: dict, config: dict) -> list[str]:
    """Problems with the split itself, which no column schema would notice."""
    problems = []
    h_start = pd.Timestamp(config["holdout"]["start"])
    h_end = pd.Timestamp(config["holdout"]["end"])
    valid_end = pd.Timestamp(config["data"]["valid_end"])

    if h_start < valid_end:
        problems.append(
            f"holdout.start ({h_start.date()}) is before valid_end "
            f"({valid_end.date()}): the holdout overlaps the validation months"
        )

    holdout = tx.loc[masks["holdout"]]
    if holdout.empty:
        problems.append("the holdout is empty")
    else:
        outside = int(((holdout.date < h_start) | (holdout.date >= h_end)).sum())
        if outside:
            problems.append(f"{outside} holdout rows fall outside [{h_start.date()}, {h_end.date()})")

    for name in ("train", "valid"):
        late = int((tx.loc[masks[name], "date"] >= h_start).sum())
        if late:
            problems.append(f"{late} {name} rows are dated on or after the holdout start")
        shared = int((masks[name] & masks["holdout"]).sum())
        if shared:
            problems.append(f"{shared} rows are in both {name} and the holdout")
        shared_ids = len(
            set(tx.loc[masks[name], "id"]).intersection(tx.loc[masks["holdout"], "id"])
        )
        if shared_ids:
            problems.append(f"{shared_ids} transaction ids appear in both {name} and the holdout")

    return problems
