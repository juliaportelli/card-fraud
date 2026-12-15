"""Why does the random split flatter the model? (Entry 2, task 1 reflection)

    python -m card_fraud.overlap

Hypothesis: fraud hits the same cards in bursts. A random split puts some
frauds of a burst in training and the rest in the test set, so the model is
tested on cards it has already seen committing fraud. The forward split tests
on a later year, as in production.

The check, on exactly the splits the gate uses:

1. Exposure: the share of test frauds whose card also has a fraud in the
   training rows (any time, and within 7 days of the test fraud).
2. Effect: the given model's recall at capacity on test frauds from cards
   with fraud in training ("seen") against cards without ("unseen").
3. Burstiness: frauds per fraudulent card and how many days a card's
   frauds span, in 2015-2016.

Writes evidence/card_overlap.json.
"""

import json
import logging
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from card_fraud.config import load_config
from card_fraud.logging_setup import setup_logging
from card_fraud.model import fit_eval
from card_fraud.pipeline import VARIANTS, prepare
from card_fraud.splits import holdout_capacity

logger = logging.getLogger(__name__)

NEAR_DAYS = 7


def exposure(tx: pd.DataFrame, y: pd.Series, train: pd.Series, test: pd.Series) -> dict:
    """How many test frauds sit on a card with fraud in training."""
    fraud = y.fillna(0).astype(int) == 1
    train_fraud = tx.loc[train & fraud, ["card_id", "date"]]
    test_fraud = tx.loc[test & fraud, ["card_id", "date"]]
    seen = test_fraud["card_id"].isin(set(train_fraud["card_id"]))

    # Within NEAR_DAYS of a training fraud on the same card (either side).
    near = pd.Series(False, index=test_fraud.index)
    by_card = train_fraud.groupby("card_id")["date"].apply(lambda d: np.sort(d.values))
    window = np.timedelta64(NEAR_DAYS, "D")
    for idx, (card, date) in test_fraud[seen].iterrows():
        dates = by_card[card]
        pos = np.searchsorted(dates, date.to_datetime64())
        left = dates[pos - 1] if pos > 0 else None
        right = dates[pos] if pos < len(dates) else None
        near[idx] = any(d is not None and abs(d - date.to_datetime64()) <= window for d in (left, right))

    return {
        "test_frauds": int(len(test_fraud)),
        "test_fraud_cards": int(test_fraud["card_id"].nunique()),
        "seen_card_frauds": int(seen.sum()),
        "share_on_card_with_training_fraud": float(seen.mean()) if len(seen) else float("nan"),
        f"share_within_{NEAR_DAYS}_days_of_training_fraud_on_same_card": float(near.mean()) if len(near) else float("nan"),
    }


def recall_by_group(y_test: np.ndarray, p_test: np.ndarray, seen_test: np.ndarray, k: int) -> dict:
    """Recall at capacity for frauds on seen cards vs unseen cards."""
    order = np.argsort(-p_test)
    alerted = np.zeros(len(p_test), dtype=bool)
    alerted[order[:k]] = True
    out = {}
    for name, group in [("seen_cards", seen_test), ("unseen_cards", ~seen_test)]:
        frauds = (y_test == 1) & group
        out[f"recall_at_capacity_{name}"] = float(alerted[frauds].mean()) if frauds.any() else float("nan")
        out[f"frauds_{name}"] = int(frauds.sum())
    return out


def burstiness(tx: pd.DataFrame, y: pd.Series, end: str) -> dict:
    frauds = tx.loc[(y.fillna(0).astype(int) == 1) & (tx.date < pd.Timestamp(end)), ["card_id", "date"]]
    per_card = frauds.groupby("card_id")["date"].agg(["count", "min", "max"])
    span = (per_card["max"] - per_card["min"]).dt.days
    return {
        "fraud_rows": int(len(frauds)),
        "fraudulent_cards": int(len(per_card)),
        "frauds_per_card_median": float(per_card["count"].median()),
        "frauds_per_card_mean": float(per_card["count"].mean()),
        "share_cards_with_2plus_frauds": float((per_card["count"] >= 2).mean()),
        "span_days_median_cards_2plus": float(span[per_card["count"] >= 2].median()),
    }


def main():
    setup_logging(os.environ.get("LOG_LEVEL", "INFO"))
    config = load_config()
    prep = prepare(config)
    tx, y, masks = prep.tx, prep.y, prep.masks
    seed = config["project"]["seed"]
    columns = VARIANTS["velocity"]

    # The random split, exactly as card-fraud-gate --split random builds it.
    pool = y.notna() & (tx.date < pd.Timestamp(config["holdout"]["end"]))
    idx = tx.index[pool]
    train_idx, test_idx = train_test_split(
        idx, test_size=config["gate"]["random_test_size"], random_state=seed,
    )
    r_train = pd.Series(False, index=tx.index)
    r_test = pd.Series(False, index=tx.index)
    r_train.loc[train_idx] = True
    r_test.loc[test_idx] = True
    k_holdout = holdout_capacity(config)
    k_random = int(round(k_holdout * len(test_idx) / int(masks["holdout"].sum())))

    splits = {
        "random_70_30": (r_train, r_test, r_train, k_random),
        "forward_2016": (masks["train"], masks["holdout"], masks["valid"], k_holdout),
    }
    result = {"near_days": NEAR_DAYS, "burstiness_2015_2016": burstiness(tx, y, config["holdout"]["end"])}
    for name, (train, test, valid, k) in splits.items():
        logger.info("%s: exposure and recall by group", name)
        exp = exposure(tx, y, train, test)
        train_fraud_cards = set(tx.loc[train & (y.fillna(0).astype(int) == 1), "card_id"])
        seen_test = tx.loc[test, "card_id"].isin(train_fraud_cards).values
        _, _, p_test, _ = fit_eval(
            X=prep.X, y=y, train_mask=train, valid_mask=valid, test_mask=test,
            columns=columns, name=name, model_params=config["model"], k_test=k,
        )
        y_test = y.loc[test].astype(int).values
        result[name] = {**exp, **recall_by_group(y_test, p_test, seen_test, k), "capacity_k": k}

    out = config["paths"]["evidence_dir"] / "card_overlap.json"
    out.write_text(json.dumps(result, indent=4), encoding="utf-8")

    from card_fraud.evaluate import track
    from card_fraud.train import git_commit
    flat = {f"{split}_{k}": v for split in ("random_70_30", "forward_2016")
            for k, v in result[split].items() if isinstance(v, (int, float))}
    flat.update({f"burst_{k}": v for k, v in result["burstiness_2015_2016"].items()})
    track(config, config["mlflow"]["experiment"] + "_gate", "card overlap",
          params={"near_days": NEAR_DAYS, "variant": "velocity", "seed": seed},
          metrics=flat, tags={"git_commit": git_commit(config["paths"]["project_root"]) or "unknown"},
          artifact=out)

    r, f = result["random_70_30"], result["forward_2016"]
    near = f"share_within_{NEAR_DAYS}_days_of_training_fraud_on_same_card"
    print("\nTest frauds on a card that also has fraud in the training rows")
    print(f"  {'':<44}{'random 70/30':>14}{'forward 2016':>14}")
    print(f"  {'test frauds':<44}{r['test_frauds']:>14,}{f['test_frauds']:>14,}")
    print(f"  {'share on a card with training fraud':<44}"
          f"{r['share_on_card_with_training_fraud']:>14.3f}{f['share_on_card_with_training_fraud']:>14.3f}")
    print(f"  {f'share within {NEAR_DAYS} days of a training fraud':<44}{r[near]:>14.3f}{f[near]:>14.3f}")
    print(f"  {'recall at capacity, seen cards':<44}"
          f"{r['recall_at_capacity_seen_cards']:>14.3f}{f['recall_at_capacity_seen_cards']:>14.3f}")
    print(f"  {'recall at capacity, unseen cards':<44}"
          f"{r['recall_at_capacity_unseen_cards']:>14.3f}{f['recall_at_capacity_unseen_cards']:>14.3f}")
    print(f"  {'frauds on seen / unseen cards':<44}"
          f"{r['frauds_seen_cards']:>7,} / {r['frauds_unseen_cards']:<5,}"
          f"{f['frauds_seen_cards']:>7,} / {f['frauds_unseen_cards']:<5,}")
    b = result["burstiness_2015_2016"]
    print(f"\nBursts, 2015-2016: {b['fraud_rows']:,} frauds on {b['fraudulent_cards']:,} cards; "
          f"median {b['frauds_per_card_median']:.0f} per card; "
          f"{b['share_cards_with_2plus_frauds']:.0%} of cards have 2 or more; "
          f"median span {b['span_days_median_cards_2plus']:.0f} days")
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
