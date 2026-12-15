"""The checks that guard the pipeline must themselves be tested (Session 05).

Validation, the split check, the holdout fingerprint, the gate's metrics and
decision, the bootstrap interval, the categorical PSI and the gate's exit
code 2. All on small synthetic data, so they run without the dataset.
"""

import copy

import numpy as np
import pandas as pd
import pytest

from card_fraud.config import load_config
from card_fraud.drift import monthly_table, psi_categorical
from card_fraud.evaluate import baselines, bootstrap_interval, gate_decision, score_all
from card_fraud.holdout import write_fingerprint
from card_fraud.splits import (
    canonical_table,
    check_split,
    chronological_masks,
    fingerprint,
    holdout_capacity,
)
from card_fraud.validate import validate_frames

CONFIG = load_config()


@pytest.fixture
def window():
    """2,000 synthetic transactions over 2015-2018 with the data card's quirks:
    ~5 % refunds, ~33 % unlabelled, ~1 % fraud among labelled."""
    rng = np.random.default_rng(0)
    n = 2000
    dates = pd.Timestamp("2015-01-01") + pd.to_timedelta(
        np.sort(rng.integers(0, 4 * 365 * 86400, n)), unit="s"
    )
    labels = pd.array(np.where(rng.random(n) < 0.01, 1, 0), dtype="Int8")
    labels[rng.random(n) < 0.33] = pd.NA
    tx = pd.DataFrame({
        "id": np.arange(n, dtype="int64"),
        "date": dates.astype("datetime64[ms]"),
        "client_id": rng.integers(0, 50, n),
        "card_id": rng.integers(0, 20, n),
        "merchant_id": rng.integers(0, 500, n),
        "amount": np.where(rng.random(n) < 0.05, -20.0, 30.0),
        "use_chip": pd.Series(rng.choice(
            ["Swipe Transaction", "Chip Transaction", "Online Transaction"], n)).astype(str),
        "mcc": pd.Series(rng.choice(["5411", "742"], n)).astype(str),
        "errors": pd.Series([""] * n).astype(str),
        "merchant_state": pd.Series(rng.choice(["CA", "", "Italy"], n)).astype(str),
        "is_fraud": labels,
    })
    cards = pd.DataFrame({
        "card_type": ["Debit"] * 20,
        "card_brand": ["Visa"] * 20,
        "has_chip": ["YES"] * 20,
        "credit_limit": [1000.0] * 20,
    }, index=pd.Index(range(20), name="id"))
    return tx, cards


# ---- validation ------------------------------------------------------------------

def test_valid_window_passes(window):
    tx, cards = window
    assert validate_frames(tx, cards, CONFIG) == []


def test_losing_the_refund_sign_fails_validation(window):
    tx, cards = window
    tx = tx.assign(amount=tx.amount.abs())
    assert validate_frames(tx, cards, CONFIG)


def test_filling_missing_labels_as_legitimate_fails_validation(window):
    tx, cards = window
    tx = tx.assign(is_fraud=tx.is_fraud.fillna(0))
    assert validate_frames(tx, cards, CONFIG)


def test_a_label_of_2_fails_validation(window):
    tx, cards = window
    tx.loc[tx.is_fraud.notna().idxmax(), "is_fraud"] = 2
    assert validate_frames(tx, cards, CONFIG)


@pytest.mark.parametrize("column, value", [
    ("use_chip", "Contactless"),
    ("mcc", "54A1"),
])
def test_bad_category_fails_validation(window, column, value):
    tx, cards = window
    tx.loc[5, column] = value
    assert validate_frames(tx, cards, CONFIG)


def test_loading_card_secrets_fails_validation(window):
    tx, cards = window
    assert validate_frames(tx, cards.assign(cvv=123), CONFIG)


def test_unknown_card_fails_validation(window):
    tx, cards = window
    tx.loc[0, "card_id"] = 999
    assert validate_frames(tx, cards, CONFIG)


# ---- splits and the frozen holdout ------------------------------------------------

def test_splits_are_forward_in_time_and_disjoint(window):
    tx, _ = window
    masks = chronological_masks(tx, tx.is_fraud, CONFIG)
    assert check_split(tx, masks, CONFIG) == []
    assert tx.loc[masks["train"], "date"].max() < tx.loc[masks["holdout"], "date"].min()
    assert not (masks["train"] & masks["holdout"]).any()
    assert tx.loc[masks["holdout"], "is_fraud"].notna().all()


def test_holdout_overlapping_validation_is_reported(window):
    tx, _ = window
    config = copy.deepcopy(CONFIG)
    config["holdout"]["start"] = "2015-12-01"
    masks = chronological_masks(tx, tx.is_fraud, config)
    problems = check_split(tx, masks, config)
    assert any("overlaps the validation months" in p for p in problems)
    assert any("in both valid and the holdout" in p for p in problems)


def test_fingerprint_changes_when_one_label_changes(window):
    tx, _ = window
    mask = chronological_masks(tx, tx.is_fraud, CONFIG)["holdout"]
    before = fingerprint(tx, mask)
    assert fingerprint(tx.copy(), mask) == before          # deterministic
    flipped = tx.copy()
    row = flipped.index[mask][0]
    flipped.loc[row, "is_fraud"] = 1 - flipped.loc[row, "is_fraud"]
    assert fingerprint(flipped, mask) != before


def test_fingerprint_ignores_row_order_and_date_unit(window):
    tx, _ = window
    mask = chronological_masks(tx, tx.is_fraud, CONFIG)["holdout"]
    shuffled = tx.sample(frac=1, random_state=1)
    shuffled = shuffled.assign(date=shuffled.date.astype("datetime64[s]"))
    assert fingerprint(shuffled, mask.loc[shuffled.index]) == fingerprint(tx, mask)
    assert canonical_table(tx, mask).splitlines()[0] == "id,date,is_fraud"


def test_holdout_capacity_is_30_a_day_over_2016():
    assert holdout_capacity(CONFIG) == 366 * 30 == 10_980


def test_freeze_writes_only_an_empty_fingerprint(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text('holdout:\n  start: "2016-01-01"\n  sha256: ""\n', encoding="utf-8")
    assert write_fingerprint(path, "abc123")
    assert 'sha256: "abc123"' in path.read_text(encoding="utf-8")
    assert not write_fingerprint(path, "def456")            # never overwrites


# ---- the gate ------------------------------------------------------------------------

def test_gate_needs_threshold_and_beating_base():
    gate = {"metric": "precision_at_capacity", "threshold": 0.174, "must_beat_base": True}
    assert gate_decision(0.20, 0.174, gate)[0]
    assert not gate_decision(0.17, 0.10, gate)[0]           # below the floor
    assert not gate_decision(0.18, 0.18, gate)[0]           # no better than base
    assert gate_decision(0.18, 0.18, {**gate, "must_beat_base": False})[0]


def test_accuracy_rewards_a_model_that_never_alerts():
    """Why accuracy cannot be the gate for a 0.26 % problem."""
    y = np.r_[np.ones(3), np.zeros(997)]
    never = np.zeros(1000)
    metrics = score_all(y, never, k=10, threshold=0.05)
    assert metrics["accuracy_at_threshold"] == pytest.approx(0.997)
    assert metrics["alerts_at_threshold"] == 0                # it catches nothing
    assert baselines(y, 10)["accuracy_never_alert"] == pytest.approx(0.997)


def test_bootstrap_interval_contains_the_score_and_narrows_with_size():
    rng = np.random.default_rng(3)

    def sample(n):
        y = (rng.random(n) < 0.05).astype(int)
        p = np.clip(y * 0.5 + rng.random(n) * 0.6, 0, 1)
        return y, p

    y, p = sample(2000)
    k = 100
    point = score_all(y, p, k, 0.5)["precision_at_capacity"]
    low, high = bootstrap_interval(y, p, "precision_at_capacity", k, 0.5, rounds=300, seed=0)
    assert low <= point <= high
    y2, p2 = sample(20000)
    low2, high2 = bootstrap_interval(y2, p2, "precision_at_capacity", 1000, 0.5, rounds=300, seed=0)
    assert (high2 - low2) < (high - low)


def test_gate_refuses_a_changed_holdout(monkeypatch, window):
    """Exit code 2 when the holdout no longer matches its fingerprint."""
    import card_fraud.evaluate as evaluate
    from card_fraud.pipeline import Prepared

    tx, cards = window
    masks = chronological_masks(tx, tx.is_fraud, CONFIG)
    config = copy.deepcopy(CONFIG)
    config["holdout"]["sha256"] = "0" * 64
    monkeypatch.setattr(evaluate, "load_config", lambda: config)
    monkeypatch.setattr(evaluate, "prepare",
                        lambda cfg: Prepared(tx=tx, cards=cards, X=None, y=tx.is_fraud, masks=masks))
    with pytest.raises(SystemExit) as exit_info:
        evaluate.main([])
    assert exit_info.value.code == 2


# ---- monitoring ----------------------------------------------------------------------

def test_categorical_psi():
    ref = pd.Series(["online"] * 20 + ["us"] * 80)
    assert psi_categorical(ref, ref) == pytest.approx(0.0, abs=1e-9)
    moved = pd.Series(["foreign"] * 50 + ["us"] * 50)
    assert psi_categorical(ref, moved) > 0.25


def test_recall_is_undefined_in_a_month_without_confirmed_fraud(window):
    tx, _ = window
    tx = tx.assign(is_fraud=tx.is_fraud.where(tx.date < pd.Timestamp("2017-01-01"), 0).astype("Int8"))
    scores = np.random.default_rng(0).random(len(tx))
    table = monthly_table(tx, scores, CONFIG)
    months_2017 = table[table.month.str.startswith("2017")]
    assert months_2017.recall_at_threshold.isna().all()
    assert (months_2017.fraud_confirmed == 0).all()
    assert {"psi_score", "psi_use_chip", "psi_merchant_region", "labels_complete_on"} <= set(table.columns)
