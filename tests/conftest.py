import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "packaged_velocity.joblib"

# The API serves the registry's champion in production (Session 06). Tests
# use the local model file instead, so they need no MLflow server.
os.environ.setdefault("MODEL_URI", "models/packaged_velocity.joblib")

# The trained model is not in Git (it is created by card-fraud-train),
# so tests that need it are skipped on a fresh clone instead of failing.
requires_model = pytest.mark.skipif(
    not MODEL_PATH.exists(),
    reason="models/packaged_velocity.joblib missing: run card-fraud-train first",
)


@pytest.fixture
def tiny_tx():
    """Three transactions on one card, in card/date order."""
    return pd.DataFrame({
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


@pytest.fixture
def tiny_cards():
    return pd.DataFrame({
        "card_type": ["Debit"],
        "card_brand": ["Visa"],
        "has_chip": ["YES"],
        "credit_limit": [1000.0],
    }, index=pd.Index([10], name="id"))


@pytest.fixture
def synthetic_training_data():
    """Small, seeded classification data for training smoke tests."""
    rng = np.random.default_rng(0)
    n = 400
    X = pd.DataFrame({
        "a": rng.normal(size=n),
        "b": rng.normal(size=n),
    })
    y = pd.Series(
        (X["a"] + rng.normal(scale=0.5, size=n) > 1).astype(int)
    )
    idx = np.arange(n)
    train = pd.Series(idx < 250)
    valid = pd.Series((idx >= 250) & (idx < 300))
    test = pd.Series(idx >= 300)
    return X, y, train, valid, test
