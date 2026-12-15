"""Training-serving consistency: the API must score a transaction exactly as
the offline pipeline does (build_features + the saved model).

The first test runs anywhere, on small transactions with real history
(non-default velocity features). The second replays real 2016 transactions
and needs the dataset; it is skipped when the data is not present.
"""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from card_fraud.api import app, state
from card_fraud.config import load_config
from card_fraud.features import BASE, VELOCITY, build_features
from card_fraud.payloads import request_bodies
from conftest import requires_model

pytestmark = requires_model

COLUMNS = BASE + VELOCITY
CONFIG = load_config()
DATA_CACHE = CONFIG["paths"]["processed_dir"] / "fraud_2015_2018.parquet"
RAW_CARDS = CONFIG["paths"]["raw_dir"] / "cards_data.csv"


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def offline_scores(X, index):
    """Score rows of build_features the way training evaluated them."""
    model = state["model"]
    schema = app.state.schema
    frame = X.loc[index, COLUMNS].copy()
    for col in COLUMNS:
        if schema[col]["dtype"] == "category":
            frame[col] = pd.Categorical(
                frame[col].astype(str), categories=schema[col]["categories"]
            )
    return model.predict_proba(frame)[:, 1]


def api_scores(client, bodies):
    scores = []
    for body in bodies:
        response = client.post("/predict", json=body)
        assert response.status_code == 200, response.text
        scores.append(response.json()["fraud_score"])
    return np.array(scores)


def test_api_matches_offline_on_transactions_with_history(
    client, tiny_tx, tiny_cards
):
    X = build_features(tiny_tx, tiny_cards)
    assert X["card_txn_count_prior"].max() > 0  # history is exercised

    bodies = request_bodies(tiny_tx, tiny_cards, X, tiny_tx.index)

    np.testing.assert_allclose(
        api_scores(client, bodies),
        offline_scores(X, tiny_tx.index),
        rtol=0, atol=1e-12,
    )


@pytest.mark.skipif(
    not (DATA_CACHE.exists() and RAW_CARDS.exists()),
    reason="dataset not present: run card-fraud-train first",
)
def test_api_matches_offline_on_real_2016_transactions(client):
    from card_fraud.data import load_reference_tables, load_window

    paths, dates = CONFIG["paths"], CONFIG["data"]
    tx = load_window(
        raw_dir=paths["raw_dir"],
        processed_dir=paths["processed_dir"],
        window_start=dates["window_start"],
        window_end=dates["window_end"],
    )
    cards, _, _ = load_reference_tables(paths["raw_dir"])
    X = build_features(tx, cards)

    in_2016 = tx.index[tx["date"].dt.year == 2016]
    sample = pd.Index(
        np.random.default_rng(CONFIG["project"]["seed"]).choice(
            in_2016, size=300, replace=False
        )
    )
    # include fraud and refunds, where a skew would matter most
    extra = tx.index[(tx["date"].dt.year == 2016)
                     & ((tx["is_fraud"] == 1) | (tx["amount"] < 0))][:50]
    sample = sample.union(extra)

    bodies = request_bodies(tx, cards, X, sample)

    np.testing.assert_allclose(
        api_scores(client, bodies),
        offline_scores(X, sample),
        rtol=0, atol=1e-12,
    )
