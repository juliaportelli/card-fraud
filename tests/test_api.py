import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from card_fraud.api import app
from card_fraud.config import load_config
from card_fraud.features import BASE, VELOCITY
from conftest import requires_model

pytestmark = requires_model


CONFIG = load_config()
COLUMNS = BASE + VELOCITY


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def valid_payload():
    request_path = (
        CONFIG["paths"]["evidence_dir"] / "api_test_request.json"
    )
    return json.loads(request_path.read_text(encoding="utf-8"))


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_valid_prediction(client, valid_payload):
    response = client.post("/predict", json=valid_payload)

    assert response.status_code == 200

    result = response.json()
    assert 0 <= result["fraud_score"] <= 1
    assert result["model"] == "base + velocity"
    assert isinstance(result["flag_for_review"], bool)


def test_missing_feature_rejected(client, valid_payload):
    valid_payload["features"].pop("amount")

    response = client.post("/predict", json=valid_payload)

    assert response.status_code == 422


def test_invalid_category_rejected(client, valid_payload):
    valid_payload["features"]["card_brand"] = "Invalid Brand"

    response = client.post("/predict", json=valid_payload)

    assert response.status_code == 422


def test_invalid_numeric_type_rejected(client, valid_payload):
    valid_payload["features"]["amount"] = "not-a-number"

    response = client.post("/predict", json=valid_payload)

    assert response.status_code == 422


def test_api_matches_offline_model(client, valid_payload):
    response = client.post("/predict", json=valid_payload)

    assert response.status_code == 200

    schema = json.loads(
        (
            CONFIG["paths"]["evidence_dir"] / "feature_schema.json"
        ).read_text(encoding="utf-8")
    )

    row = valid_payload["features"]
    frame = pd.DataFrame([row], columns=COLUMNS)

    for col in COLUMNS:
        info = schema[col]
        if info["dtype"] == "category":
            frame[col] = pd.Categorical(
                frame[col],
                categories=info["categories"],
            )
        else:
            frame[col] = frame[col].astype(info["dtype"])

    model = joblib.load(
        CONFIG["paths"]["model_dir"] / "packaged_velocity.joblib"
    )

    offline_score = float(model.predict_proba(frame)[0, 1])
    api_score = response.json()["fraud_score"]

    assert np.isclose(
        api_score, offline_score, rtol=0, atol=1e-12
    )