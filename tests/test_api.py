import copy
import json

import pytest
from fastapi.testclient import TestClient

from card_fraud.api import app
from card_fraud.config import load_config
from conftest import requires_model

pytestmark = requires_model


CONFIG = load_config()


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


def test_reference_transaction_score_is_unchanged(client, valid_payload):
    """Card 0's first 2015 transaction scores as it did offline
    (evidence/api_prediction_consistency.json)."""
    response = client.post("/predict", json=valid_payload)

    assert response.json()["fraud_score"] == pytest.approx(
        2.261678049912173e-05, rel=0, abs=1e-12
    )


@pytest.mark.parametrize("section, field", [
    ("transaction", "amount"),
    ("transaction", "timestamp"),
    ("card", "card_brand"),
    ("history", "n_24h_prior"),
])
def test_missing_field_rejected(client, valid_payload, section, field):
    valid_payload[section].pop(field)

    response = client.post("/predict", json=valid_payload)

    assert response.status_code == 422


@pytest.mark.parametrize("section, field, value", [
    # derived features may not be sent: the API computes them itself
    ("transaction", "log_abs_amount", 2.9),
    ("transaction", "is_refund", 0),
    ("transaction", "has_error", 0),
    ("transaction", "hour", 11),
    ("history", "unexpected", 1),
])
def test_unexpected_field_rejected(client, valid_payload, section, field, value):
    valid_payload[section][field] = value

    response = client.post("/predict", json=valid_payload)

    assert response.status_code == 422


@pytest.mark.parametrize("section, field, value", [
    ("card", "card_brand", "Invalid Brand"),
    ("transaction", "mcc", "0000"),
    ("transaction", "errors", "Unknown Error"),
    ("transaction", "amount", "not-a-number"),
    ("transaction", "timestamp", "not-a-date"),
    ("transaction", "timestamp", "2015-01-01T11:20:00+01:00"),
    ("card", "has_chip", 1),
    ("card", "credit_limit", -5),
    ("history", "n_24h_prior", -5),
    ("history", "secs_since_prev", -1.0),
    ("history", "new_merchant_for_client", 2),
])
def test_invalid_value_rejected(client, valid_payload, section, field, value):
    valid_payload[section][field] = value

    response = client.post("/predict", json=valid_payload)

    assert response.status_code == 422


def test_refund_is_derived_from_the_amount(client, valid_payload):
    """A negative amount is scored as a refund without the caller saying so:
    is_refund and log_abs_amount come from the amount, as in training."""
    refund = copy.deepcopy(valid_payload)
    refund["transaction"]["amount"] = -17.4

    a = client.post("/predict", json=valid_payload).json()["fraud_score"]
    b = client.post("/predict", json=refund).json()["fraud_score"]

    assert a != b


def test_ready_reports_the_model_being_served(client):
    """Readiness (Session 06): a model is loaded and named."""
    response = client.get("/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["ready"] is True
    assert body["model_version"] == "file:models/packaged_velocity.joblib"


def test_prediction_names_its_model_version(client, valid_payload):
    result = client.post("/predict", json=valid_payload).json()
    assert result["model_version"] == "file:models/packaged_velocity.joblib"
    assert "app_version" in result
