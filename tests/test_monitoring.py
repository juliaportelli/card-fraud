
import json
import logging

import pytest
from fastapi.testclient import TestClient

from card_fraud.api import MODEL_VERSION, app
from card_fraud.monitoring import (
    REQUEST_COUNT,
    REQUEST_LATENCY,
    PREDICTION_COUNT,
    INPUT_AMOUNT,
)
from conftest import requires_model

pytestmark = requires_model


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_metrics_endpoint(client):
    response = client.get("/metrics")

    assert response.status_code == 200
    assert "fraud_api_" in response.text


def test_request_counter_increases(client):
    before = REQUEST_COUNT.labels(
        method="GET",
        endpoint="/health",
        status="200",
    )._value.get()

    response = client.get("/health")

    after = REQUEST_COUNT.labels(
        method="GET",
        endpoint="/health",
        status="200",
    )._value.get()

    assert response.status_code == 200
    assert after == before + 1


def test_latency_histogram_records_requests(client):
    before = REQUEST_LATENCY.labels(
        endpoint="/health"
    )._sum.get()

    client.get("/health")

    after = REQUEST_LATENCY.labels(
        endpoint="/health"
    )._sum.get()

    assert after >= before


def test_prediction_logging(client):
    from pathlib import Path
    from unittest.mock import patch

    from card_fraud.api import prediction_logger

    payload_path = (
        Path(__file__).resolve().parents[1]
        / "evidence"
        / "api_test_request.json"
    )

    payload = json.loads(
        payload_path.read_text(encoding="utf-8")
    )

    with patch.object(prediction_logger, "info") as mock_info:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200

    # Ensure exactly one prediction log was emitted.
    mock_info.assert_called_once()

    # Extract the structured JSON log entry.
    log_record = json.loads(mock_info.call_args.args[0])

    assert log_record["event"] == "fraud_prediction"
    assert log_record["model_version"] == MODEL_VERSION
    assert log_record["decision"] == "no_review"
    assert "timestamp_utc" in log_record
    assert "request_id" in log_record
    assert "transaction_id" in log_record
    assert log_record["amount"] == payload["features"]["amount"]
    assert log_record["fraud_score"] == response.json()["fraud_score"]


def test_prediction_counter_increases(client):
    from pathlib import Path

    payload_path = (
        Path(__file__).resolve().parents[1]
        / "evidence"
        / "api_test_request.json"
    )

    payload = json.loads(
        payload_path.read_text(encoding="utf-8")
    )

    before = PREDICTION_COUNT.labels(
        model_version=MODEL_VERSION,
        decision="no_review",
    )._value.get()

    response = client.post("/predict", json=payload)

    after = PREDICTION_COUNT.labels(
        model_version=MODEL_VERSION,
        decision="no_review",
    )._value.get()

    assert response.status_code == 200
    assert after == before + 1
