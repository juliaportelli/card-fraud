
import json

import pytest
from fastapi.testclient import TestClient

from card_fraud.api import app, state
from card_fraud.monitoring import (
    REQUEST_COUNT,
    REQUEST_LATENCY,
    PREDICTION_COUNT,
    INPUT_AMOUNT,
    INPUT_TRANSACTIONS,
    SCORE,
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
    assert log_record["model_version"] == state["model_version"]
    assert log_record["decision"] == "no_review"
    assert "timestamp_utc" in log_record
    assert "request_id" in log_record
    assert "transaction_id" in log_record
    assert log_record["amount"] == payload["transaction"]["amount"]
    assert log_record["use_chip"] == payload["transaction"]["use_chip"]
    assert log_record["merchant_region"] == "us"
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
        model_version=state["model_version"],
        decision="no_review",
    )._value.get()

    response = client.post("/predict", json=payload)

    after = PREDICTION_COUNT.labels(
        model_version=state["model_version"],
        decision="no_review",
    )._value.get()

    assert response.status_code == 200
    assert after == before + 1


def load_payload():
    from pathlib import Path

    payload_path = (
        Path(__file__).resolve().parents[1]
        / "evidence"
        / "api_test_request.json"
    )
    return json.loads(payload_path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("merchant_state, region", [
    ("VA", "us"),
    ("Italy", "foreign"),
    ("", "online"),
])
def test_channel_and_region_counter(client, merchant_state, region):
    """The input counter records channel and merchant region, the inputs
    that move when the fraud mechanism changes in 2017."""
    payload = load_payload()
    payload["transaction"]["merchant_state"] = merchant_state

    counter = INPUT_TRANSACTIONS.labels(
        use_chip=payload["transaction"]["use_chip"],
        merchant_region=region,
    )
    before = counter._value.get()

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert counter._value.get() == before + 1


def test_score_and_amount_histograms_record_each_prediction(client):
    payload = load_payload()

    def count(metric):
        return next(
            s.value for m in metric.collect() for s in m.samples
            if s.name.endswith("_count")
        )

    score_before, amount_before = count(SCORE), count(INPUT_AMOUNT)

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert count(SCORE) == score_before + 1
    assert count(INPUT_AMOUNT) == amount_before + 1


def test_rejected_request_is_not_counted_as_input(client):
    payload = load_payload()
    payload["card"]["card_brand"] = "Invalid Brand"

    before = sum(
        s.value for m in INPUT_TRANSACTIONS.collect() for s in m.samples
        if s.name.endswith("_total")
    )

    response = client.post("/predict", json=payload)

    after = sum(
        s.value for m in INPUT_TRANSACTIONS.collect() for s in m.samples
        if s.name.endswith("_total")
    )
    assert response.status_code == 422
    assert after == before
