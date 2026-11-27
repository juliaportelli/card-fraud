import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field, field_validator

from card_fraud.config import load_config
from card_fraud.db import save_prediction
from card_fraud.features import (
    BASE,
    VELOCITY,
    card_features,
    merchant_region,
    transaction_features,
)
from card_fraud.logging_setup import setup_logging
from card_fraud.monitoring import (
    INPUT_AMOUNT,
    INPUT_TRANSACTIONS,
    PREDICTION_COUNT,
    REQUEST_COUNT,
    REQUEST_LATENCY,
    SCORE,
)

setup_logging(os.environ.get("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

# Structured prediction log: one JSON object per line on stdout.
prediction_logger = logging.getLogger("card_fraud.predictions")
prediction_logger.setLevel(logging.INFO)

if not prediction_logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    prediction_logger.addHandler(handler)

prediction_logger.propagate = False

# Set by compose to match the image tag; "dev" when run by hand.
MODEL_VERSION = os.environ.get("MODEL_VERSION", "dev")

COLUMNS = BASE + VELOCITY


# ---- request schema --------------------------------------------------------
# The caller sends raw values. The API derives every base feature itself with
# the same functions as training (features.transaction_features and
# features.card_features), so training and serving cannot disagree on, say,
# log_abs_amount or has_error. Only the velocity features, which need the
# card's history, are supplied: in production they come from a feature store.

class Transaction(BaseModel):
    """The transaction as the authorisation switch sees it (raw values)."""

    model_config = ConfigDict(extra="forbid")

    amount: float = Field(allow_inf_nan=False)
    # Local time of the authorisation, without a time zone, as in the data.
    timestamp: datetime
    use_chip: str
    mcc: str
    # Raw error string, "" when there was none (e.g. "Bad PIN").
    errors: str = ""
    # Two-letter US state or country name; "" for online transactions.
    merchant_state: str = ""

    @field_validator("timestamp")
    @classmethod
    def no_time_zone(cls, value: datetime) -> datetime:
        if value.tzinfo is not None:
            raise ValueError(
                "timestamp must be local time without a time zone, "
                "as in the training data"
            )
        return value


class Card(BaseModel):
    """The card's static record, as held in the cards table."""

    model_config = ConfigDict(extra="forbid")

    card_type: str
    card_brand: str
    has_chip: Literal["YES", "NO"]
    credit_limit: float = Field(ge=0, allow_inf_nan=False)


class History(BaseModel):
    """Velocity features from the card's history (feature store)."""

    model_config = ConfigDict(extra="forbid")

    secs_since_prev: float = Field(ge=0, allow_inf_nan=False)
    card_txn_count_prior: int = Field(ge=0)
    amount_vs_card_mean_prior: float = Field(ge=0, allow_inf_nan=False)
    new_merchant_for_client: Literal[0, 1]
    n_24h_prior: int = Field(ge=0)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction: Transaction
    card: Card
    history: History
    # Optional caller ID, stored so that a prediction can later be
    # matched with its confirmed outcome (chargeback / label delay).
    transaction_id: str | None = None


def make_features(request: PredictionRequest, schema: dict) -> pd.DataFrame:
    """Build the model's 19-column row from a request, as in training.

    Raises ValueError naming the field if a category was never seen in
    training (the model would silently treat it as missing).
    """
    tx = pd.DataFrame([{
        "amount": request.transaction.amount,
        "date": pd.Timestamp(request.transaction.timestamp),
        "use_chip": request.transaction.use_chip,
        "mcc": request.transaction.mcc,
        "errors": request.transaction.errors,
        "merchant_state": request.transaction.merchant_state,
    }])
    card = pd.DataFrame([request.card.model_dump()])

    frame = pd.concat(
        [transaction_features(tx), card_features(card)], axis=1
    )
    for col, value in request.history.model_dump().items():
        frame[col] = value
    frame = frame[COLUMNS]

    for col in COLUMNS:
        info = schema[col]

        if info["dtype"] == "category":
            value = str(frame[col].iloc[0])
            if value not in info["categories"]:
                raise ValueError(f"Unknown category for {col}: {value!r}")
            frame[col] = pd.Categorical(
                [value], categories=info["categories"]
            )
        else:
            frame[col] = frame[col].astype(info["dtype"])

    return frame


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = load_config()

    model_path = config["paths"]["model_dir"] / "packaged_velocity.joblib"
    schema_path = config["paths"]["evidence_dir"] / "feature_schema.json"

    app.state.model = joblib.load(model_path)

    with schema_path.open("r", encoding="utf-8") as f:
        app.state.schema = json.load(f)

    app.state.threshold = float(config["operations"]["threshold"])

    logger.info(
        "Model %s loaded from %s (threshold %.3f)",
        MODEL_VERSION,
        model_path,
        app.state.threshold,
    )

    yield


app = FastAPI(
    title="Card Fraud Scoring API",
    version="0.4.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    start = time.perf_counter()

    endpoint = request.url.path
    method = request.method
    status = 500

    try:
        response = await call_next(request)
        status = response.status_code
        return response

    finally:
        if endpoint != "/metrics":
            duration = time.perf_counter() - start

            REQUEST_COUNT.labels(
                method=method,
                endpoint=endpoint,
                status=str(status),
            ).inc()

            REQUEST_LATENCY.labels(endpoint=endpoint).observe(duration)


@app.get("/metrics")
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        frame = make_features(request, app.state.schema)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    score = float(app.state.model.predict_proba(frame)[0, 1])

    flag_for_review = score >= app.state.threshold
    decision = "review" if flag_for_review else "no_review"
    amount = float(request.transaction.amount)
    use_chip = request.transaction.use_chip
    region = merchant_region(request.transaction.merchant_state)

    # Prometheus: predictions by decision, and the inputs and output
    # watched for drift (amount, channel and merchant region, score).
    PREDICTION_COUNT.labels(
        model_version=MODEL_VERSION,
        decision=decision,
    ).inc()
    INPUT_AMOUNT.observe(amount)
    INPUT_TRANSACTIONS.labels(
        use_chip=use_chip,
        merchant_region=region,
    ).inc()
    SCORE.observe(score)

    request_id = str(uuid.uuid4())

    prediction_record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "event": "fraud_prediction",
        "request_id": request_id,
        "transaction_id": request.transaction_id,
        "model_version": MODEL_VERSION,
        "amount": amount,
        "use_chip": use_chip,
        "merchant_region": region,
        "fraud_score": score,
        "threshold": app.state.threshold,
        "decision": decision,
    }

    prediction_logger.info(json.dumps(prediction_record))

    # Permanent record in PostgreSQL (skipped when DATABASE_URL is unset).
    save_prediction(
        request_id=request_id,
        transaction_id=request.transaction_id,
        amount=amount,
        fraud_score=score,
        threshold=app.state.threshold,
        decision=decision,
        model_version=MODEL_VERSION,
    )

    return {
        "fraud_score": score,
        "threshold": app.state.threshold,
        "flag_for_review": flag_for_review,
        "model": "base + velocity",
        "model_version": MODEL_VERSION,
        "request_id": request_id,
    }
