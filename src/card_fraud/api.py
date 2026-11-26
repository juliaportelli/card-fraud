import json
import logging
import math
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict

from card_fraud.config import load_config
from card_fraud.db import save_prediction
from card_fraud.features import BASE, VELOCITY
from card_fraud.logging_setup import setup_logging
from card_fraud.monitoring import (
    INPUT_AMOUNT,
    PREDICTION_COUNT,
    REQUEST_COUNT,
    REQUEST_LATENCY,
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


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: dict[str, Any]
    # Optional caller ID, stored so that a prediction can later be
    # matched with its confirmed outcome (chargeback / label delay).
    transaction_id: str | None = None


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
    version="0.3.0",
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
    features = request.features
    schema = app.state.schema
    columns = BASE + VELOCITY

    missing = sorted(set(columns) - set(features))
    extra = sorted(set(features) - set(columns))

    if missing or extra:
        raise HTTPException(
            status_code=422,
            detail={
                "missing_features": missing,
                "unexpected_features": extra,
            },
        )

    row = {}

    for col in columns:
        value = features[col]
        info = schema[col]

        if info["dtype"] == "category":
            allowed = info["categories"]

            if not isinstance(value, str) or value not in allowed:
                raise HTTPException(
                    status_code=422,
                    detail=f"Invalid category for {col}",
                )

            row[col] = value

        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise HTTPException(
                    status_code=422,
                    detail=f"{col} must be numeric",
                )

            if not math.isfinite(value):
                raise HTTPException(
                    status_code=422,
                    detail=f"{col} must be finite",
                )

            if info["dtype"].startswith(("int", "uint")):
                if not float(value).is_integer():
                    raise HTTPException(
                        status_code=422,
                        detail=f"{col} must be an integer",
                    )

            row[col] = value

    frame = pd.DataFrame([row], columns=columns)

    for col in columns:
        info = schema[col]

        if info["dtype"] == "category":
            frame[col] = pd.Categorical(
                frame[col],
                categories=info["categories"],
            )
        else:
            frame[col] = frame[col].astype(info["dtype"])

    score = float(app.state.model.predict_proba(frame)[0, 1])

    flag_for_review = score >= app.state.threshold
    decision = "review" if flag_for_review else "no_review"
    amount = float(frame["amount"].iloc[0])

    # Prometheus: prediction count by decision, and the input amount.
    PREDICTION_COUNT.labels(
        model_version=MODEL_VERSION,
        decision=decision,
    ).inc()
    INPUT_AMOUNT.observe(amount)

    request_id = str(uuid.uuid4())

    prediction_record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "event": "fraud_prediction",
        "request_id": request_id,
        "transaction_id": request.transaction_id,
        "model_version": MODEL_VERSION,
        "amount": amount,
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
