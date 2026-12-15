import json
import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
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

# The version of the code (the image), set by `make build` / compose from
# pyproject.toml; "dev" when run by hand. The model's version comes from the
# registry (Session 06, Stage 15): the image holds code only.
APP_VERSION = os.environ.get("APP_VERSION", "dev")

# Which model to serve: the registry alias by default, or a local file for
# working offline (tests use models/packaged_velocity.joblib).
MODEL_URI = os.environ.get("MODEL_URI", "models:/card_fraud@champion")

COLUMNS = BASE + VELOCITY

state = {"model": None, "model_version": None, "columns": COLUMNS}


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


def make_features(request: PredictionRequest, schema: dict,
                  columns: list[str] = COLUMNS) -> pd.DataFrame:
    """Build the model's input row from a request, as in training.

    ``columns`` are the inputs of the model being served (19 for the given
    model; fewer for a variant such as no-credit-limit).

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
    frame = frame[columns]

    for col in columns:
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


def model_columns(model) -> list[str]:
    """The inputs the model was trained on, in order."""
    names = getattr(model, "feature_names_in_", None)
    if names is None:
        names = getattr(model, "feature_name_", None)
    return list(names) if names is not None else list(COLUMNS)


def load_model(uri: str, config: dict):
    """Load the model named by uri. A registry alias is resolved to a
    version first, so the API always knows exactly what it serves."""
    if not uri.startswith("models:/"):
        path = config["paths"]["project_root"] / uri if not os.path.isabs(uri) else uri
        return joblib.load(path), f"file:{uri}"

    import mlflow
    import mlflow.lightgbm

    mlflow.set_tracking_uri(
        os.environ.get("MLFLOW_TRACKING_URI", config["mlflow"]["tracking_uri"])
    )
    name, alias = uri.removeprefix("models:/").split("@")
    version = mlflow.MlflowClient().get_model_version_by_alias(name, alias).version
    return mlflow.lightgbm.load_model(f"models:/{name}/{version}"), f"{name}/{version}"


def _install(model, version):
    state["model"], state["model_version"] = model, version
    state["columns"] = model_columns(model)
    logger.info("Serving %s (from %s, %d inputs), app version %s",
                version, MODEL_URI, len(state["columns"]), APP_VERSION)


def load_until_ready(uri: str, config: dict, wait: int = 5):
    """Runs in the background, so /health answers at once. Retries until
    the registry answers."""
    while state["model"] is None:
        try:
            _install(*load_model(uri, config))
        except Exception as err:  # registry down, no champion yet, ...
            logger.warning("No model loaded yet, retrying in %d s: %s", wait, err)
            time.sleep(wait)


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = load_config()
    schema_path = config["paths"]["evidence_dir"] / "feature_schema.json"

    with schema_path.open("r", encoding="utf-8") as f:
        app.state.schema = json.load(f)

    app.state.threshold = float(config["operations"]["threshold"])
    state["model"], state["model_version"] = None, None

    if MODEL_URI.startswith("models:/"):
        # Alive at once; ready only when a model is loaded. Until then
        # /ready and /predict answer 503.
        threading.Thread(target=load_until_ready, args=(MODEL_URI, config), daemon=True).start()
    else:
        _install(*load_model(MODEL_URI, config))

    logger.info("Threshold %.3f", app.state.threshold)
    yield


app = FastAPI(
    title="Card Fraud Scoring API",
    version="0.5.0",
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
    """Liveness: is the process running?"""
    return {"status": "ok"}


@app.get("/ready")
def ready():
    """Readiness: can it do useful work? Only once a model is loaded."""
    if state["model"] is None:
        return JSONResponse(status_code=503, content={"ready": False, "model_version": None})
    return {"ready": True, "model_version": state["model_version"], "app_version": APP_VERSION}


@app.post("/predict")
def predict(request: PredictionRequest):
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="No model loaded")
    model_version = state["model_version"]
    try:
        frame = make_features(request, app.state.schema, state["columns"])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    score = float(state["model"].predict_proba(frame)[0, 1])

    flag_for_review = score >= app.state.threshold
    decision = "review" if flag_for_review else "no_review"
    amount = float(request.transaction.amount)
    use_chip = request.transaction.use_chip
    region = merchant_region(request.transaction.merchant_state)

    # Prometheus: predictions by decision, and the inputs and output
    # watched for drift (amount, channel and merchant region, score).
    PREDICTION_COUNT.labels(
        model_version=model_version,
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
        "model_version": model_version,
        "app_version": APP_VERSION,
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
        model_version=model_version,
    )

    return {
        "fraud_score": score,
        "threshold": app.state.threshold,
        "flag_for_review": flag_for_review,
        "model": ("base + velocity" if state["columns"] == COLUMNS
                  else f"variant with {len(state['columns'])} features"),
        "model_version": model_version,
        "app_version": APP_VERSION,
        "request_id": request_id,
    }
