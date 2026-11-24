import json
import math
from contextlib import asynccontextmanager
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

from card_fraud.config import load_config
from card_fraud.features import BASE, VELOCITY


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    features: dict[str, Any]


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = load_config()

    model_path = (
        config["paths"]["model_dir"]
        / "packaged_velocity.joblib"
    )

    schema_path = (
        config["paths"]["evidence_dir"]
        / "feature_schema.json"
    )

    app.state.model = joblib.load(model_path)

    with schema_path.open("r", encoding="utf-8") as f:
        app.state.schema = json.load(f)

    app.state.threshold = float(
        config["operations"]["threshold"]
    )

    yield


app = FastAPI(
    title="Card Fraud Scoring API",
    version="0.1.0",
    lifespan=lifespan,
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
            if isinstance(value, bool) or not isinstance(
                value, (int, float)
            ):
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

    score = float(
        app.state.model.predict_proba(frame)[0, 1]
    )

    return {
        "fraud_score": score,
        "threshold": app.state.threshold,
        "flag_for_review": score >= app.state.threshold,
        "model": "base + velocity",
    }