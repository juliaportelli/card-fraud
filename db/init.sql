-- Runs once, when the database is first created (empty volume).
-- One row per prediction. transaction_id lets a prediction be matched
-- with its confirmed outcome once the chargeback arrives (label delay).
CREATE TABLE predictions (
    id SERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    request_id TEXT NOT NULL,
    transaction_id TEXT,
    amount DOUBLE PRECISION NOT NULL,
    fraud_score DOUBLE PRECISION NOT NULL,
    threshold DOUBLE PRECISION NOT NULL,
    decision TEXT NOT NULL,
    model_version TEXT NOT NULL
);

CREATE INDEX predictions_transaction_id ON predictions (transaction_id);

-- Session 06: MLflow keeps its runs and registry in a second database.
CREATE DATABASE mlflow;
