import logging
import os

import psycopg

logger = logging.getLogger(__name__)

INSERT_SQL = """
    INSERT INTO predictions (
        request_id, transaction_id, amount, fraud_score,
        threshold, decision, model_version
    )
    VALUES (%s, %s, %s, %s, %s, %s, %s)
"""


def save_prediction(
    request_id,
    transaction_id,
    amount,
    fraud_score,
    threshold,
    decision,
    model_version,
):
    """Store one prediction. Never fails the request if the DB is down."""
    url = os.environ.get("DATABASE_URL")

    if not url:
        logger.debug("DATABASE_URL not set; prediction not stored")
        return

    try:
        with psycopg.connect(url) as conn:
            conn.execute(
                INSERT_SQL,
                (
                    request_id,
                    transaction_id,
                    amount,
                    fraud_score,
                    threshold,
                    decision,
                    model_version,
                ),
            )
    except psycopg.Error:
        logger.exception("Could not store the prediction")
