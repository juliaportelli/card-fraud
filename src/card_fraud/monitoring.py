
from prometheus_client import Counter, Histogram

REQUEST_COUNT = Counter(
    "fraud_api_requests_total",
    "Total HTTP requests received by the fraud API",
    ["method", "endpoint", "status"],
)

REQUEST_LATENCY = Histogram(
    "fraud_api_request_duration_seconds",
    "Fraud API HTTP request duration in seconds",
    ["endpoint"],
)

PREDICTION_COUNT = Counter(
    "fraud_predictions_total",
    "Total successful fraud predictions",
    ["model_version", "decision"],
)

INPUT_AMOUNT = Histogram(
    "fraud_input_amount",
    "Distribution of transaction amounts submitted for scoring",
    buckets=(-500, -100, -10, 0, 10, 50, 100, 500, 1000, 5000, float("inf")),
)
