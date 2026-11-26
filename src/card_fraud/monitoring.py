from prometheus_client import Counter, Histogram

REQUEST_COUNT = Counter(
    "fraud_api_requests_total",
    "Total HTTP requests received by the fraud API",
    ["method", "endpoint", "status"],
)

# Finer buckets around 5-100 ms, so the p95 estimated by Prometheus
# is close to the p95 measured by the benchmarks.
REQUEST_LATENCY = Histogram(
    "fraud_api_request_duration_seconds",
    "Fraud API HTTP request duration in seconds",
    ["endpoint"],
    buckets=(
        0.005, 0.01, 0.015, 0.02, 0.03, 0.05,
        0.075, 0.1, 0.2, 0.5, 1.0, 2.5,
    ),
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
