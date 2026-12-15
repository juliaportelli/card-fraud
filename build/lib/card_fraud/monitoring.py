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

# Input: transaction amount. Finer buckets where most amounts fall
# (EUR 0-100); negative amounts are refunds.
INPUT_AMOUNT = Histogram(
    "fraud_input_amount",
    "Distribution of transaction amounts submitted for scoring",
    buckets=(
        -500, -100, -10, 0, 5, 10, 20, 30, 50, 75,
        100, 200, 500, 1000, 5000, float("inf"),
    ),
)

# Input: where and how the transaction happens. In this dataset the fraud
# mechanism moves from online (2015-2016) to chip at a foreign merchant
# (2017-2018) while the amount distribution does not move at all
# (amount PSI 0.00), so the channel and merchant region are the inputs
# that can show the regime change.
INPUT_TRANSACTIONS = Counter(
    "fraud_input_transactions",
    "Transactions scored, by channel and merchant region",
    ["use_chip", "merchant_region"],
)

# Output: the model's score. The notebook's one early warning of the 2017
# failure is the score distribution drifting (score PSI 0.08 -> 0.21).
# Buckets are fine at the low end, where almost all scores fall, and
# include the 0.05 operating threshold.
SCORE = Histogram(
    "fraud_score",
    "Distribution of fraud scores returned",
    buckets=(
        0.0001, 0.0005, 0.001, 0.005, 0.01, 0.02,
        0.05, 0.1, 0.2, 0.5, 1.0,
    ),
)
