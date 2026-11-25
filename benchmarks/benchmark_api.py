
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = PROJECT_ROOT / "evidence"
URL = "http://127.0.0.1:8002/predict"

WARMUP_REQUESTS = 20
MEASURED_REQUESTS = 200

payload = json.loads(
    (EVIDENCE / "api_test_request.json").read_text(
        encoding="utf-8"
    )
)

latencies_ms = []
scores = []

with httpx.Client(timeout=30.0) as client:
    for _ in range(WARMUP_REQUESTS):
        response = client.post(URL, json=payload)
        response.raise_for_status()

    start = time.perf_counter()

    for _ in range(MEASURED_REQUESTS):
        request_start = time.perf_counter()

        response = client.post(URL, json=payload)
        response.raise_for_status()

        latency = (
            time.perf_counter() - request_start
        ) * 1000

        latencies_ms.append(latency)
        scores.append(response.json()["fraud_score"])

    elapsed = time.perf_counter() - start

assert np.allclose(scores, scores[0], rtol=0, atol=1e-12)

report = {
    "timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "endpoint": URL,
    "workload": "single client, sequential repeated transaction",
    "warmup_requests": WARMUP_REQUESTS,
    "measured_requests": MEASURED_REQUESTS,
    "successful_requests": len(latencies_ms),
    "mean_latency_ms": round(statistics.mean(latencies_ms), 3),
    "median_latency_ms": round(statistics.median(latencies_ms), 3),
    "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 3),
    "p99_latency_ms": round(float(np.percentile(latencies_ms, 99)), 3),
    "min_latency_ms": round(min(latencies_ms), 3),
    "max_latency_ms": round(max(latencies_ms), 3),
    "throughput_requests_per_second": round(
        MEASURED_REQUESTS / elapsed, 3
    ),
    "prediction_consistent": True,
}

output = EVIDENCE / "docker_monitored_latency_benchmark.json"
output.write_text(
    json.dumps(report, indent=4),
    encoding="utf-8",
)

print(json.dumps(report, indent=4))
print("\nPerformance evidence saved:", output)
