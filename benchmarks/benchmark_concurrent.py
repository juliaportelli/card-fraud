
import asyncio
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"

URL = "http://127.0.0.1:8002/predict"
CONCURRENCY = 10
REQUESTS = 200

payload = json.loads(
    (EVIDENCE / "api_test_request.json").read_text(
        encoding="utf-8"
    )
)

latencies = []
scores = []
failures = []


async def main():
    semaphore = asyncio.Semaphore(CONCURRENCY)

    async with httpx.AsyncClient(
        timeout=30.0,
        limits=httpx.Limits(
            max_connections=CONCURRENCY
        ),
    ) as client:

        async def send_one():
            async with semaphore:
                start = time.perf_counter()

                try:
                    response = await client.post(
                        URL,
                        json=payload,
                    )
                    response.raise_for_status()

                    elapsed_ms = (
                        time.perf_counter() - start
                    ) * 1000

                    latencies.append(elapsed_ms)
                    scores.append(
                        response.json()["fraud_score"]
                    )

                except Exception as exc:
                    failures.append(str(exc))

        start = time.perf_counter()

        await asyncio.gather(
            *(send_one() for _ in range(REQUESTS))
        )

        elapsed = time.perf_counter() - start

    report = {
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "workload": "10 concurrent clients, repeated transaction",
        "concurrency": CONCURRENCY,
        "total_requests": REQUESTS,
        "successful_requests": len(latencies),
        "failed_requests": len(failures),
        "mean_latency_ms": (
            round(statistics.mean(latencies), 3)
            if latencies else None
        ),
        "p95_latency_ms": (
            round(float(np.percentile(latencies, 95)), 3)
            if latencies else None
        ),
        "p99_latency_ms": (
            round(float(np.percentile(latencies, 99)), 3)
            if latencies else None
        ),
        "throughput_requests_per_second": round(
            len(latencies) / elapsed, 3
        ),
        "prediction_consistent": (
            bool(np.allclose(scores, scores[0], rtol=0, atol=1e-12))
            if scores else False
        ),
        "failure_examples": failures[:5],
    }

    output = (
        EVIDENCE / "docker_concurrent_benchmark.json"
    )

    output.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=4))


asyncio.run(main())
