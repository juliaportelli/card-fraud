"""Replay real transactions through the fraud API at a steady rate.

Unlike benchmark_api.py, which repeats one transaction, this samples real
transactions from one year of the stream, so the dashboard's amount panel,
the decision counts and the stored predictions reflect a realistic mix.

    # ordinary traffic: the 2016 test year
    python benchmarks/replay_traffic.py --year 2016 --rate 5 --duration 300

    # drift run: 2017, when the fraud mechanism changes
    python benchmarks/replay_traffic.py --year 2017 --rate 5 --duration 300

Each run writes evidence/replay_<year>_benchmark.json with the p50/p95/p99
latency, throughput, failures and the share of transactions sent for review.
"""

import argparse
import json
import statistics
import time
from datetime import datetime, timezone

import httpx
import numpy as np
import pandas as pd

from card_fraud.config import load_config
from card_fraud.data import load_reference_tables, load_window
from card_fraud.features import BASE, VELOCITY, build_features

COLUMNS = BASE + VELOCITY


def to_json_value(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def sample_requests(year, n, seed):
    """Build the 19 features with the package and sample n rows of one year."""
    config = load_config()
    paths = config["paths"]
    dates = config["data"]

    tx = load_window(
        raw_dir=paths["raw_dir"],
        processed_dir=paths["processed_dir"],
        window_start=dates["window_start"],
        window_end=dates["window_end"],
    )
    cards, _, _ = load_reference_tables(paths["raw_dir"])
    X = build_features(tx, cards)

    in_year = tx["date"].dt.year == year
    if not in_year.any():
        raise SystemExit(f"No transactions in {year} inside the window")

    rows = X.loc[in_year].sample(
        n=min(n, int(in_year.sum())), random_state=seed
    )
    ids = tx.loc[rows.index, "id"]

    return [
        {
            "transaction_id": str(int(tid)),
            "features": {
                col: to_json_value(rows.at[idx, col]) for col in COLUMNS
            },
        }
        for idx, tid in zip(rows.index, ids)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8002/predict")
    parser.add_argument("--year", type=int, default=2016)
    parser.add_argument("--rate", type=float, default=5.0,
                        help="requests per second")
    parser.add_argument("--duration", type=float, default=300.0,
                        help="seconds")
    parser.add_argument("--seed", type=int, default=3217)
    args = parser.parse_args()

    n = int(args.rate * args.duration)
    print(f"Building features and sampling {n} transactions from {args.year}...")
    requests = sample_requests(args.year, n, args.seed)
    print(f"Sending {len(requests)} requests at {args.rate}/s to {args.url}")

    latencies_ms, decisions, failures = [], [], []
    interval = 1.0 / args.rate

    with httpx.Client(timeout=30.0) as client:
        start = time.perf_counter()

        for i, payload in enumerate(requests):
            due = start + i * interval
            pause = due - time.perf_counter()
            if pause > 0:
                time.sleep(pause)

            t0 = time.perf_counter()
            try:
                response = client.post(args.url, json=payload)
                response.raise_for_status()
                latencies_ms.append((time.perf_counter() - t0) * 1000)
                decisions.append(response.json()["flag_for_review"])
            except Exception as exc:
                failures.append(
                    f"{payload['transaction_id']}: {exc}"
                )

            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(requests)} sent, "
                      f"{len(failures)} failed")

        elapsed = time.perf_counter() - start

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": args.url,
        "workload": (
            f"replay of {len(requests)} real transactions sampled from "
            f"{args.year}, target {args.rate} requests/s"
        ),
        "year": args.year,
        "seed": args.seed,
        "requests": len(requests),
        "successful_requests": len(latencies_ms),
        "failed_requests": len(failures),
        "p50_latency_ms": round(float(np.percentile(latencies_ms, 50)), 3)
        if latencies_ms else None,
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 3)
        if latencies_ms else None,
        "p99_latency_ms": round(float(np.percentile(latencies_ms, 99)), 3)
        if latencies_ms else None,
        "mean_latency_ms": round(statistics.mean(latencies_ms), 3)
        if latencies_ms else None,
        "throughput_requests_per_second": round(
            len(latencies_ms) / elapsed, 3
        ),
        "review_share": round(float(np.mean(decisions)), 5)
        if decisions else None,
        "failure_examples": failures[:5],
    }

    config = load_config()
    output = (
        config["paths"]["evidence_dir"]
        / f"replay_{args.year}_benchmark.json"
    )
    output.write_text(json.dumps(report, indent=4), encoding="utf-8")

    print(json.dumps(report, indent=4))
    print("\nEvidence saved:", output)


if __name__ == "__main__":
    main()
