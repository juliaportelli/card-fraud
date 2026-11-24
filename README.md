# ARI3217 — Card Fraud Detection

## Project overview

This project demonstrates a reproducible machine-learning pipeline for card-fraud detection using the Financial Transactions Dataset: Analytics.

The project was developed as part of ARI3217 — AI Enterprise Architectures and Transformation at the University of Malta.

The implementation includes a LightGBM fraud-scoring model, reusable Python package, automated tests, FastAPI prediction service and Docker container.

## Machine-learning approach

The model uses 19 engineered features, including five historical transaction-velocity features.

The dataset is evaluated using chronological training, validation and test splits rather than a random split.

Two LightGBM models are compared:

- Base model
- Base model with transaction-velocity features

### Evaluation results

| Metric | Base | Base + velocity |
|---|---:|---:|
| AUPRC | 0.654426 | 0.780674 |
| ROC-AUC | 0.976733 | 0.994075 |
| Precision at capacity | 0.174135 | 0.200820 |
| Recall at capacity | 0.781046 | 0.900735 |

## Installation

Requires Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

The dataset must be obtained separately. Raw and processed datasets are excluded from Git.

Set the dataset location using the `DATASETS_TASKS_DATA` environment variable when necessary.

## Reproducing training

```bash
card-fraud-train
```

This command loads the dataset, constructs the original 19 features, creates chronological splits, trains both models and saves the evaluation results.

## Automated tests

```bash
python -m pytest tests/ -v
```

The test suite covers data integrity, feature engineering, model evaluation and API behaviour.

Some API tests require locally generated model and evidence artefacts.

## Running the API

The FastAPI application accepts 19 pre-engineered transaction features.

```bash
python -m uvicorn card_fraud.api:app --host 127.0.0.1 --port 8000
```

The API exposes:

- `GET /health` — health check
- `POST /predict` — fraud-risk prediction

The prediction endpoint uses the trained velocity model and an operating threshold of 0.05.

## Docker deployment

Build the Docker image:

```bash
docker build -t card-fraud-api:0.2 .
```

Start the container:

```bash
docker run -d --name card-fraud-container -p 127.0.0.1:8001:8000 card-fraud-api:0.2
```

Test the container:

```bash
curl http://127.0.0.1:8001/health
```

The Docker image includes the packaged application, trained model and categorical feature schema.

## Reproducibility

A fresh Git clone was installed into a separate Python environment using Python 3.12.3.

The five initial automated tests passed, and the original predictive metrics were reproduced.

The reproduction reused the original locally available dataset rather than independently downloading it.

An additional comparison confirmed that the local API and Docker container produce the same fraud score as the offline model for one prepared transaction.

## Performance evaluation

The Dockerised prediction service was benchmarked locally.

| Metric | Sequential requests | 10 concurrent requests |
|---|---:|---:|
| Requests | 200 | 200 |
| Mean latency | 9.982 ms | 145.489 ms |
| p95 latency | 15.845 ms | 195.998 ms |
| Throughput | 99.977 req/s | 67.252 req/s |
| Failed requests | 0 | 0 |

The benchmark used a single repeated pre-engineered transaction. It does not represent a sustained production workload.

The Docker image size was approximately 1,196.85 MiB.

## Limitations

- The API requires pre-engineered features rather than raw transactions.
- Historical velocity features require an external transaction-history mechanism in a real deployment.
- The feature-based API has not been validated as a complete real-time authorisation system.
- Benchmarking was performed in a local Docker environment.
- Concurrent latency increased substantially compared with sequential requests.
- Prediction logging, persistent monitoring and production-grade security controls require further implementation.
- The cause of an earlier container exit code 255 has not been fully established.

## Evidence

Reproducibility, feature equivalence, prediction consistency and performance measurements are recorded in the `evidence/` directory.

## Responsible deployment

The fraud-scoring model should support human review rather than automatically declining transactions without appropriate governance.

Deployment should include privacy safeguards, model monitoring, auditability, clear explanations of limitations and procedures for managing incorrect fraud alerts.