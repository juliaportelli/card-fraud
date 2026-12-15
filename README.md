# ARI3217 — Card Fraud Detection

## Project overview

This project packages, serves and monitors the given card-fraud scoring model
(Task 02) for ARI3217 — AI Enterprise Architectures and Transformation,
University of Malta.

It includes a reusable Python package, automated tests, a FastAPI prediction
service in a Docker container, PostgreSQL storage of every prediction, and a
Prometheus and Grafana monitoring stack, all started with `docker compose`.

## Data

- **Source:** Kaggle, [Financial Transactions Dataset: Analytics](https://www.kaggle.com/datasets/computingvictor/transactions-fraud-datasets)
  (`computingvictor/transactions-fraud-datasets`), licence Apache-2.0.
  Synthetic (an IBM-generated card-transaction corpus); no real customers.
- **Obtaining it:** place the raw files in `data/raw/`
  (`transactions_data.csv`, `train_fraud_labels.json`, `cards_data.csv`,
  `users_data.csv`, `mcc_codes.json`), or let `get_raw` download them with
  `kagglehub`. Set `DATASETS_TASKS_DATA` in `.env` if the data lives elsewhere.
  Raw and processed data are never committed. Checksums of the files used are
  in `evidence/dataset_checksums.txt`.
- **Window:** `WINDOW_START` 2015-01-01 to `WINDOW_END` 2019-01-01 (exclusive),
  5,574,282 transactions.
- **Splits (forward in time, labelled rows only):**
  training Jan–Oct 2015, validation Nov–Dec 2015, test 2016.
- **Production stream:** 2017–2018, plus the 33 % unlabelled rows, which are
  scored but never trained on.
- Card numbers, CVVs and expiry dates are dropped on load.

## Machine-learning approach

The given LightGBM model uses 19 features (14 base and 5 transaction-velocity
features), packaged unchanged from the task notebook.

| Metric (test, 2016) | Base | Base + velocity |
|---|---:|---:|
| AUPRC | 0.654426 | 0.780674 |
| ROC-AUC | 0.976733 | 0.994075 |
| Precision at capacity | 0.174135 | 0.200820 |
| Recall at capacity | 0.781046 | 0.900735 |

Capacity: 30 alerts a day, 10,980 over 2016. The served model (base + velocity)
flags a transaction for analyst review when its score is at least 0.05.

## Installation

Requires Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip install -e ".[dev]"
cp env.example .env        # then set the passwords in .env
```

- `requirements.txt` pins only what the API image needs (used by the Dockerfile).
- `requirements-dev.txt` pins the full development environment
  (tests, notebooks, benchmarks).

After adding a dependency to `pyproject.toml`, regenerate both:

```bash
python -m pip freeze --exclude-editable > requirements-dev.txt
# requirements.txt: in a clean venv
#   pip install -c requirements-dev.txt . && pip freeze --exclude-editable
```

## Reproducing training

```bash
card-fraud-train                    # the given model, recorded in MLflow
card-fraud-train --write-evidence   # also rewrite the Entry 1 evidence files
```

Loads the window, builds the 19 features, creates the chronological splits,
trains both models, chooses the operating point on the validation months
(notebook Section 5: the cheapest threshold within the analysts' capacity),
scores the frozen 2016 holdout, applies the gate, and writes
`models/packaged_*.joblib`. With `--write-evidence` it also rewrites
`evidence/packaged_model_results.csv`, `evidence/packaged_operating_point.json`
and `evidence/training_manifest.json` (with the Git commit and total runtime);
this is opt-in because a run that changes tracked files leaves the tree dirty,
and a run from a dirty tree cannot be registered. It warns if the chosen
threshold differs from the one served in `config/config.yaml`, logs to stdout
and exits with code 1 if anything fails. See *Experiment tracking* below.

Card numbers, CVVs, expiry dates and client addresses are excluded when the
reference tables are read (`usecols`), so they are never loaded.

## Automated tests

```bash
python -m pytest
```

The suite covers data handling (missing labels, negative amounts, card
secrets never loaded), the features (as-of rule, no side effects, tied
timestamps, forbidden trap features), the operating point and PSI, training
determinism, the API, training-serving consistency and the monitoring
metrics. Tests that need the trained model are skipped until
`card-fraud-train` has been run, and the replay of real 2016 transactions
through the API (`tests/test_serving_consistency.py`) is skipped when the
dataset is not present.

## Running the API on its own

```bash
MODEL_URI=models/packaged_velocity.joblib python -m uvicorn card_fraud.api:app --host 127.0.0.1 --port 8000
```

`MODEL_URI` names the model: a local file, as here, or a registry alias such as
`models:/card_fraud@champion` (the default, used by compose).

- `GET /health` — liveness: the process is running
- `GET /ready` — readiness: a model is loaded, and which version (503 until then)
- `POST /predict` — fraud score for one transaction
- `GET /metrics` — Prometheus metrics

A request carries raw values, not features: the transaction as the
authorisation switch sees it, the card's record from the cards table, and the
five velocity features from the card's history (`evidence/api_test_request.json`):

```json
{
  "transaction_id": "15473157",
  "transaction": {"amount": 17.4, "timestamp": "2015-01-01T11:20:00",
                  "use_chip": "Swipe Transaction", "mcc": "5812",
                  "errors": "", "merchant_state": "VA"},
  "card": {"card_type": "Credit", "card_brand": "Amex",
           "has_chip": "YES", "credit_limit": 33900.0},
  "history": {"secs_since_prev": 10000000.0, "card_txn_count_prior": 0,
              "amount_vs_card_mean_prior": 17.4,
              "new_merchant_for_client": 1, "n_24h_prior": 0}
}
```

The API derives the base features (`log_abs_amount`, `is_refund`, `hour`,
`dow`, `has_error`, the mapped categories) with the same functions as
training, `transaction_features` and `card_features` in `features.py`, so the
two cannot drift apart. It rejects, with status 422, missing or extra fields,
categories never seen in training, a timestamp with a time zone and negative
history values.

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d @evidence/api_test_request.json
```

## Running the full service with docker compose

The image holds code only (Session 06). The API loads the registry's champion
when it starts, so register a model and name a champion first (see
*Experiment tracking*), then:

```bash
make up                                      # db, mlflow and the API
docker compose --profile monitoring up -d    # also Prometheus and Grafana
docker compose ps
```

This starts `card-fraud-api` (image `card-fraud-api:<version>`, port 8002),
`db` (PostgreSQL 18, no published port) and `mlflow` (port 5000); with the
monitoring profile also `prometheus` (port 9090) and `grafana` (port 3000).
`DB_PASSWORD` and `GRAFANA_ADMIN_PASSWORD` are read from `.env`.

Check the stored predictions:

```bash
docker compose exec db psql -U fraud -d fraud \
  -c "SELECT * FROM predictions ORDER BY id DESC LIMIT 5;"
```

Stop everything with `docker compose down` (add `-v` to delete the stored
predictions as well, for example after changing `db/init.sql`).

## The pipeline

One command runs every check, in order, and stops at the first failure
(Session 05). Each target can also be run on its own.

| Target | What it does | Fails when |
|---|---|---|
| `make lint` | `ruff` checks the code (rule set pinned in `pyproject.toml`) | A rule is broken |
| `make test` | `pytest` runs every test | Any test fails |
| `make validate` | `card-fraud-validate`: the data contract (pandera) on the transaction window and the cards table, and the split check | A column, a quirk (refund sign, missing labels, card secrets) or the split is invalid |
| `make gate` | `card-fraud-gate`: trains, scores the frozen 2016 holdout and applies the gate (ADR 0001) | Exit 1: below the threshold or no better than the base-only model; exit 2: the holdout changed; exit 3: no data |
| `make build` | Builds `card-fraud-api:<version>` and `<version>-<commit>`, the version read from `pyproject.toml` | The image does not build |
| `make ci` | All of the above | Any step fails |

`make gate GATE_SPLIT=random` scores the notebook's random split (Trap 3) for
comparison; it never blocks a release. Both write `evidence/gate_<split>.json`.

The holdout is every labelled transaction of 2016. Its fingerprint (SHA-256 of
the canonical id, date, label table) is in `config/config.yaml`, written once
by `card-fraud-holdout freeze`; `card-fraud-holdout check` (or `make holdout`)
verifies it.

## Continuous integration

`.github/workflows/ci.yml` runs `make ci` on every push and pull request, on a
fresh GitHub machine. The dataset is not in the repository: the workflow
downloads it from Kaggle with `kagglehub`, using the repository secrets
`KAGGLE_USERNAME` and `KAGGLE_KEY`, and caches it between runs. On a push to
`main` that passes, it publishes the image to
`ghcr.io/<owner>/card-fraud-api:<version>` and `:<version>-<commit>`. To
release a new version, change `version` in `pyproject.toml` and push.

`main` is protected: a pull request can only be merged when the `ci` check
passes.

## Experiment tracking and the registry

MLflow (Session 06) runs as a compose service at http://localhost:5000, with
its records in the `mlflow` database of the same PostgreSQL and its model files
in a volume. Set `MLFLOW_TRACKING_URI=http://localhost:5000` in `.env`.

```bash
docker compose up -d db mlflow
card-fraud-train                               # the given model
card-fraud-train --variant base                # the gate's reference: tracked, never registered
card-fraud-train --variant no-credit-limit     # task C1
card-fraud-registry register                   # registers the last run, only if it passed the gate
                                               # and came from committed code (or: make register)
card-fraud-registry alias champion 1
card-fraud-registry card 1 docs/model_card.md
card-fraud-registry show
```

Every run records its parameters, its metrics on the holdout (and the base-only
model's), the Git commit and whether the tree was dirty, the SHA-256 of the raw
files and of the holdout, the gate decision, the feature schema and the model.

**Rolling back:** `make champion V=<version>` moves the alias and restarts the
API, which loads the champion at start-up. `/ready` and every stored prediction
name the version being served.

## Monitoring plan

`card-fraud-drift` (or `make drift`) runs the frozen model over 2016–2018 and
writes `evidence/drift_monthly.csv` and `evidence/drift_vs_recall.png`: PSI of
the score, channel, merchant region and amount against the training months,
next to precision and recall backfilled once labels are complete. The plan,
its thresholds and the retraining trigger are in `docs/monitoring_plan.md`;
the model card is `docs/model_card.md`; decisions are in `docs/decisions/`.

## Monitoring

Open <http://localhost:3000> (user `admin`, password from `.env`). The
**ARI3217 — Card Fraud Monitoring** dashboard and the Prometheus data source
are provisioned from `monitoring/grafana/`, so nothing has to be set up by
hand. It shows:

- the service: requests per second and p95 latency;
- the output: share of transactions sent for review, mean and p95 fraud score;
- the inputs: average amount and its distribution over the last 5 minutes,
  the channel mix (chip, swipe, online) and the merchant region mix (online,
  US, foreign).

The channel and region panels matter for this dataset: from 2017 the fraud
mechanism moves from online to chip at a foreign merchant while the amount
distribution does not move at all (amount PSI 0.00), so the amount panels
alone would miss the change.

Generate realistic traffic by replaying real transactions (needs the data):

```bash
# ordinary traffic: the 2016 test year
python benchmarks/replay_traffic.py --year 2016 --rate 5 --duration 300

# drift run: 2017, when the fraud mechanism changes
python benchmarks/replay_traffic.py --year 2017 --rate 5 --duration 300
```

Each run saves its latency (p50, p95, p99), throughput and review share to
`evidence/replay_<year>_benchmark.json`.

## Performance evaluation

Earlier benchmarks repeated one pre-engineered transaction against the
container:

| Metric | Sequential requests | 10 concurrent requests |
|---|---:|---:|
| Requests | 200 | 200 |
| Mean latency | 9.982 ms | 145.489 ms |
| p95 latency | 15.845 ms | 195.998 ms |
| Throughput | 99.977 req/s | 67.252 req/s |
| Failed requests | 0 | 0 |

The Docker image (`card-fraud-api:0.2`) was approximately 1,196.85 MiB.

## Reproducibility

A fresh Git clone was installed into a separate Python 3.12.3 environment;
the tests passed and the original predictive metrics were reproduced
(`evidence/fresh_copy_reproduction.json`). The reproduction reused the local
dataset rather than downloading it again. The local API and the container
give the same fraud score as the offline model for a prepared transaction.

## Limitations

- The five velocity features need the card's history, so the API receives
  them from the caller; in a real deployment they would come from a
  low-latency feature store. The base features are derived by the API itself.
- A category never seen in training (a new MCC or merchant country) is
  rejected rather than scored.
- Benchmarks ran in a local Docker environment.
- Concurrent latency rises substantially compared with sequential requests.
- The cause of an earlier container exit code 255 has not been fully
  established.

## Responsible deployment

The model supports human review rather than automatically declining
transactions. Deployment needs privacy safeguards, monitoring with the label
delay handled explicitly, auditability, clear explanations of limitations and
a procedure for incorrect fraud alerts.
