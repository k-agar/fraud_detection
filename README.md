# Real-Time Fraud Detection System

A transaction risk scoring application that combines machine learning, time-aware SQL features, a FastAPI service, PostgreSQL, Redis, and a monitoring dashboard.

The goal is to prioritize suspicious payments for review rather than simply classify every transaction with a fixed 0.5 cutoff. The application estimates fraud probability, applies a cost-sensitive decision threshold, explains the score and records the decision for later inspection.

## Results

The benchmark uses the public [PaySim dataset](https://www.kaggle.com/datasets/ealaxi/paysim1), a synthetic mobile-money transaction dataset. All 6,362,620 transactions were processed by the point-in-time feature pipeline; 8,213 (0.129%) were labeled as fraud.

Four approaches were compared using three expanding-window validation folds. The best supervised model, XGBoost with class weighting, was calibrated and its threshold was selected on two separate chronological periods.

| Model | Mean validation average precision |
| --- | ---: |
| Logistic regression, class weighted | 0.201 |
| Logistic regression, SMOTE | 0.284 |
| XGBoost, class weighted | **0.882** |
| Isolation Forest | 0.047 |

The selected model was evaluated on an untouched final period of **1,293,523 transactions**, including 4,258 labeled frauds.

| Metric | Result |
| --- | ---: |
| Average precision (area summary of the precision-recall curve) | 0.9577 |
| ROC-AUC | 0.9992 |
| Precision | 75.42% |
| Recall | 96.05% |
| F1 score | 0.8450 |
| Brier score | 0.000710 |
| Review threshold | 0.03384 |

| | Predicted allow | Predicted review |
| --- | ---: | ---: |
| Legitimate | 1,287,932 | 1,333 |
| Fraud | 168 | 4,090 |

These are measured offline results, not production outcomes. Model fitting, calibration, threshold tuning and each validation fold used a deterministic sample of at most 400,000 rows per time slice; all labeled rows in the final test period were evaluated. The full results, split counts, SHAP importances and drift measurements are in [models/paysim/report.json](models/paysim/report.json).

PaySim is simulated and has some strong associations between fraud and account balance. Results should not be assumed to generalize to actual banking transactions.

## Architecture

```text
Offline
PaySim CSV --> normalized historical transactions
                  |
                  v
           SQL window features
                  |
                  v
    expanding-window model comparison
                  |
        calibration and threshold tuning
                  |
                  v
         versioned model + PSI baseline

Online
Dashboard / API client
         |
         v
      FastAPI ---- Redis (idempotent response cache)
         |
         v
 PostgreSQL account lock + indexed transaction history
         |
         v
 XGBoost + calibration + threshold + TreeSHAP
         |
         v
 Persist transaction and decision atomically
         |
         v
 Live transaction log and PSI monitoring
```

## Getting started

The repository includes the fitted PaySim XGBoost model in its native JSON format, the calibration parameters and the benchmark report. No dataset download or model training is required to try the application.

### Run with Docker

Docker Compose starts the application, PostgreSQL and Redis.

```bash
git clone https://github.com/k-agar/fraud_detection.git
cd fraud_detection
docker compose up --build
```

Open http://localhost:8000 for the dashboard and http://localhost:8000/docs for the interactive API documentation.

The provided database credentials and exposed ports are for local development only. The database is initially empty; sample transactions can be scored directly from the dashboard. Load historical data separately if you want realistic account histories.

### Run locally without Docker

Python 3.12 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn fraud.api:app --host 127.0.0.1 --port 8000
```

Without a database URL the service uses a local SQLite file and disables Redis. This mode is intended for demonstrations and unit tests, not production concurrency or database performance comparisons.

## Data and training

PaySim was created to study mobile-money fraud without releasing real customers' private transaction logs. The raw CSV is not committed to this repository.

```bash
python scripts/download_paysim.py
python -m fraud.data paysim data/paysim_raw.csv
python -m fraud.data features
python -m fraud.train --cap 400000 --source paysim
```

The downloader uses the public dataset endpoint. If the endpoint requires authentication in your environment, download the CSV from the [dataset page](https://www.kaggle.com/datasets/ealaxi/paysim1) and pass its path to the normalization command.

The project also provides a deterministic generator for experimentation without an external dataset:

```bash
python -m fraud.data generate --rows 50000
python -m fraud.data features
python -m fraud.train --cap 20000 --source synthetic
```

The generator defaults to 6,362,620 rows if no size is supplied. Generated examples are independent of PaySim and should not be confused with the reported PaySim benchmark.

The trained artifact, holdout report and optionally a portable XGBoost export are written to `artifacts/`. To use a new local model instead of the bundled PaySim model:

```bash
MODEL_PATH=artifacts/model.joblib REPORT_PATH=artifacts/report.json uvicorn fraud.api:app --host 127.0.0.1 --port 8000
```

Only load joblib files produced by trusted training code. The bundled model avoids Python pickle deserialization by using XGBoost JSON.

### Point-in-time feature engineering

The feature query in [sql/features.sql](sql/features.sql) runs on PostgreSQL or DuckDB. Data normalization converts the source steps to Unix seconds and standardizes transaction types, preserving the label separately.

The input features are:

- Transaction amount, starting balance and amount-to-balance ratio.
- Time of day and one-hot transaction type.
- Count and total amount of transactions in the previous hour and 24 hours.
- Mean transaction amount over the previous 24 hours.

Window frames include only events strictly earlier than the current timestamp. PaySim timestamps are hourly, so transactions in the same simulated hour are excluded from one another's history. This prevents same-step information from leaking into the feature vector. Some PaySim accounts have little historical activity; the velocity features are more useful on data with recurring account IDs.

The fraud label, simulator fraud flag, and post-transaction balances are deliberately excluded from the input features. The online API uses the same lookback intervals and feature order as training.

### Model selection and calibration

The training process follows this sequence:

1. Split chronologically into approximately 60% model development, 10% calibration, 10% threshold tuning and 20% final evaluation. All events at a timestamp stay on one side of each boundary.
2. Within the development period, compare candidates with expanding-window validation using average precision, which is the primary metric for imbalanced data.
3. Apply class weights or SMOTE **only to the training portion** of each fold. SMOTE is a baseline; interpolation over one-hot inputs can yield fractional category indicators, one reason to compare it against weighting.
4. Fit the selected supervised model on the development period, then learn a sigmoid calibration mapping on the separate calibration period.
5. Choose the review threshold by minimizing `FP × C_FP + FN × C_FN` on the threshold-tuning period. The example costs are 1 and 25, in arbitrary units; they are not estimated banking losses.
6. Evaluate the frozen model and threshold on the entire final chronological test period.

Isolation Forest is an anomaly-detection baseline trained on known normal training transactions. It is reported alongside the supervised methods but is not a candidate for the calibrated production-style classifier.

## Database and serving

The PostgreSQL schema partitions the transaction table by event time, with monthly partitions provisioned ahead of ingestion. A composite index on `(account_id, event_time DESC)` including the amount supports the account-history lookup. Date-bounded queries allow PostgreSQL to prune irrelevant partitions.

To load the normalized dataset into the Docker database (after starting Compose):

```bash
export DATABASE_URL='postgresql://fraud:local-development-only@localhost:5432/fraud'
python -m fraud.ingest --input data/transactions.csv
python -m fraud.data features --database-url "$DATABASE_URL"
```

The ingest command uses PostgreSQL COPY and analyzes the loaded table. The default partition is a fallback for events outside provisioned months; populated default ranges require explicit migration before new partitions are attached. Bulk loading should be done before live serving; do not reset a database while requests are active.

The scoring service uses a connection pool and a transaction-ID advisory lock, then acquires a row-level lock for the source account. It reads prior activity, performs inference and persists the transaction and its decision in the same database transaction. This serializes conflicting requests for one account while allowing independent accounts to proceed concurrently. Out-of-order events are rejected because historical point-in-time features would otherwise change.

Redis caches committed responses by the canonical request fingerprint for five minutes. Exact retries can bypass inference and storage; new transactions always query authoritative history. The database independently enforces idempotency. Reusing an ID with different input returns HTTP 409. Redis errors fall back to the database rather than causing duplicate decisions.

### API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Service, database and cache status |
| POST | `/v1/score` | Score and persist a new transaction |
| GET | `/v1/transactions` | Recent stored scoring decisions |
| GET | `/v1/summary` | Counts of scored and flagged transactions |
| GET | `/v1/metrics` | Recorded offline model metrics |
| GET | `/v1/drift` | PSI for recent live feature vectors |

Example request:

```bash
curl -X POST http://localhost:8000/v1/score \
  -H 'Content-Type: application/json' \
  -d '{
    "transaction_id": "live-example-001",
    "account_id": "demo-account",
    "event_time": 1760000000,
    "kind": "TRANSFER",
    "amount": 1500,
    "balance_before": 12000
  }'
```

The response contains a calibrated fraud probability, the model version, the decision threshold, a review/allow decision, feature values and ranked SHAP contributions. Contributions describe the **raw model margin**, not the probability after calibration. A review flag is a recommendation to investigate, not proof that fraud occurred.

## Performance and monitoring

The dashboard displays real scoring results, local SHAP contributions, offline model metrics, and feature-level Population Stability Index values. PSI uses frozen bins from the training reference distribution; it reports insufficient data until 30 scored requests are available. The operational bands (0.10 and 0.25) are monitoring heuristics, not statistical proof of drift or model degradation.

Measure API latency against the running Compose service:

```bash
python -m scripts.benchmark --requests 250 --concurrency 8
```

The benchmark reports p50, p95, p99, throughput and cache hits separately for unique requests and idempotent retries. This uses HTTP and includes scoring, SHAP and persistence.

To capture the actual PostgreSQL execution plan for a feature lookup:

```bash
python -m scripts.query_plan --account C123456 --event-time 1737000000
```

Set `DATABASE_URL` first and substitute an account that exists in your loaded data.

The [verified GitHub Actions run](https://github.com/k-agar/fraud_detection/actions/runs/50618188259) started FastAPI, PostgreSQL 16 and Redis 7 and benchmarked 200 requests per phase with eight concurrent workers.

| HTTP benchmark | p50 | p95 | p99 | Requests/sec | Cache hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| New transactions | 37.39 ms | 50.00 ms | 61.88 ms | 206.71 | 0/200 |
| Exact retries | 8.66 ms | 12.93 ms | 19.74 ms | 816.02 | 200/200 |

The hosted benchmark used a small test database, not a PostgreSQL table populated with all 6.36 million historical rows. It measures the local HTTP serving path in the CI environment, not production service latency or a quantified index speedup. The separate [local ASGI/SQLite run](docs/local-latency.json) excludes the network and Redis.

## Tests

```bash
python -m pytest -q
```

The tests cover offline/online feature parity (including boundary conditions), threshold-cost minimization, PSI, SHAP additivity, a small end-to-end training run, request validation, idempotency and concurrent retries. A PostgreSQL/Redis integration test runs when dedicated `TEST_DATABASE_URL` and `TEST_REDIS_URL` variables are set. The GitHub Actions workflow provides those services. All 11 tests passed in the [verified integration run](https://github.com/k-agar/fraud_detection/actions/runs/50618188259).

## Repository structure

```text
fraud/                  preprocessing, training, inference, API, and storage
sql/                    partitioned schema and window feature query
models/paysim/          bundled native model, calibration, and measured results
web/                    dashboard served by FastAPI
scripts/                data download, latency benchmark, and query-plan capture
tests/                  unit and integration tests
docs/                   evaluation and local latency evidence
compose.yaml            local PostgreSQL, Redis, and API environment
```

## Scope and limitations

This is a research and demonstration project, not a production fraud prevention service. It has not been tested with live bank customers. Calibration, the operating threshold, drift bands and financial costs need to be validated against real data. A deployed service would additionally need authentication, authorization, encrypted transport, secrets management, audit policies, durable monitoring, incident response and independent model governance.

The PaySim source is credited to Edgar Alonso Lopez-Rojas, Ahmad Elmir and Stefan Axelsson, *PaySim: A Financial Mobile Money Simulator for Fraud Detection* (2016). The dataset is available through its linked Kaggle data page; consult its applicable terms before redistribution.
