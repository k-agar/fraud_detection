# Real-Time Fraud Detection System

Python · XGBoost · PostgreSQL · FastAPI · Redis · SHAP

## Run it
```bash
pip install -r requirements.txt
python run.py          # first run: builds data + trains the model (a few minutes), then serves
# open http://127.0.0.1:8000
```
API docs: http://127.0.0.1:8000/docs

## Layout
```
backend/
  app/   config, db (SQLite or partitioned PostgreSQL), cache (Redis or in-memory), features (SQL window
         functions), scorer (live features + SHAP), drift (PSI), main (FastAPI)
  ml/    generate_data.py (synthetic PaySim-style data), train.py
frontend/  index.html, style.css, app.js
run.py     one-command launcher
```

## What is implemented
- **Data**: synthetic PaySim-style transactions (200k by default). Use the real 6.3M-row PaySim file with
  `python -m backend.ml.generate_data --csv PS_20174392719_1491204439457_log.csv`, then `python -m backend.ml.train`.
- **Features**: velocity and behavioural features (24h count/sum, usual amount, time since last, balance drain) built with SQL window functions.
- **Models**: Logistic Regression, XGBoost, Isolation Forest, benchmarked with `TimeSeriesSplit`.
- **Imbalance**: SMOTE + class weighting, isotonic probability calibration, cost-sensitive threshold
  (missed fraud costs its amount, a false alarm costs a review fee).
- **Explainability**: SHAP values per prediction. **Drift**: PSI on live traffic vs. training baseline.
- **Serving**: FastAPI, Redis response cache (falls back to memory), semaphore-based concurrency control,
  p50/p95/p99 latency tracking.
- **PostgreSQL**: set `DATABASE_URL=postgresql+psycopg2://user:pw@localhost/fraud` (and `pip install psycopg2-binary`)
  to use a table partitioned by `step` with a composite `(cust, step)` index. `REDIS_URL` configures Redis.
