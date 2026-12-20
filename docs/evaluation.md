# Evaluation record

The checked-in model was built on December 20, 2026 from the publicly available PaySim dataset. The archive downloaded from the Kaggle dataset endpoint was 186,385,561 bytes, with SHA-256:

```text
f7eef9ffad5cfa64a034143a5c9b30491d189420b273d5ad5723ca40b596613d
```

Normalization retained 6,362,620 transactions and 8,213 positive labels. SQL window features were computed on every row using DuckDB. The same SQL is designed to run on PostgreSQL. The chronological split counts and model scores are recorded in `models/paysim/report.json`.

Training configuration: Python 3.12, seed 42, three expanding-window validation folds and a per-slice cap of 400,000 rows. The unbounded final holdout contained 1,293,523 events. The offline feature export took approximately 3.75 seconds in the build environment; the training/evaluation command took approximately 16.37 seconds, not including download or feature export. Timing is environment-specific.

The bundled model consists of the XGBoost native JSON export and a JSON file with the sigmoid calibration coefficients, review threshold and fixed PSI reference bins. Model SHA-256: `b032ebb818caca46f183ec21df66e32afbeeb5f43751a0ae532e3566f98405ba`. The portable artifact does not require loading any joblib file.

## Local service verification

The offline training, feature engineering, API, SQLite persistence, concurrent retry handling and native model loading were exercised locally. A PostgreSQL/Redis integration test is included for a dedicated test environment. Local execution did not permit the network/Unix sockets necessary to initialize database services, so a full Docker Compose and PostgreSQL/Redis latency run was not verified in the build environment. The local benchmark is clearly labeled in `local-latency.json`.

The dataset contains synthetic mobile-money activity, not actual customers' transactions. The high holdout metrics are specific to this simulated data and its feature relationships.
