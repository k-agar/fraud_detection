"""Generate an explicitly synthetic transaction corpus or normalize PaySim CSV."""
import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from fraud.features import COLUMNS, FEATURES, KINDS, SQL

BASE_TIME = 1735689600  # 2025-01-01 UTC
DEFAULT_ROWS = 6_362_620
CHUNK = 150_000


def generate(path: Path, rows: int, seed: int = 42) -> None:
    if rows < 100:
        raise ValueError("At least 100 rows required")
    rng = np.random.default_rng(seed)
    n_accounts = max(100, min(100_000, rows // 50))
    susceptibility = rng.beta(1.2, 18, n_accounts)
    path.parent.mkdir(parents=True, exist_ok=True)
    for start in range(0, rows, CHUNK):
        n = min(CHUNK, rows - start)
        ix = np.arange(start, start + n)
        account = rng.integers(0, n_accounts, n)
        kind_idx = rng.choice(len(KINDS), n, p=[.35, .19, .23, .16, .07])
        balance = rng.lognormal(9.4, 1.25, n).round(2)
        # Mix normal activity and suspicious transfers; there is no deterministic label rule.
        anomaly = rng.random(n) < .025
        amount = rng.lognormal(7.4 + .5 * (kind_idx == 1), 1.3, n)
        amount = (amount * np.where(anomaly, 12, 1)).round(2)
        time = BASE_TIME + ix * 2
        hour = (time % 86400) / 3600
        logit = (-6.6 + 1.5 * np.log1p(amount / np.maximum(balance, 1))
                 + 1.0 * np.isin(kind_idx, [1, 2]) + .8 * anomaly
                 + 2.2 * susceptibility[account] + .5 * (hour < 5)
                 + .3 * (ix >= rows * .8))
        label = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int8)
        frame = pd.DataFrame({
            "transaction_id": ["syn-" + str(v) for v in ix],
            "account_id": ["acct-" + str(v) for v in account],
            "event_time": time, "kind": np.asarray(KINDS)[kind_idx],
            "amount": amount, "balance_before": balance, "label": label,
        })
        frame.to_csv(path, mode="w" if start == 0 else "a", header=start == 0, index=False)
    print(f"Generated {rows:,} synthetic transactions at {path}")


def normalize_paysim(source: Path, out: Path) -> None:
    """PaySim step is an hour. Excluding same-step events prevents ordering leakage."""
    out.parent.mkdir(parents=True, exist_ok=True)
    offset = 0
    for frame in pd.read_csv(source, chunksize=CHUNK):
        n = len(frame)
        normalized = pd.DataFrame({
            "transaction_id": ["ps-" + str(i) for i in range(offset, offset + n)],
            "account_id": frame["nameOrig"].astype(str),
            "event_time": BASE_TIME + frame["step"].astype("int64") * 3600,
            "kind": frame["type"].str.replace("-", "_", regex=False), "amount": frame["amount"],
            "balance_before": frame["oldbalanceOrg"], "label": frame["isFraud"],
        })
        normalized.to_csv(out, mode="w" if offset == 0 else "a", header=offset == 0, index=False)
        offset += n
    print(f"Normalized {offset:,} PaySim rows at {out}")


def build_features(source: Path, output: Path, database_url: str = "") -> dict:
    import time
    started = time.perf_counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    # DuckDB runs the same window feature SQL locally; PostgreSQL mode reads a loaded DB.
    if database_url:
        import psycopg
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            csv_path = Path(folder) / "features.csv"
            with psycopg.connect(database_url) as connection, connection.cursor() as cursor:
                with cursor.copy("COPY (" + SQL.rstrip().rstrip(";") + ") TO STDOUT WITH CSV HEADER") as copy, csv_path.open("wb") as file:
                    for data in copy:
                        file.write(data)
            with duckdb.connect() as con:
                con.execute("COPY (SELECT * FROM read_csv_auto(?) WHERE label IS NOT NULL ORDER BY event_time, transaction_id) TO ? (FORMAT PARQUET)", [str(csv_path), str(output)])
    else:
        with duckdb.connect() as con:
            con.execute("SET threads=4")
            con.execute("SET memory_limit='3GB'")
            con.read_csv(str(source), header=True, columns={
                "transaction_id": "VARCHAR", "account_id": "VARCHAR",
                "event_time": "BIGINT", "kind": "VARCHAR", "amount": "DOUBLE",
                "balance_before": "DOUBLE", "label": "INTEGER",
            }).create_view("transactions")
            con.execute("COPY (SELECT * FROM (" + SQL + ") WHERE label IS NOT NULL ORDER BY event_time, transaction_id) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(output)])
    with duckdb.connect() as con:
        count, positive = con.execute("SELECT count(*), sum(label) FROM read_parquet(?)", [str(output)]).fetchone()
    result = {"feature_rows": count, "fraud_rows": int(positive), "feature_engine": "postgresql" if database_url else "duckdb", "feature_seconds": round(time.perf_counter() - started, 2)}
    print(result, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("generate")
    p.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, default=Path("data/transactions.csv"))
    p = sub.add_parser("paysim")
    p.add_argument("source", type=Path)
    p.add_argument("--output", type=Path, default=Path("data/transactions.csv"))
    p = sub.add_parser("features")
    p.add_argument("--input", type=Path, default=Path("data/transactions.csv"))
    p.add_argument("--output", type=Path, default=Path("data/features.parquet"))
    p.add_argument("--database-url", default="")
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.output, args.rows, args.seed)
    elif args.command == "paysim":
        normalize_paysim(args.source, args.output)
    else:
        build_features(args.input, args.output, args.database_url)


if __name__ == "__main__":
    main()
