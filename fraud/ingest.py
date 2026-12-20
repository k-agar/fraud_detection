"""Load normalized CSV into PostgreSQL using COPY and provision monthly partitions."""
import argparse
import os
from pathlib import Path

import duckdb
import psycopg

from fraud.features import COLUMNS
from fraud.storage import SCHEMA, ensure_partitions


def load(source, url, replace=False):
    with duckdb.connect() as con:
        first, last, rows = con.execute("SELECT min(event_time),max(event_time),count(*) FROM read_csv_auto(?)", [str(source)]).fetchone()
    with psycopg.connect(url) as conn:
        conn.execute(SCHEMA.read_text())
        # Only execute explicit replacement in a development database; never used by the API.
        if replace:
            conn.execute("TRUNCATE transactions, scored_transactions, account_locks")
        ensure_partitions(conn, int(first), int(last))
        with conn.cursor().copy(f"COPY transactions({','.join(COLUMNS)}) FROM STDIN WITH (FORMAT CSV, HEADER true)") as cp, source.open("rb") as file:
            while block := file.read(1024 * 1024):
                cp.write(block)
        conn.execute("ANALYZE transactions")
    print(f"Loaded {rows:,} transactions into PostgreSQL")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/transactions.csv"))
    parser.add_argument("--database-url", default=os.environ.get("DATABASE_URL", ""))
    parser.add_argument("--replace", action="store_true", help="TRUNCATE the development tables before loading")
    args = parser.parse_args()
    if not args.database_url:
        parser.error("Set DATABASE_URL or --database-url")
    load(args.input, args.database_url, args.replace)


if __name__ == "__main__":
    main()
