"""Capture PostgreSQL query plans for the 24-hour account feature lookup."""
import argparse
import json
import os
from pathlib import Path

import psycopg

from fraud.storage import HISTORY_SQL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-url", default=os.environ.get("DATABASE_URL", ""))
    parser.add_argument("--account", required=True)
    parser.add_argument("--event-time", type=int, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/query_plan.json"))
    args = parser.parse_args()
    if not args.database_url:
        parser.error("DATABASE_URL is required")
    t = args.event_time
    with psycopg.connect(args.database_url) as conn:
        conn.execute("SET LOCAL statement_timeout='60s'")
        plan = conn.execute("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + HISTORY_SQL.format(p="%s"),
                            (t-3600, t-3600, args.account, t-86400, t)).fetchone()[0]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=2) + "\n")
    print("Saved actual PostgreSQL plan to", args.output)


if __name__ == "__main__":
    main()
