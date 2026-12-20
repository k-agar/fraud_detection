"""PostgreSQL serving store plus a single-process SQLite demo fallback."""
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from fraud.features import HISTORY_FEATURES
from fraud.features import vector

SCHEMA = Path(__file__).resolve().parent.parent / "sql" / "schema.sql"
SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions (
 transaction_id TEXT NOT NULL, account_id TEXT NOT NULL, event_time INTEGER NOT NULL,
 kind TEXT NOT NULL, amount REAL NOT NULL, balance_before REAL NOT NULL, label INTEGER,
 PRIMARY KEY (event_time, transaction_id));
CREATE INDEX IF NOT EXISTS transactions_account_time_idx ON transactions (account_id, event_time DESC);
CREATE TABLE IF NOT EXISTS scored_transactions (
 transaction_id TEXT PRIMARY KEY, payload_hash TEXT NOT NULL, account_id TEXT NOT NULL,
 event_time INTEGER NOT NULL, probability REAL NOT NULL, flagged INTEGER NOT NULL,
 response TEXT NOT NULL, features TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE INDEX IF NOT EXISTS scored_created_idx ON scored_transactions (created_at DESC, transaction_id);
"""
# The lower and upper bounds match the offline SQL RANGE windows exactly.
HISTORY_SQL = """
SELECT COUNT(CASE WHEN event_time >= {p} THEN 1 END) AS count_1h,
       COUNT(*) AS count_24h,
       COALESCE(SUM(CASE WHEN event_time >= {p} THEN amount ELSE 0 END),0) AS amount_1h,
       COALESCE(SUM(amount),0) AS amount_24h, COALESCE(AVG(amount),0) AS avg_amount_24h
FROM transactions
WHERE account_id = {p} AND event_time >= {p} AND event_time < {p}
"""


class Conflict(Exception):
    pass


class LateTransaction(Exception):
    pass


def history(connection, placeholder, account, timestamp):
    return dict(connection.execute(HISTORY_SQL.format(p=placeholder),
                                   (timestamp - 3600, timestamp - 3600, account, timestamp - 86400, timestamp)).fetchone())


def decode(value):
    return json.loads(value) if isinstance(value, str) else value


def month_bounds(timestamp):
    d = datetime.fromtimestamp(timestamp, timezone.utc)
    start = d.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    end = start.replace(year=start.year + 1, month=1) if start.month == 12 else start.replace(month=start.month + 1)
    return start, end


def ensure_partitions(connection, first, last):
    """Run before bulk ingest or provisioning; don't create partitions on the scoring hot path."""
    connection.execute("SELECT pg_advisory_xact_lock(729432)")
    start, _ = month_bounds(first)
    while int(start.timestamp()) <= last:
        start, end = month_bounds(int(start.timestamp()))
        name = f"transactions_{start.year}_{start.month:02d}"
        # Skip a populated default range; moving live events requires explicit maintenance.
        if connection.execute("SELECT 1 FROM transactions_default WHERE event_time >= %s AND event_time < %s LIMIT 1", (int(start.timestamp()), int(end.timestamp()))).fetchone():
            start = end
            continue
        # SQL identifiers/values are constructed from validated datetime fields only.
        connection.execute(f"CREATE TABLE IF NOT EXISTS {name} PARTITION OF transactions FOR VALUES FROM ({int(start.timestamp())}) TO ({int(end.timestamp())})")
        start = end


class Store:
    def __init__(self, database_url="", sqlite_path="data/live.sqlite"):
        self.pg = bool(database_url)
        self.sqlite_path = Path(sqlite_path)
        self.sqlite_write_lock = threading.Lock()
        if self.pg:
            from psycopg.rows import dict_row
            from psycopg_pool import ConnectionPool
            self.pool = ConnectionPool(database_url, min_size=1, max_size=12,
                                       kwargs={"row_factory": dict_row}, open=False, timeout=8)
            self.pool.open(wait=True)
            with self.pool.connection() as conn:
                # Serialize schema initialization across API workers.
                conn.execute("SELECT pg_advisory_xact_lock(729433)")
                conn.execute(SCHEMA.read_text())
                now = int(datetime.now(timezone.utc).timestamp())
                ensure_partitions(conn, now, now + 45 * 86400)
        else:
            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            conn = self.connect_sqlite()
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.executescript(SQLITE_SCHEMA)
                conn.commit()
            finally:
                conn.close()
        self.p = "%s" if self.pg else "?"

    def connect_sqlite(self):
        conn = sqlite3.connect(self.sqlite_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def close(self):
        if self.pg:
            self.pool.close()

    def health(self):
        if self.pg:
            with self.pool.connection() as conn:
                conn.execute("SELECT 1")
        else:
            conn = self.connect_sqlite()
            try:
                conn.execute("SELECT 1")
            finally:
                conn.close()

    def score(self, transaction, payload_hash, model):
        if self.pg:
            with self.pool.connection() as conn:
                return self._score(conn, transaction, payload_hash, model)
        with self.sqlite_write_lock:
            conn = self.connect_sqlite()
            try:
                conn.execute("BEGIN IMMEDIATE")
                result = self._score(conn, transaction, payload_hash, model)
                conn.commit()
                return result
            except BaseException:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _score(self, conn, tx, digest, model):
        p = self.p
        tx_id, account, timestamp = tx["transaction_id"], tx["account_id"], tx["event_time"]
        if self.pg:
            # The id lock also covers identical ids arriving for different accounts.
            conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (tx_id,))
        old = conn.execute(f"SELECT payload_hash,response FROM scored_transactions WHERE transaction_id={p}", (tx_id,)).fetchone()
        if old:
            if old["payload_hash"] != digest:
                raise Conflict("Transaction ID is already associated with a different payload")
            return decode(old["response"])
        if self.pg:
            conn.execute("INSERT INTO account_locks (account_id) VALUES (%s) ON CONFLICT DO NOTHING", (account,))
            conn.execute("SELECT account_id FROM account_locks WHERE account_id=%s FOR UPDATE", (account,))
        latest = conn.execute(f"SELECT MAX(event_time) AS last_time FROM transactions WHERE account_id={p}", (account,)).fetchone()["last_time"]
        if latest is not None and timestamp < latest:
            raise LateTransaction("Transaction is older than the latest event for this account")
        # Do not allow an imported transaction with the same composite key to be overwritten.
        if conn.execute(f"SELECT 1 FROM transactions WHERE event_time={p} AND transaction_id={p}", (timestamp, tx_id)).fetchone():
            raise Conflict("Transaction ID and timestamp already exist in the imported history")
        hist = history(conn, p, account, timestamp)
        frame = vector(tx, hist)
        probability = float(model.predict(frame)[0])
        response = {
            "transaction_id": tx_id, "account_id": account, "event_time": timestamp,
            "amount": tx["amount"], "kind": tx["kind"], "probability": probability,
            "threshold": float(model.threshold), "decision": "review" if probability >= model.threshold else "allow",
            "model_version": model.version, "features": {k: float(v) for k, v in frame.iloc[0].items()},
            "explanation": model.explain(frame),
        }
        conn.execute(f"INSERT INTO transactions(transaction_id,account_id,event_time,kind,amount,balance_before,label) VALUES ({','.join([p]*6)},NULL)",
                     (tx_id, account, timestamp, tx["kind"], tx["amount"], tx["balance_before"]))
        if self.pg:
            from psycopg.types.json import Jsonb
            encoded_response, encoded_features = Jsonb(response), Jsonb(response["features"])
        else:
            encoded_response, encoded_features = json.dumps(response), json.dumps(response["features"])
        conn.execute(f"INSERT INTO scored_transactions(transaction_id,payload_hash,account_id,event_time,probability,flagged,response,features) VALUES ({','.join([p]*8)})",
                     (tx_id, digest, account, timestamp, probability, response["decision"] == "review",
                      encoded_response, encoded_features))
        return response

    def recent(self, limit=30):
        p = self.p
        def query(conn):
            rows = conn.execute(f"SELECT response FROM scored_transactions ORDER BY created_at DESC,transaction_id DESC LIMIT {p}", (limit,)).fetchall()
            return [decode(row["response"]) for row in rows]
        if self.pg:
            with self.pool.connection() as conn:
                return query(conn)
        conn = self.connect_sqlite()
        try:
            return query(conn)
        finally:
            conn.close()

    def summary(self):
        def query(conn):
            row = conn.execute("SELECT COUNT(*) AS total, COALESCE(SUM(CASE WHEN flagged THEN 1 ELSE 0 END),0) AS review FROM scored_transactions").fetchone()
            return {"scored": int(row["total"]), "review": int(row["review"])}
        if self.pg:
            with self.pool.connection() as conn:
                return query(conn)
        conn = self.connect_sqlite()
        try:
            return query(conn)
        finally:
            conn.close()
