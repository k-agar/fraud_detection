from sqlalchemy import create_engine, event, text
from .config import DB_URL

IS_PG = DB_URL.startswith("postgresql")
engine = create_engine(DB_URL, pool_pre_ping=True, **({} if IS_PG else {"connect_args": {"timeout": 30}}))

if not IS_PG:
    @event.listens_for(engine, "connect")
    def _wal(conn, _):
        conn.execute("PRAGMA journal_mode=WAL")

SQLITE = ["""CREATE TABLE transactions (
  id INTEGER PRIMARY KEY AUTOINCREMENT, step INTEGER, type TEXT, amount REAL, cust TEXT, dest TEXT,
  old_bal REAL, new_bal REAL, is_fraud INTEGER, score REAL, created_at TEXT DEFAULT CURRENT_TIMESTAMP)""",
          "CREATE INDEX ix_tx_cust_step ON transactions (cust, step)"]

# PostgreSQL: range-partitioned by step (one partition per week) + composite index
PG = ["""CREATE TABLE transactions (
  id BIGSERIAL, step INTEGER NOT NULL, type TEXT, amount DOUBLE PRECISION, cust TEXT, dest TEXT,
  old_bal DOUBLE PRECISION, new_bal DOUBLE PRECISION, is_fraud SMALLINT, score DOUBLE PRECISION,
  created_at TIMESTAMPTZ DEFAULT now(), PRIMARY KEY (id, step)) PARTITION BY RANGE (step)"""] + [
    f"CREATE TABLE transactions_p{i} PARTITION OF transactions FOR VALUES FROM ({i*168}) TO ({(i+1)*168})"
    for i in range(6)] + [
    "CREATE TABLE transactions_pmax PARTITION OF transactions DEFAULT",
    "CREATE INDEX ix_tx_cust_step ON transactions (cust, step)"]


def init_db(reset=False):
    with engine.begin() as c:
        if reset:
            c.execute(text("DROP TABLE IF EXISTS transactions" + (" CASCADE" if IS_PG else "")))
        for s in (PG if IS_PG else SQLITE):
            c.execute(text(s))
