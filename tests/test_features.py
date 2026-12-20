import duckdb
import numpy as np
import pandas as pd
from pathlib import Path

from fraud.features import COLUMNS, FEATURES, SQL, vector
from fraud.storage import Store, history


def test_online_features_match_offline_sql(tmp_path):
    # Exact lookback boundary, multiple timestamps, and unlabeled history.
    t = 100000
    rows = [
        ("old", "acct", t - 86401, "PAYMENT", 200.0, 1000.0, 0),
        ("boundary-day", "acct", t - 86400, "TRANSFER", 50.0, 100.0, 0),
        ("boundary-hour", "acct", t - 3600, "DEBIT", 10.0, 100.0, None),
        ("past", "acct", t - 60, "CASH_OUT", 30.0, 60.0, 0),
        ("same-second", "acct", t, "DEBIT", 999.0, 999.0, 1),
        ("target", "acct", t, "TRANSFER", 60.0, 100.0, 1),
        ("other-account", "other", t - 30, "CASH_IN", 200.0, 300.0, 1),
        ("future", "acct", t + 1, "TRANSFER", 1000.0, 20.0, 1),
    ]
    events = pd.DataFrame(rows, columns=COLUMNS)
    with duckdb.connect() as con:
        con.register("transactions", events)
        offline = con.execute("SELECT * FROM (" + SQL + ") WHERE transaction_id='target'").fetchdf()
    store = Store(sqlite_path=tmp_path / "test.sqlite")
    conn = store.connect_sqlite()
    try:
        conn.executemany("INSERT INTO transactions VALUES (?,?,?,?,?,?,?)", rows)
        conn.commit()
        hist = history(conn, "?", "acct", t)
        online = vector({"amount": 60, "balance_before": 100, "kind": "TRANSFER", "event_time": t}, hist)
    finally:
        conn.close()
    np.testing.assert_allclose(online.iloc[0], offline.loc[:, list(FEATURES)].iloc[0], rtol=1e-6)
    assert hist["count_1h"] == 2
    assert hist["count_24h"] == 3
    assert hist["amount_24h"] == 90


def test_normalize_paysim_kind(tmp_path):
    from fraud.data import normalize_paysim
    source = tmp_path / "raw.csv"
    source.write_text("step,type,amount,nameOrig,oldbalanceOrg,isFraud\n1,CASH-OUT,10,C1,20,0\n")
    output = tmp_path / "normalized.csv"
    normalize_paysim(source, output)
    row = pd.read_csv(output).iloc[0]
    assert row["kind"] == "CASH_OUT" and row["event_time"] == 1735693200
