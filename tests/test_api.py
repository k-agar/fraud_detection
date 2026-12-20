import os
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from fraud.api import create_app


def transaction(id="t-1", account="demo", time=1737000000, amount=1500.0):
    return {"transaction_id": id, "account_id": account, "event_time": time, "kind": "TRANSFER",
            "amount": amount, "balance_before": 12000.0}


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(sqlite_path=tmp_path / "test.sqlite", database_url="", redis_url="")) as client:
        yield client


def test_scoring_idempotence_history_and_conflict(client):
    payload = transaction()
    first = client.post("/v1/score", json=payload)
    assert first.status_code == 200, first.text
    result = first.json()
    assert result["features"]["count_24h"] == 0
    assert 0 <= result["probability"] <= 1
    assert result["decision"] in ("review", "allow")
    assert result["explanation"]["scale"] == "raw_model_margin"
    duplicate = client.post("/v1/score", json=payload)
    assert duplicate.json() == result
    assert client.get("/v1/summary").json()["scored"] == 1
    assert client.post("/v1/score", json={**payload, "amount": 25}).status_code == 409
    next_tx = transaction(id="t-2", time=1737000060, amount=45)
    next_result = client.post("/v1/score", json=next_tx).json()
    assert next_result["features"]["count_1h"] == 1
    assert next_result["features"]["amount_24h"] == 1500
    assert client.post("/v1/score", json=transaction(id="t-late", time=1736999999)).status_code == 409
    assert len(client.get("/v1/transactions").json()["transactions"]) == 2


def test_http_validation_health_and_dashboard(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/").status_code == 200
    assert "Risk Desk" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
    assert client.post("/v1/score", json=transaction(amount=-1)).status_code == 422
    assert client.post("/v1/score", json=transaction(id="ps-1")).status_code == 422
    assert client.post("/v1/score", json={**transaction(), "label": 1}).status_code == 422
    assert client.get("/v1/drift").json()["status"] == "insufficient_data"
    assert client.get("/v1/metrics").json()["dataset"]["source"] == "paysim"


def test_concurrent_retries_are_persisted_once(client):
    tx = transaction()
    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(lambda _: client.post("/v1/score", json=tx), range(12)))
    assert all(r.status_code == 200 for r in results)
    assert all(r.json()["probability"] == results[0].json()["probability"] for r in results)
    assert client.get("/v1/summary").json()["scored"] == 1


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL") or not os.getenv("TEST_REDIS_URL"),
                    reason="Requires dedicated PostgreSQL and Redis test services")
def test_postgres_redis_integration(tmp_path):
    prefix = "test-" + uuid.uuid4().hex
    # Ingest labeled examples using PostgreSQL COPY before serving requests.
    import duckdb
    from fraud.ingest import load
    from fraud.data import build_features
    source = tmp_path / "history.csv"
    source.write_text(
        "transaction_id,account_id,event_time,kind,amount,balance_before,label\n"
        f"{prefix}-history-1,{prefix}-history,1754000000,PAYMENT,25,100,0\n"
        f"{prefix}-history-2,{prefix}-history,1754000060,TRANSFER,50,100,1\n"
    )
    load(source, os.environ["TEST_DATABASE_URL"])
    parquet = tmp_path / "pg-features.parquet"
    build_features(source, parquet, os.environ["TEST_DATABASE_URL"])
    with duckdb.connect() as con:
        rows = con.execute("SELECT count_24h FROM read_parquet(?) WHERE transaction_id=?",
                           [str(parquet), prefix + "-history-2"]).fetchall()
    assert rows == [(1,)]
    with TestClient(create_app(database_url=os.environ["TEST_DATABASE_URL"], redis_url=os.environ["TEST_REDIS_URL"])) as client:
        health = client.get("/health").json()
        assert health["database"] == "postgresql" and health["redis"] is True
        tx = transaction(id=prefix, account=prefix, time=1755000000)
        result = client.post("/v1/score", json=tx)
        assert result.status_code == 200, result.text
        assert result.json()["cache_hit"] is False
        retry = client.post("/v1/score", json=tx)
        assert retry.json()["cache_hit"] is True
        assert client.post("/v1/score", json={**tx, "amount": 1}).status_code == 409
        concurrent = transaction(id=prefix + "-next", account=prefix, time=1755000001)
        with ThreadPoolExecutor(max_workers=5) as executor:
            results = list(executor.map(lambda _: client.post("/v1/score", json=concurrent), range(8)))
        assert all(r.status_code == 200 for r in results)
        assert all(r.json()["features"]["count_24h"] == 1 for r in results)
        # Verify actual PostgreSQL windows agree with online history for the stored pair.
        import psycopg
        from fraud.features import SQL
        with psycopg.connect(os.environ["TEST_DATABASE_URL"]) as conn:
            rows = conn.execute("SELECT count_24h FROM (" + SQL + ") AS f WHERE transaction_id=%s", (concurrent["transaction_id"],)).fetchall()
            assert rows == [(1,)]
