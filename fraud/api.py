"""FastAPI endpoints for scoring, idempotent retries and drift inspection."""
import hashlib
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
import redis
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from fraud.features import FEATURES
from fraud.monitor import monitor
from fraud.model import load_model
from fraud.storage import Conflict, LateTransaction, Store

logger = logging.getLogger(__name__)
WEB = Path(__file__).resolve().parent.parent / "web"


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    transaction_id: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_.:-]+$")
    account_id: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_.:-]+$")
    event_time: int = Field(ge=0, le=4102444800)
    kind: Literal["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
    amount: float = Field(ge=0, le=1e12)
    balance_before: float = Field(ge=0, le=1e12)

    @field_validator("transaction_id")
    @classmethod
    def fresh_namespace(cls, value):
        if value.startswith(("syn-", "ps-")):
            raise ValueError("syn- and ps- IDs are reserved for historical imports")
        return value


def fingerprint(tx):
    return hashlib.sha256(json.dumps(tx, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class Cache:
    def __init__(self, url, ttl):
        self.client = redis.Redis.from_url(url, decode_responses=True, socket_timeout=.4, socket_connect_timeout=.4) if url else None
        self.ttl = ttl

    def get(self, key):
        if not self.client:
            return None
        try:
            data = self.client.get(key)
            return json.loads(data) if data else None
        except (redis.RedisError, ValueError):
            logger.warning("Redis cache read failed; using database", exc_info=False)
            return None

    def put(self, key, result):
        if self.client:
            try:
                self.client.setex(key, self.ttl, json.dumps(result, allow_nan=False))
            except redis.RedisError:
                logger.warning("Redis cache write failed; database remains authoritative", exc_info=False)

    def enabled(self):
        if self.client:
            try:
                return bool(self.client.ping())
            except redis.RedisError:
                return False
        return False

    def close(self):
        if self.client:
            self.client.close()


def create_app(model_path=None, database_url=None, sqlite_path=None, redis_url=None, report_path=None):
    @asynccontextmanager
    async def lifespan(app):
        path = Path(model_path or os.getenv("MODEL_PATH", "models/paysim"))
        if not path.exists():
            raise RuntimeError(f"Missing trained model at {path}. Run python -m fraud.data generate, features and fraud.train.")
        app.state.model = load_model(path)
        report = Path(report_path or os.getenv("REPORT_PATH", "models/paysim/report.json"))
        app.state.report = json.loads(report.read_text()) if report.is_file() else {}
        app.state.store = Store(database_url if database_url is not None else os.getenv("DATABASE_URL", ""),
                                sqlite_path or os.getenv("SQLITE_PATH", "data/live.sqlite"))
        app.state.cache = Cache(redis_url if redis_url is not None else os.getenv("REDIS_URL", ""),
                                max(1, int(os.getenv("CACHE_TTL_SECONDS", "300"))))
        try:
            yield
        finally:
            app.state.store.close()
            app.state.cache.close()

    app = FastAPI(title="Fraud Detection Service", version="1.0.0", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=WEB), name="static")

    @app.get("/", include_in_schema=False)
    def dashboard():
        return FileResponse(WEB / "index.html")

    @app.get("/health")
    def health(request: Request):
        state = request.app.state
        try:
            state.store.health()
        except Exception:
            raise HTTPException(503, "Database unavailable")
        return {"status": "ok", "database": "postgresql" if state.store.pg else "sqlite",
                "redis": state.cache.enabled(), "model_version": state.model.version}

    @app.post("/v1/score")
    def score(transaction: Transaction, request: Request):
        state = request.app.state
        tx = transaction.model_dump()
        digest = fingerprint(tx)
        key = "fraud:score:v1:" + digest
        cached = state.cache.get(key)
        if cached is not None:
            return {**cached, "cache_hit": True}
        try:
            result = state.store.score(tx, digest, state.model)
        except (Conflict, LateTransaction) as exc:
            raise HTTPException(409, str(exc)) from exc
        state.cache.put(key, result)
        return {**result, "cache_hit": False}

    @app.get("/v1/transactions")
    def recent(request: Request, limit: int = Query(30, ge=1, le=500)):
        return {"transactions": request.app.state.store.recent(limit)}

    @app.get("/v1/summary")
    def summary(request: Request):
        return request.app.state.store.summary()

    @app.get("/v1/metrics")
    def metrics(request: Request):
        return request.app.state.report

    @app.get("/v1/drift")
    def drift(request: Request, limit: int = Query(1000, ge=30, le=10000)):
        state = request.app.state
        rows = state.store.recent(limit)
        frame = pd.DataFrame([r["features"] for r in rows], columns=list(FEATURES))
        return monitor(frame, state.model.baseline)

    return app


app = create_app()
