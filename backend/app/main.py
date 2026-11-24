import asyncio, hashlib, json, time
from collections import deque
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import text

from . import cache
from .config import ART_DIR, CACHE_TTL, FRONTEND_DIR, MAX_CONCURRENCY
from .db import IS_PG, engine
from .drift import label, psi
from .scorer import Scorer

LAT = deque(maxlen=2000)
S = {}


@asynccontextmanager
async def lifespan(_):
    if not (ART_DIR / "model.joblib").exists():
        raise RuntimeError("Model not found. Run `python run.py` (it builds the data and model first).")
    S["scorer"] = Scorer()
    S["sem"] = asyncio.Semaphore(MAX_CONCURRENCY)  # concurrency control for inference
    yield


app = FastAPI(title="Real-Time Fraud Detection", lifespan=lifespan)


class Tx(BaseModel):
    customer_id: str = Field(min_length=1)
    type: Literal["CASH_OUT", "PAYMENT", "CASH_IN", "TRANSFER", "DEBIT"]
    amount: float = Field(gt=0)
    old_balance: float = Field(ge=0)
    new_balance: float = Field(ge=0)
    dest_id: str = "M0"
    step: Optional[int] = None
    txn_id: Optional[str] = None


async def _predict(tx: dict):
    t0 = time.perf_counter()
    key = "tx:" + (tx.get("txn_id") or hashlib.sha1(json.dumps(tx, sort_keys=True).encode()).hexdigest())
    hit = cache.get(key)
    if hit:
        res, cached = json.loads(hit), True
    else:
        async with S["sem"]:
            res = await run_in_threadpool(S["scorer"].score, tx)
        cache.set(key, json.dumps(res), CACHE_TTL)
        cached = False
    res["cached"] = cached
    res["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    LAT.append(res["latency_ms"])
    return res


@app.post("/api/predict")
async def predict(tx: Tx):
    return await _predict(tx.model_dump())


def _pct(q):
    a = sorted(LAT)
    return round(a[min(len(a) - 1, int(q * len(a)))], 2) if a else None


@app.get("/api/metrics")
def metrics():
    m = json.loads((ART_DIR / "metrics.json").read_text())
    m["latency"] = {"count": len(LAT), "p50": _pct(.5), "p95": _pct(.95), "p99": _pct(.99)}
    m["cache"] = {**cache.stats, "backend": cache.BACKEND}
    m["database"] = "postgresql" if IS_PG else "sqlite"
    return m


@app.get("/api/transactions/recent")
def recent(limit: int = 15):
    with engine.connect() as c:
        rows = c.execute(text("SELECT id,step,cust,type,amount,score FROM transactions WHERE score IS NOT NULL "
                              "ORDER BY id DESC LIMIT :l"), {"l": limit}).mappings().all()
    thr = S["scorer"].thr
    return [{**r, "decision": "BLOCK" if r["score"] >= thr else "REVIEW" if r["score"] >= thr / 2 else "APPROVE"}
            for r in rows]


@app.get("/api/drift")
def drift():
    base = json.loads((ART_DIR / "baseline.json").read_text())
    with engine.connect() as c:
        rows = c.execute(text("SELECT amount, old_bal, score FROM transactions WHERE score IS NOT NULL "
                              "ORDER BY id DESC LIMIT 500")).all()
    if len(rows) < 30:
        return {"ready": False, "n": len(rows), "features": []}
    cols = dict(zip(["amount", "old_bal", "score"], zip(*rows)))
    out = [{"feature": k, "psi": round(psi(base[k], v), 4), "status": label(psi(base[k], v))} for k, v in cols.items()]
    return {"ready": True, "n": len(rows), "features": out}


@app.post("/api/simulate")
async def simulate(n: int = 30):
    n = max(1, min(n, 200)); nf = max(1, int(n * .15))
    q = text("SELECT cust,type,amount,old_bal,new_bal,dest FROM transactions "
             "WHERE score IS NULL AND is_fraud=:f ORDER BY random() LIMIT :k")
    with engine.connect() as c:
        rows = c.execute(q, {"f": 1, "k": nf}).all() + c.execute(q, {"f": 0, "k": n - nf}).all()
    txs = [dict(customer_id=r[0], type=r[1], amount=r[2], old_balance=r[3], new_balance=r[4], dest_id=r[5]) for r in rows]
    res = await asyncio.gather(*[_predict(t) for t in txs])
    return {"scored": len(res), "blocked": sum(r["decision"] == "BLOCK" for r in res),
            "review": sum(r["decision"] == "REVIEW" for r in res)}


@app.get("/api/health")
def health():
    return {"status": "ok"}


app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
