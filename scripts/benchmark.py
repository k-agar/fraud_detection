"""Measure end-to-end API request latency, including prediction, storage and SHAP."""
import argparse
import asyncio
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np


def payload(prefix, index, timestamp):
    return {"transaction_id": f"bench-{prefix}-{index}", "account_id": f"bench-account-{prefix}-{index}",
            "event_time": timestamp, "kind": "TRANSFER", "amount": 1500.0,
            "balance_before": 12000.0}


def statistics(values, elapsed, cache_hits, label):
    return {"mode": label, "requests": len(values), "p50_ms": round(float(np.percentile(values, 50)), 3),
            "p95_ms": round(float(np.percentile(values, 95)), 3), "p99_ms": round(float(np.percentile(values, 99)), 3),
            "mean_ms": round(float(np.mean(values)), 3), "requests_per_second": round(len(values) / elapsed, 2),
            "cache_hits": int(cache_hits)}


async def http_bench(base_url, requests, concurrency):
    prefix, timestamp = uuid.uuid4().hex[:10], int(time.time())
    inputs = [payload(prefix, i, timestamp) for i in range(requests)]
    semaphore = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(base_url=base_url, timeout=40,
                                 limits=httpx.Limits(max_connections=concurrency)) as client:
        health = (await client.get("/health")).json()
        async def one(tx):
            async with semaphore:
                start = time.perf_counter()
                result = await client.post("/v1/score", json=tx)
                elapsed = (time.perf_counter() - start) * 1000
                result.raise_for_status()
                return elapsed, result.json()["cache_hit"]

        await one(payload(prefix, -1, timestamp))   # warm up model and connection
        phases = []
        for label in ("unique_requests", "idempotent_retries"):
            started = time.perf_counter()
            values = await asyncio.gather(*(one(tx) for tx in inputs))
            phases.append(statistics([v[0] for v in values], time.perf_counter() - started,
                                     sum(v[1] for v in values), label))
    return {"transport": "HTTP", "concurrency": concurrency, "health": health, "phases": phases}


def inprocess_bench(requests, concurrency, model, report, database):
    from fastapi.testclient import TestClient
    from fraud.api import create_app
    prefix, timestamp = uuid.uuid4().hex[:10], int(time.time())
    inputs = [payload(prefix, i, timestamp) for i in range(requests)]
    with TestClient(create_app(model_path=model, report_path=report, database_url="", sqlite_path=database, redis_url="")) as client:
        health = client.get("/health").json()
        def one(tx):
            start = time.perf_counter()
            result = client.post("/v1/score", json=tx)
            elapsed = (time.perf_counter() - start) * 1000
            result.raise_for_status()
            return elapsed, result.json()["cache_hit"]
        one(payload(prefix, -1, timestamp))
        phases = []
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            for label in ("unique_requests", "idempotent_retries"):
                started = time.perf_counter()
                values = list(executor.map(one, inputs))
                phases.append(statistics([v[0] for v in values], time.perf_counter() - started,
                                         sum(v[1] for v in values), label))
    return {"transport": "in_process_ASGI_TestClient", "concurrency": concurrency,
            "health": health, "phases": phases,
            "limitation": "SQLite demo, no network, no Redis. This is not production latency."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--requests", type=int, default=250)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("artifacts/latency.json"))
    parser.add_argument("--in-process", action="store_true")
    parser.add_argument("--model", default="models/paysim")
    parser.add_argument("--report", default="models/paysim/report.json")
    parser.add_argument("--database", default="data/benchmark.sqlite")
    args = parser.parse_args()
    if args.requests < 10 or args.concurrency < 1:
        parser.error("Use at least 10 requests and positive concurrency")
    result = (inprocess_bench(args.requests, args.concurrency, args.model, args.report, args.database)
              if args.in_process else asyncio.run(http_bench(args.base_url, args.requests, args.concurrency)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
