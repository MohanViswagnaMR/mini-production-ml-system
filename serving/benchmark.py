"""Empirical latency profiling of the running API. Results are appended to artifacts/benchmark.json.

Start the API first:  uvicorn serving.app:app --port 8000
Then:                 python -m serving.benchmark --requests 1000 --concurrency 1
                      python -m serving.benchmark --requests 1000 --concurrency 8
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import pandas as pd

from src.data_pipeline import ARTIFACT_DIR, DATA_DIR


def run(url, n, concurrency):
    df = pd.read_csv(DATA_DIR / "holdout_transactions.csv")
    payloads = df.sample(n, replace=n > len(df), random_state=0).to_dict(orient="records")
    with httpx.Client(base_url=url, timeout=10) as client:
        client.get("/health").raise_for_status()
        for p in payloads[:50]:                      # warm-up, not measured
            client.post("/predict", json=p)

        def call(p):
            t0 = time.perf_counter()
            status = client.post("/predict", json=p).status_code
            return (time.perf_counter() - t0) * 1000, status

        t0 = time.perf_counter()
        with ThreadPoolExecutor(concurrency) as pool:
            results = list(pool.map(call, payloads))
        wall = time.perf_counter() - t0

    ms = np.array([r[0] for r in results])
    return {"requests": n, "concurrency": concurrency,
            "p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95)),
            "p99_ms": float(np.percentile(ms, 99)), "mean_ms": float(ms.mean()), "max_ms": float(ms.max()),
            "throughput_rps": n / wall, "errors": sum(r[1] != 200 for r in results)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--requests", type=int, default=1000)
    ap.add_argument("--concurrency", type=int, default=1)
    a = ap.parse_args()
    result = {k: round(v, 3) if isinstance(v, float) else v for k, v in run(a.url, a.requests, a.concurrency).items()}
    print(json.dumps(result, indent=2))
    path = ARTIFACT_DIR / "benchmark.json"
    history = json.loads(path.read_text()) if path.exists() else []
    path.write_text(json.dumps(history + [result], indent=2))


if __name__ == "__main__":
    main()
