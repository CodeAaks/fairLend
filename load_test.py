import time
import joblib
from fastapi.testclient import TestClient
import numpy as np

from api import ARTIFACTS_PATH, app, init_db


def run_benchmark(n_requests: int = 2000, persist: bool = True) -> dict:
    bundle = joblib.load(ARTIFACTS_PATH)
    defaults = bundle["defaults"]
    init_db()

    latencies_ms = []
    start_all = time.perf_counter()

    with TestClient(app) as client:
        for i in range(n_requests):
            payload = {
                "applicant": {
                    **defaults,
                    "credit_amount": int(1500 + (i % 15) * 600),
                    "duration": int(12 + (i % 6) * 6),
                },
                "threshold": 0.50,
                "persist": persist,
            }
            t0 = time.perf_counter()
            resp = client.post("/score", json=payload)
            t1 = time.perf_counter()
            assert resp.status_code == 200, resp.text
            latencies_ms.append((t1 - t0) * 1000.0)

    elapsed_s = time.perf_counter() - start_all
    arr = np.array(latencies_ms)
    return {
        "requests": n_requests,
        "persist_sqlite": persist,
        "total_time_s": round(elapsed_s, 3),
        "throughput_rps": round(n_requests / elapsed_s, 1),
        "latency_mean_ms": round(float(arr.mean()), 2),
        "latency_p50_ms": round(float(np.percentile(arr, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(arr, 95)), 2),
        "latency_p99_ms": round(float(np.percentile(arr, 99)), 2),
    }


if __name__ == "__main__":
    print("Running 2,000 requests with SQLite persistence...")
    with_db = run_benchmark(n_requests=2000, persist=True)
    print(with_db)

    print("Running 2,000 requests without SQLite persistence...")
    no_db = run_benchmark(n_requests=2000, persist=False)
    print(no_db)