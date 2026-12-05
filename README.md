# Mini Production ML System: real-time card-fraud scoring

ML Model Engineering, Graded Assignment-1 (Option B: financial transaction fraud detection).
End to end: leakage-free temporal split → baselines vs LightGBM → cost-based threshold → FastAPI service → latency profiling → drift monitoring.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt               # macOS: brew install libomp (for LightGBM)
python -m src.train                           # downloads the data once, trains, writes artifacts/ (~10 s)
python -m pytest -q                           # 13 tests: pipeline + API contract
uvicorn serving.app:app --port 8000           # API -> http://127.0.0.1:8000/docs
```

Score one transaction:
```bash
curl -s -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{
  "transaction_id": "tx-1", "Amount": 42.5,
  "V1": -1.36, "V2": -0.07, "V3": 2.54, "V4": 1.38, "V5": -0.34, "V6": 0.46, "V7": 0.24, "V8": 0.10,
  "V9": 0.36, "V10": 0.09, "V11": -0.55, "V12": -0.62, "V13": -0.99, "V14": -0.31, "V15": 1.47,
  "V16": -0.47, "V17": 0.21, "V18": 0.03, "V19": 0.40, "V20": 0.25, "V21": -0.02, "V22": 0.28,
  "V23": -0.11, "V24": 0.07, "V25": 0.13, "V26": -0.19, "V27": 0.13, "V28": -0.02}'
# {"transaction_id":"tx-1","fraud_probability":...,"is_fraud":false,"decision":"approve","threshold":0.06,"model_version":"1.0.0","fallback":false}
```

Benchmark and monitoring (API running in another terminal):
```bash
python -m serving.benchmark --requests 1000 --concurrency 1
python -m serving.benchmark --requests 1000 --concurrency 8
python -m src.monitor --current data/holdout_transactions.csv          # PSI + KS drift report
```

## Layout

```
README.md  requirements.txt
data/                    raw data + holdout (git-ignored; created by src.train)
artifacts/               model.joblib, metrics.json, reference_profile.json, benchmark.json, drift_report.csv, figures/
src/data_pipeline.py     ingestion, de-duplication, temporal split, stateless features
src/train.py             baselines + LightGBM, model selection & threshold on validation, export
src/evaluate.py          PR-AUC, recall@precision, business cost, plots
src/monitor.py           reference profile + PSI / KS drift report
serving/schemas.py       Pydantic request/response contracts
serving/app.py           FastAPI /health, /predict, fallback
serving/benchmark.py     p50/p95/p99 latency over 1,000 requests
tests/                   pipeline + API contract tests
```

## Data and split

OpenML 1597 "creditcard": 284,807 transactions over 2 days, 0.17% fraud, features V1–V28 (PCA) + Amount, all numeric. The OpenML copy has no `Time` column, but the rows are in the original chronological order (first and last rows and the first fraud at row 541 match the original file), so **row order = time order**. 9,144 exact duplicates were removed.

| Split | Rows | Fraud | Rate |
|---|---|---|---|
| Train (oldest 70%) | 192,964 | 365 | 0.189% |
| Validation (next 15%) | 41,349 | 56 | 0.135% |
| Test (newest 15%) | 41,350 | 52 | 0.126% |

## Results (test period, touched once)

Threshold chosen on validation by **business cost**: missed fraud = its amount, each alert = €5 review. Imbalance is handled by this threshold (LogReg additionally uses `class_weight="balanced"`).

| Model | PR-AUC | Recall @ 90% precision | Precision | Recall | Accuracy | Alerts | Cost € |
|---|---|---|---|---|---|---|---|
| Dummy (always genuine) | 0.001 | 0.00 | 0.00 | 0.00 | **0.9987** | 0 | 6,169 |
| LogReg (balanced) | 0.691 | 0.67 | 0.64 | 0.75 | 0.9992 | 61 | 2,677 |
| **LightGBM (served)** | **0.752** | **0.75** | **0.70** | **0.75** | 0.9993 | 56 | **2,652** |

The dummy is 99.87% "accurate" and catches no fraud, which is why accuracy is not used. Served model: LightGBM, threshold 0.06, cutting fraud cost by 57% vs no model.

## Latency (1,000 requests, Mac mini, local)

| Clients | p50 | p95 | p99 | Throughput | Errors |
|---|---|---|---|---|---|
| 1 | 1.6 ms | 2.7 ms | 3.3 ms | 580 req/s | 0 |
| 8 concurrent | 9.3 ms | 12.7 ms | 14.5 ms | 843 req/s | 0 |

## Drift

Test period vs training (`artifacts/drift_report.csv`), using PSI > 0.2 = act and 0.1–0.2 = watch: 7 features have PSI > 0.2 (V1, V3, V28, V11, V25, V12, V15), while the model-score PSI stays at 0.05. The inputs shift over time but the score distribution is stable, so this calls for a retraining review rather than an emergency.

## Robustness
- Missing field, wrong type, negative or absurd value, unknown field, NaN, empty body → **422** with a clean error message (raw input is not echoed back).
- Model file missing or scoring error → **fallback rule** (amount ≥ €1,000 → review), `fallback: true` in the response, and `/health` reports `degraded`.
