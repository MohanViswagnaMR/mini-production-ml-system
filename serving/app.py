"""Online fraud-scoring service (FastAPI).

Run (repo root):  uvicorn serving.app:app --port 8000
Docs:             http://127.0.0.1:8000/docs
Endpoints:        GET /health   POST /predict

Design:
  - The model artifact is loaded ONCE at startup (lifespan), never per request.
  - Pydantic validates every request: missing / wrong-type / out-of-range / unknown fields -> 422.
  - Graceful degradation: if the model is missing or scoring throws, a simple amount rule answers
    and the response says fallback=true, so the payment flow never stops.
"""
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from serving.schemas import Prediction, Transaction
from src.data_pipeline import RAW_FEATURES

MODEL_PATH = Path(os.getenv("MODEL_PATH", Path(__file__).resolve().parents[1] / "artifacts" / "model.joblib"))
FALLBACK_REVIEW_AMOUNT = 1_000.0   # fallback rule: send large payments to manual review

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("fraud-api")
MODEL: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        MODEL.update(joblib.load(MODEL_PATH))
        log.info("loaded %s v%s, threshold %.4f", MODEL["model_name"], MODEL["model_version"], MODEL["threshold"])
    except Exception:
        log.exception("could not load %s: serving in FALLBACK mode", MODEL_PATH)
    yield
    MODEL.clear()


app = FastAPI(title="Fraud Scoring API", version="1.0.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    # The default 422 body echoes the raw input back, which crashes on NaN/Infinity (not valid JSON)
    # and reflects transaction data. Return only where and why the payload is invalid.
    detail = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


@app.get("/health")
def health():
    loaded = "pipeline" in MODEL
    return {"status": "ok" if loaded else "degraded", "model_loaded": loaded,
            "model_version": MODEL.get("model_version")}


@app.post("/predict", response_model=Prediction)
def predict(tx: Transaction):
    fallback = False
    try:
        row = pd.DataFrame([tx.model_dump()], columns=RAW_FEATURES)
        prob = float(MODEL["pipeline"].predict_proba(row)[0, 1])
        threshold = MODEL["threshold"]
    except Exception:   # KeyError when no model is loaded, or any scoring error
        log.exception("model scoring failed: using rule fallback")
        prob, threshold, fallback = (1.0 if tx.Amount >= FALLBACK_REVIEW_AMOUNT else 0.0), 0.5, True
    is_fraud = prob >= threshold
    return Prediction(
        transaction_id=tx.transaction_id, fraud_probability=round(prob, 6), is_fraud=is_fraud,
        decision="review" if is_fraud else "approve", threshold=threshold,
        model_version=MODEL.get("model_version", "fallback-rule"), fallback=fallback,
    )
