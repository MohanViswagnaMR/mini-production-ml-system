"""API contract tests: valid scoring, malformed payloads (422), extreme values, fallback mode."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ARTIFACT = Path(__file__).resolve().parents[1] / "artifacts" / "model.joblib"
pytestmark = pytest.mark.skipif(not ARTIFACT.exists(), reason="run `python -m src.train` first")

from serving.app import MODEL, app  # noqa: E402

VALID = {"transaction_id": "t-1", "Amount": 42.5, **{f"V{i}": 0.0 for i in range(1, 29)}}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:   # 'with' runs the startup hook, i.e. loads the model
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"]


def test_valid_transaction_is_scored(client):
    r = client.post("/predict", json=VALID)
    body = r.json()
    assert r.status_code == 200
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["decision"] in {"approve", "review"} and body["fallback"] is False


@pytest.mark.parametrize("payload", [
    {k: v for k, v in VALID.items() if k != "V7"},   # missing field
    {**VALID, "Amount": "abc"},                        # wrong type
    {**VALID, "Amount": -5},                           # negative amount
    {**VALID, "V3": 1e9},                              # corrupt / out of range
    {**VALID, "unexpected": 1},                        # unknown field
    {},                                                # empty object
])
def test_malformed_payload_is_rejected(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_nan_is_rejected(client):
    body = json.dumps({**VALID, "V1": float("nan")})   # serialised as NaN, which JSON parsers accept
    r = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_extreme_but_valid_amount_is_scored(client):
    assert client.post("/predict", json={**VALID, "Amount": 999_999}).status_code == 200


def test_fallback_when_model_unavailable(client, monkeypatch):
    monkeypatch.delitem(MODEL, "pipeline")
    body = client.post("/predict", json={**VALID, "Amount": 5_000}).json()
    assert body["fallback"] is True and body["decision"] == "review"
