"""Phase 4: data-drift and prediction-drift checks against the training reference.

Run:  python -m src.monitor --current data/holdout_transactions.csv

PSI (Population Stability Index) per feature, over the training deciles:
    PSI = sum over bins of (current% - reference%) * ln(current% / reference%)
    < 0.10 stable | 0.10-0.20 watch | > 0.20 act: alert and review retraining (course lab thresholds)
KS (Kolmogorov-Smirnov) statistic = biggest gap between the two cumulative distributions.
    With tens of thousands of rows almost any p-value is tiny, so the KS *statistic* is
    thresholded instead (> 0.10 -> watch; our own rule of thumb, the course gives no KS cut-off).
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.data_pipeline import ARTIFACT_DIR, RAW_FEATURES, SEED, add_features

PROFILE_PATH = ARTIFACT_DIR / "reference_profile.json"
BINS, SAMPLE_ROWS = 10, 1000


def _profile(values):
    inner = np.unique(np.quantile(values, np.linspace(0, 1, BINS + 1))[1:-1])   # inner decile edges
    counts = np.histogram(values, np.r_[-np.inf, inner, np.inf])[0]
    return {"edges": inner.round(6).tolist(), "frac": (counts / len(values)).round(6).tolist()}


def psi(profile, values):
    edges = np.r_[-np.inf, profile["edges"], np.inf]
    cur = np.histogram(values, edges)[0] / len(values)
    ref = np.clip(np.array(profile["frac"]), 1e-4, None)
    cur = np.clip(cur, 1e-4, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def build_reference_profile(X_train_raw, train_scores):
    """Saved at training time: decile bins per model input + model score, and a small sample for KS."""
    feats = add_features(X_train_raw)
    profile = {col: _profile(feats[col].to_numpy()) for col in feats.columns}
    profile["__score__"] = _profile(train_scores)
    profile["__sample__"] = feats.sample(SAMPLE_ROWS, random_state=SEED).round(5).to_dict(orient="list")
    PROFILE_PATH.write_text(json.dumps(profile))


def drift_report(current_raw, bundle):
    profile = json.loads(PROFILE_PATH.read_text())
    feats = add_features(current_raw[RAW_FEATURES])
    sample = profile["__sample__"]
    rows = []
    for col in feats.columns:
        cur = feats[col].dropna().to_numpy()
        rows.append({"signal": col, "psi": psi(profile[col], cur), "ks_stat": ks_2samp(sample[col], cur).statistic})
    scores = bundle["pipeline"].predict_proba(current_raw[RAW_FEATURES])[:, 1]
    rows.append({"signal": "MODEL SCORE", "psi": psi(profile["__score__"], scores), "ks_stat": np.nan})
    out = pd.DataFrame(rows)
    out["status"] = np.select([out.psi > 0.20, (out.psi > 0.10) | (out.ks_stat > 0.10)], ["ALERT", "watch"], "ok")
    return out.sort_values("psi", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--current", required=True, help="CSV with the raw feature columns")
    args = ap.parse_args()
    bundle = joblib.load(ARTIFACT_DIR / "model.joblib")
    report = drift_report(pd.read_csv(args.current), bundle)
    report.to_csv(ARTIFACT_DIR / "drift_report.csv", index=False)
    print(report.round(4).to_string(index=False))
    alerts = report[report.status == "ALERT"].signal.tolist()
    print(f"\n{len(alerts)} ALERT signal(s): {alerts or 'none'}"
          + (" -> open a retraining review" if alerts else ""))


if __name__ == "__main__":
    main()
