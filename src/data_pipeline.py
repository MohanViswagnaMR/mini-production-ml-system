"""Phase 1: ingestion, leakage-free temporal split, stateless feature engineering.

Problem: score every card transaction for fraud in real time (online serving).
  target  Class (1 = fraud, 0 = genuine), about 0.17% positive -> extreme imbalance
  inputs  V1-V28 PCA components (the bank released these instead of raw card data)
          Amount transaction amount (EUR)
Data:   OpenML dataset 1597 "creditcard" (ULB / Worldline, Sept 2013): 284,807 transactions over 2 days.
        The OpenML copy drops the 'Time' column but keeps the rows in their original
        chronological order (checked: first/last rows and the first fraud at row 541 match the
        original file), so the row position is used as the time order for splitting.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
RAW_CSV = DATA_DIR / "creditcard.csv"
OPENML_ID = 1597
SEED = 42

RAW_FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]   # exactly what a caller sends
TARGET = "Class"
ORDER = "event_order"                                          # chronological position, used ONLY to split
SPLIT = (0.70, 0.15, 0.15)                                     # train / validation / test


def load_raw() -> pd.DataFrame:
    """Download once from OpenML (no account needed), then read the local copy."""
    if not RAW_CSV.exists():
        from sklearn.datasets import fetch_openml
        frame = fetch_openml(data_id=OPENML_ID, as_frame=True, parser="auto").frame
        DATA_DIR.mkdir(exist_ok=True)
        frame.to_csv(RAW_CSV, index=False)
    df = pd.read_csv(RAW_CSV)
    df[TARGET] = df[TARGET].astype(str).str.strip("'").astype(int)
    df[ORDER] = np.arange(len(df))              # file order = time order
    before = len(df)
    df = df.drop_duplicates(subset=RAW_FEATURES + [TARGET], keep="first")
    print(f"loaded {before:,} rows, dropped {before - len(df):,} exact duplicate transactions")
    return df


def temporal_split(df: pd.DataFrame):
    """Cut in time order: train = oldest 70%, validation = next 15%, test = newest 15%.

    A random split would put later transactions (and later fraud patterns) into training, so the
    model would be tested on the past while having seen the future: look-ahead leakage.
    """
    df = df.sort_values(ORDER, kind="stable").reset_index(drop=True)
    a = int(len(df) * SPLIT[0])
    b = int(len(df) * (SPLIT[0] + SPLIT[1]))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Stateless feature engineering: no fitted parameters, so nothing can leak between splits.

    It runs INSIDE the saved model pipeline, so training, the API and the batch CLI all execute
    exactly the same code (no training/serving skew).
    """
    X = X[RAW_FEATURES].copy()
    X["log_amount"] = np.log1p(X["Amount"].clip(lower=0))   # amounts are heavily right-skewed
    return X.drop(columns=["Amount"])
