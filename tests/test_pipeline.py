"""Data-pipeline tests: the split is strictly chronological and feature engineering is stateless."""
import numpy as np
import pandas as pd

from src.data_pipeline import RAW_FEATURES, add_features, temporal_split


def _frame(n=200):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(n, len(RAW_FEATURES))), columns=RAW_FEATURES)
    df["Amount"] = rng.exponential(80, n)
    df["Class"] = 0
    df["event_order"] = rng.permutation(n)   # shuffled on purpose: the split must re-sort by time
    return df


def test_split_is_chronological_and_complete():
    train, val, test = temporal_split(_frame())
    assert train.event_order.max() < val.event_order.min()
    assert val.event_order.max() < test.event_order.min()
    assert len(train) + len(val) + len(test) == 200


def test_add_features_is_stateless_and_tolerates_missing_values():
    X = _frame()[RAW_FEATURES]
    X.loc[0, "Amount"] = np.nan
    a, b = add_features(X), add_features(X)
    assert "Amount" not in a and "log_amount" in a
    pd.testing.assert_frame_equal(a, b)   # same input -> same output, nothing learnt
    assert X.shape[1] == len(RAW_FEATURES)   # caller's frame is not modified
