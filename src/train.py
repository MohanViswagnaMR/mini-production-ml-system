"""Phase 2: baselines, model selection, cost-based threshold, artifact export.

Run from the repo root:   python -m src.train
Writes  artifacts/model.joblib           fitted pipeline + threshold + metadata (what the API loads)
        artifacts/metrics.json           split sizes, validation and test results
        artifacts/reference_profile.json training distributions for drift monitoring
        artifacts/figures/*.png          PR curves, cost curve, confusion matrix
        data/holdout_transactions.csv    newest 15% without labels (input for the benchmark and the drift monitor)

Rules that keep it leakage-free: every model is fitted on TRAIN only; the model and the threshold are
chosen on VALIDATION; TEST is touched once, at the end, for the reported numbers.
"""
import json
import platform
import time
from datetime import datetime, timezone

import joblib
import lightgbm
import numpy as np
import sklearn
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src import evaluate as ev
from src.data_pipeline import ARTIFACT_DIR, DATA_DIR, RAW_FEATURES, SEED, TARGET, add_features, load_raw, temporal_split
from src.monitor import build_reference_profile

MODEL_VERSION = "1.0.0"
REVIEW_COST = 5.0   # EUR per alert (analyst time + customer friction). A missed fraud costs its full amount.


def candidates():
    def features():
        return FunctionTransformer(add_features)   # stateless, so it is safe inside every pipeline

    models = {
        "Dummy (always genuine)": make_pipeline(features(), DummyClassifier(strategy="prior")),
        "LogReg (balanced)": make_pipeline(features(), StandardScaler(),
                                           LogisticRegression(class_weight="balanced", max_iter=3000)),
    }
    # With only ~365 fraud rows, default LightGBM (31 leaves, no penalty) memorises them and becomes
    # unstable. Small trees, >=100 rows per leaf, an L2 penalty and a slow learning rate keep it general.
    # Imbalance is handled by the cost-based threshold below, not by re-weighting.
    models["LightGBM"] = make_pipeline(features(), LGBMClassifier(
        n_estimators=500, learning_rate=0.02, num_leaves=15, min_child_samples=100, reg_lambda=5.0,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1))
    return models


def split_info(name, d):
    return {"split": name, "rows": len(d), "fraud": int(d[TARGET].sum()), "fraud_rate": round(float(d[TARGET].mean()), 5)}


def main():
    t_start = time.perf_counter()
    df = load_raw()
    train, val, test = temporal_split(df)
    splits = [split_info(n, d) for n, d in (("train", train), ("validation", val), ("test", test))]
    for s in splits:
        print(f"{s['split']:<11}{s['rows']:>8,} rows {s['fraud']:>5} fraud ({s['fraud_rate']:.3%})")

    X = lambda d: d[RAW_FEATURES]
    y = lambda d: d[TARGET].to_numpy()
    amt = lambda d: d["Amount"].to_numpy()

    # 1) fit every candidate on TRAIN, compare on VALIDATION
    fitted, val_scores, val_results = {}, {}, {}
    for name, pipe in candidates().items():
        t0 = time.perf_counter()
        pipe.fit(X(train), y(train))
        p = pipe.predict_proba(X(val))[:, 1]
        thr, _, _ = ev.best_threshold(y(val), p, amt(val), REVIEW_COST)
        fitted[name], val_scores[name] = pipe, p
        val_results[name] = {**ev.summarize(y(val), p, amt(val), thr, REVIEW_COST),
                             "fit_seconds": round(time.perf_counter() - t0, 2)}
        print(f"{name:<24} val PR-AUC {val_results[name]['pr_auc']:.4f}  fit {val_results[name]['fit_seconds']}s")

    best = max((n for n in fitted if not n.startswith("Dummy")), key=lambda n: val_results[n]["pr_auc"])
    threshold, grid, costs = ev.best_threshold(y(val), val_scores[best], amt(val), REVIEW_COST)
    print(f"\nselected: {best}  (cost-optimal threshold on validation = {threshold:.3f})")

    # 2) one look at TEST for the reported numbers (baselines use their own validation thresholds)
    test_scores = {n: fitted[n].predict_proba(X(test))[:, 1] for n in fitted}
    test_results = {n: ev.summarize(y(test), test_scores[n], amt(test), val_results[n]["threshold"], REVIEW_COST)
                    for n in fitted}
    no_model_cost = float(amt(test)[y(test) == 1].sum())   # approve everything: every fraud is lost

    # 3) artifacts
    figs = ARTIFACT_DIR / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    ev.plot_pr_curves(y(test), {n: test_scores[n] for n in ("Dummy (always genuine)", "LogReg (balanced)", best)},
                      figs / "pr_curves_test.png")
    ev.plot_cost_curve(grid, costs, threshold, figs / "cost_vs_threshold_val.png")
    ev.plot_confusion(y(test), test_scores[best], threshold, figs / "confusion_test.png")

    bundle = {
        "pipeline": fitted[best], "threshold": threshold, "model_name": best, "model_version": MODEL_VERSION,
        "features": RAW_FEATURES, "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "lightgbm": lightgbm.__version__},
    }
    joblib.dump(bundle, ARTIFACT_DIR / "model.joblib")
    build_reference_profile(X(train), fitted[best].predict_proba(X(train))[:, 1])
    metrics = {"model": {k: v for k, v in bundle.items() if k != "pipeline"}, "review_cost_eur": REVIEW_COST,
               "splits": splits, "validation": val_results, "test": test_results,
               "test_cost_without_model_eur": no_model_cost}
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    holdout = test[RAW_FEATURES].copy()
    holdout.insert(0, "transaction_id", [f"tx-{i:06d}" for i in test["event_order"]])
    holdout.to_csv(DATA_DIR / "holdout_transactions.csv", index=False)

    # 4) summary
    print(f"\nTEST period ({len(test):,} transactions, {int(y(test).sum())} fraud, "
          f"EUR {no_model_cost:,.0f} of fraud if nothing is blocked)")
    print(f"{'model':<24}{'PR-AUC':>8}{'R@P90':>7}{'prec':>7}{'recall':>8}{'F1':>7}{'acc':>8}{'alerts':>8}{'cost EUR':>10}")
    for n, r in test_results.items():
        print(f"{n:<24}{r['pr_auc']:>8.3f}{r['recall_at_p90']:>7.2f}{r['precision']:>7.2f}{r['recall']:>8.2f}"
              f"{r['f1']:>7.2f}{r['accuracy']:>8.4f}{r['tp'] + r['fp']:>8}{r['cost_eur']:>10,.0f}")
    print(f"\nsaved artifacts/model.joblib ({best}) in {time.perf_counter() - t_start:.0f}s")


if __name__ == "__main__":
    main()
