"""Metrics and plots. Accuracy is reported only to show why it is useless here: a model that never
flags fraud is 99.8% accurate. Decisions use PR-AUC, recall at high precision, and money."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score)


def recall_at_precision(y, p, min_precision=0.90):
    """Share of fraud caught while at least 90% of the alerts are real fraud."""
    precision, recall, _ = precision_recall_curve(y, p)
    ok = precision >= min_precision
    return float(recall[ok].max()) if ok.any() else 0.0


def business_cost(y, p, amount, threshold, review_cost):
    """EUR lost: every missed fraud costs its amount, every alert costs one manual review."""
    flagged = p >= threshold
    return float(amount[(y == 1) & ~flagged].sum() + review_cost * flagged.sum())


def best_threshold(y, p, amount, review_cost):
    """Threshold with the lowest business cost. Call this on VALIDATION data only."""
    # even steps, plus the model's own top-score quantiles (fine resolution where alerts are decided)
    grid = np.unique(np.r_[np.linspace(0.005, 0.995, 199), np.quantile(p, 1 - np.logspace(-5, -1, 200))])
    costs = np.array([business_cost(y, p, amount, t, review_cost) for t in grid])
    return float(grid[costs.argmin()]), grid, costs


def summarize(y, p, amount, threshold, review_cost):
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "recall_at_p90": recall_at_precision(y, p),
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0,
        "accuracy": float((tp + tn) / len(y)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "fraud_eur_missed": float(amount[(y == 1) & (pred == 0)].sum()),
        "cost_eur": business_cost(y, p, amount, threshold, review_cost),
    }


def plot_pr_curves(y, scores: dict, path):
    plt.figure(figsize=(6, 4.5))
    for name, p in scores.items():
        precision, recall, _ = precision_recall_curve(y, p)
        plt.step(recall, precision, where="post", label=f"{name} (PR-AUC {average_precision_score(y, p):.3f})")
    plt.xlabel("Recall (share of fraud caught)")
    plt.ylabel("Precision (share of alerts that are fraud)")
    plt.title("Precision-recall on the test period")
    plt.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_cost_curve(grid, costs, chosen, path):
    plt.figure(figsize=(6, 3.5))
    plt.plot(grid, costs)
    plt.axvline(chosen, color="red", ls="--", label=f"chosen threshold {chosen:.3f}")
    plt.xlabel("Decision threshold"); plt.ylabel("Business cost on validation (EUR)")
    plt.title("Threshold chosen by cost, not by 0.5")
    plt.legend(); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_confusion(y, p, threshold, path):
    ConfusionMatrixDisplay.from_predictions(y, (p >= threshold).astype(int), display_labels=["genuine", "fraud"],
                                            colorbar=False)
    plt.title(f"Test period, threshold {threshold:.3f}")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
