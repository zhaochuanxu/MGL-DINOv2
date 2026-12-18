"""Shared metric utilities."""
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def acc_and_macro_f1(y_true, y_pred, n_classes):
    """Lightweight numpy accuracy + macro-F1 (no sklearn import).

    Kept dependency-free on purpose: DataLoader worker processes on Windows
    re-import the main module, and importing sklearn there exhausts the
    paging file (scipy._arpack DLL load failure).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    acc = float((y_true == y_pred).mean()) if len(y_true) else 0.0
    f1s = []
    for c in range(n_classes):
        tp = float(np.sum((y_pred == c) & (y_true == c)))
        fp = float(np.sum((y_pred == c) & (y_true != c)))
        fn = float(np.sum((y_pred != c) & (y_true == c)))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return acc, float(np.mean(f1s))


def compute_metrics(y_true, y_pred, class_names):
    n = len(class_names)
    labels = list(range(n))
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    per_class = {
        class_names[i]: {
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f[i]),
            "support": int(s[i]),
        }
        for i in range(n)
    }
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "n_samples": int(len(y_true)),
    }


def top_confusions(cm, class_names, top_k=5):
    """Most frequent off-diagonal (true -> predicted) pairs."""
    cm = np.asarray(cm)
    pairs = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm[i, j] > 0:
                pairs.append(
                    {
                        "true": class_names[i],
                        "pred": class_names[j],
                        "count": int(cm[i, j]),
                        "rate_of_true_class": float(cm[i, j] / cm[i].sum()),
                    }
                )
    pairs.sort(key=lambda d: -d["count"])
    return pairs[:top_k]
