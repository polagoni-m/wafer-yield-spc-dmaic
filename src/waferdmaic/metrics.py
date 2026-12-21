"""Classification metrics with an explicit class list (so absent classes still appear)."""
from __future__ import annotations

import numpy as np

from waferdmaic.wafermap import CLASSES


def confusion(y_true, y_pred, n=len(CLASSES)) -> np.ndarray:
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def report(y_true, y_pred, classes=CLASSES) -> dict:
    cm = confusion(y_true, y_pred, len(classes))
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    predicted = cm.sum(axis=0).astype(float)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    pat = [i for i, c in enumerate(classes) if c != "none"]
    return {
        "classes": list(classes),
        "confusion": cm.tolist(),
        "accuracy": float(tp.sum() / cm.sum()),
        "macro_f1": float(f1.mean()),
        "macro_f1_patterns_only": float(f1[pat].mean()),
        "balanced_accuracy": float(recall.mean()),
        "per_class": {
            c: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i])}
            for i, c in enumerate(classes)
        },
    }


def decide(proba: np.ndarray, threshold: float = 0.5, none_idx: int = len(CLASSES) - 1) -> np.ndarray:
    """Inspection decision rule: flag a pattern when 1 - P(none) >= threshold, then take the most
    likely pattern class; otherwise call the wafer 'none'."""
    proba = np.asarray(proba)
    pat = proba.copy()
    pat[:, none_idx] = -1.0
    best_pat = pat.argmax(axis=1)
    return np.where(1.0 - proba[:, none_idx] >= threshold, best_pat, none_idx)
