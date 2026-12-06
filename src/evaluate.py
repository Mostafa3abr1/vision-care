"""Evaluation metrics for multi-label retinal fundus screening (DR, Glaucoma, derived Normal)."""

from typing import Dict, List, Sequence, Union
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_score, roc_auc_score


def _binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict:
    y_true = np.asarray(y_true).astype(int)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    precision = precision_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    return {
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision),
        "f1": float(f1),
        "roc_auc": float(auc),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str] = None,
    threshold: Union[float, Sequence[float]] = 0.5,
) -> Dict:
    """Compute per-class (DR, Glaucoma) and derived Normal metrics.

    `threshold` can be one float for all classes or one value per class
    (e.g. tuned screening thresholds [0.15, 0.06]).
    """
    if class_names is None:
        class_names = ["DR", "Glaucoma"]
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    if np.isscalar(threshold):
        thresholds = [float(threshold)] * len(class_names)
    else:
        thresholds = [float(t) for t in threshold]

    results = {}
    aucs = []
    f1s = []
    for idx, name in enumerate(class_names):
        m = _binary_metrics(y_true[:, idx], y_prob[:, idx], threshold=thresholds[idx])
        results[name] = m
        if not np.isnan(m["roc_auc"]):
            aucs.append(m["roc_auc"])
        f1s.append(m["f1"])

    # Derived Normal: true if both DR==0 and Glaucoma==0; score = min(1 - p_dr, 1 - p_gl)
    norm_true = ((y_true[:, 0] == 0) & (y_true[:, 1] == 0)).astype(int)
    # Predicted Normal = no disease crosses its own threshold
    norm_pred = ((y_prob[:, 0] < thresholds[0]) & (y_prob[:, 1] < thresholds[1])).astype(int)
    norm_score = np.minimum(1.0 - y_prob[:, 0], 1.0 - y_prob[:, 1])
    tn, fp, fn, tp = confusion_matrix(norm_true, norm_pred, labels=[0, 1]).ravel()
    results["Normal"] = {
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "precision": float(precision_score(norm_true, norm_pred, zero_division=0)),
        "f1": float(f1_score(norm_true, norm_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(norm_true, norm_score)) if len(np.unique(norm_true)) > 1 else float("nan"),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }

    results["macro_auc_diseases"] = float(np.mean(aucs)) if aucs else float("nan")
    results["macro_f1_diseases"] = float(np.mean(f1s)) if f1s else float("nan")
    return results


def format_metrics_table(metrics: Dict) -> str:
    """Format evaluation metrics into a readable text table."""
    lines = [
        f"{'Class':<10} | {'Sens':>6} | {'Spec':>6} | {'AUC':>6} | {'F1':>6} | {'CM (TN, FP, FN, TP)'}",
        "-" * 72,
    ]
    for name in ["DR", "Glaucoma", "Normal"]:
        if name not in metrics:
            continue
        m = metrics[name]
        cm = m["confusion_matrix"]
        lines.append(
            f"{name:<10} | {m['sensitivity']:6.3f} | {m['specificity']:6.3f} | "
            f"{m['roc_auc']:6.3f} | {m['f1']:6.3f} | ({cm['tn']}, {cm['fp']}, {cm['fn']}, {cm['tp']})"
        )
    lines.append("-" * 72)
    lines.append(
        f"Macro Disease AUC: {metrics['macro_auc_diseases']:.4f} | "
        f"Macro Disease F1: {metrics['macro_f1_diseases']:.4f}"
    )
    return "\n".join(lines)
