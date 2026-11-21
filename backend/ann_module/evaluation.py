"""
Comprehensive Evaluation Metrics for the Artificial Neural Network (ANN) Module.

Calculates:
- Regression Metrics (Repair Cost): MAE, MSE, RMSE, R² Score.
- Classification Metrics (Damage Severity): Accuracy, Macro/Weighted Precision,
  Recall, F1-Score, and 3x3 Confusion Matrix.
Zero external C-extension dependencies with pure NumPy implementations.
"""

import math
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from backend.ann_module.model import SEVERITY_CLASSES


def compute_regression_metrics(
    y_true: Union[List[float], np.ndarray],
    y_pred: Union[List[float], np.ndarray],
) -> Dict[str, float]:
    """
    Computes standard regression evaluation metrics: MAE, MSE, RMSE, R² Score.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)

    if len(yt) == 0:
        return {"mae": 0.0, "mse": 0.0, "rmse": 0.0, "r2": 0.0, "sample_count": 0}

    # MAE
    mae = float(np.mean(np.abs(yt - yp)))

    # MSE
    mse = float(np.mean((yt - yp) ** 2))

    # RMSE
    rmse = float(math.sqrt(mse))

    # R² Score: 1 - SS_res / SS_tot
    ss_res = np.sum((yt - yp) ** 2)
    ss_tot = np.sum((yt - np.mean(yt)) ** 2)
    if ss_tot < 1e-9:
        r2 = 1.0 if ss_res < 1e-9 else 0.0
    else:
        r2 = float(1.0 - (ss_res / ss_tot))

    # Mean Absolute Percentage Error (MAPE)
    nonzero_mask = yt > 1.0
    if np.any(nonzero_mask):
        mape = float(np.mean(np.abs((yt[nonzero_mask] - yp[nonzero_mask]) / yt[nonzero_mask])) * 100.0)
    else:
        mape = 0.0

    return {
        "mae": round(mae, 2),
        "mse": round(mse, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
        "mape_percent": round(mape, 2),
        "sample_count": int(len(yt)),
    }


def compute_classification_metrics(
    y_true: Union[List[int], np.ndarray],
    y_pred: Union[List[int], np.ndarray],
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Computes classification evaluation metrics:
    Accuracy, Macro Precision, Recall, F1, Weighted F1, and Confusion Matrix.
    """
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    classes = class_names or SEVERITY_CLASSES
    num_classes = len(classes)

    if len(yt) == 0:
        return {
            "accuracy": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0,
            "weighted_f1": 0.0,
            "confusion_matrix": [],
            "per_class": {},
            "sample_count": 0,
        }

    # Accuracy
    accuracy = float(np.mean(yt == yp))

    # Confusion matrix: rows = true, cols = predicted
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(yt, yp):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1

    per_class = {}
    precisions = []
    recalls = []
    f1s = []
    supports = []

    for i, cname in enumerate(classes):
        tp = float(cm[i, i])
        fp = float(np.sum(cm[:, i]) - tp)
        fn = float(np.sum(cm[i, :]) - tp)
        support = float(np.sum(cm[i, :]))
        supports.append(support)

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

        per_class[cname] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "support": int(support),
        }

    macro_precision = float(np.mean(precisions))
    macro_recall = float(np.mean(recalls))
    macro_f1 = float(np.mean(f1s))

    total_support = float(np.sum(supports))
    if total_support > 0:
        weighted_f1 = float(np.sum(np.array(f1s) * np.array(supports)) / total_support)
    else:
        weighted_f1 = macro_f1

    return {
        "accuracy": round(accuracy, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "confusion_matrix": cm.tolist(),
        "classes": classes,
        "per_class": per_class,
        "sample_count": int(len(yt)),
    }
