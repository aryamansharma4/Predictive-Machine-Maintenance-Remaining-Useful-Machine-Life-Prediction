from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

STATUS_LABELS: List[str] = ["green", "yellow", "red"]


def nasa_asymmetric_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute the official NASA C-MAPSS asymmetric scoring function (lower is better)."""
    diff = np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
    scores = np.where(
        diff < 0, np.exp(-diff / 13.0) - 1.0, np.exp(diff / 10.0) - 1.0
    )
    return float(np.sum(scores))


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Return RMSE, MAE, and NASA score rounded for reporting."""
    y_pred_clipped = np.clip(y_pred, 0.0, None)
    return {
        "rmse": round(float(root_mean_squared_error(y_true, y_pred_clipped)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred_clipped)), 4),
        "nasa_score": round(nasa_asymmetric_score(y_true, y_pred_clipped), 2),
    }


def map_rul_status(
    rul: float, green_min: float = 50.0, yellow_min: float = 20.0
) -> str:
    """Map an RUL value in cycles to green / yellow / red health status."""
    if rul >= green_min:
        return "green"
    if rul >= yellow_min:
        return "yellow"
    return "red"


def status_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    green_min: float = 50.0,
    yellow_min: float = 20.0,
) -> Dict[str, Dict[str, int]]:
    """Build a 3x3 confusion matrix dict keyed by true status then predicted status."""
    matrix: Dict[str, Dict[str, int]] = {
        true_lbl: {pred_lbl: 0 for pred_lbl in STATUS_LABELS}
        for true_lbl in STATUS_LABELS
    }
    y_pred_clipped = np.clip(y_pred, 0.0, None)
    for t_val, p_val in zip(y_true, y_pred_clipped):
        t_status = map_rul_status(float(t_val), green_min, yellow_min)
        p_status = map_rul_status(float(p_val), green_min, yellow_min)
        matrix[t_status][p_status] += 1
    return matrix


def evaluate_extended(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    green_min: float = 50.0,
    yellow_min: float = 20.0,
) -> Dict[str, Any]:
    """Compute regression, asymmetry, and health-status metrics for a model."""
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_pred_clipped = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)
    errors = y_pred_clipped - y_true_arr
    abs_errors = np.abs(errors)

    base = evaluate_predictions(y_true_arr, y_pred_clipped)

    true_statuses = [map_rul_status(float(v), green_min, yellow_min) for v in y_true_arr]
    pred_statuses = [map_rul_status(float(v), green_min, yellow_min) for v in y_pred_clipped]
    status_matches = sum(t == p for t, p in zip(true_statuses, pred_statuses))

    true_red_indices = [i for i, s in enumerate(true_statuses) if s == "red"]
    red_recall: Optional[float] = None
    if true_red_indices:
        red_hits = sum(pred_statuses[i] == "red" for i in true_red_indices)
        red_recall = round(100.0 * red_hits / len(true_red_indices), 2)

    return {
        **base,
        "r2": round(float(r2_score(y_true_arr, y_pred_clipped)), 4),
        "mean_error": round(float(np.mean(errors)), 4),
        "max_abs_error": round(float(np.max(abs_errors)), 2),
        "within_10_pct": round(float(100.0 * np.mean(abs_errors <= 10.0)), 2),
        "early_count": int(np.sum(errors <= 0.0)),
        "late_count": int(np.sum(errors > 0.0)),
        "status_accuracy_pct": round(100.0 * status_matches / len(y_true_arr), 2),
        "red_recall_pct": red_recall,
    }
