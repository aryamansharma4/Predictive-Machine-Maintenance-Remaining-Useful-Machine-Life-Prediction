import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import pyparsing as pp

# Compatibility shim for httplib2 when pyparsing < 3.1 is installed
if not hasattr(pp, "DelimitedList"):
    pp.DelimitedList = pp.delimitedList

import joblib
import numpy as np
import pandas as pd

from src.data import load_cmapss_file, load_test_targets
from src.features import (
    build_rolling_features,
    build_sequence_windows,
    extract_last_cycle_tabular,
)
from src.metrics import (
    STATUS_LABELS,
    evaluate_extended,
    map_rul_status,
    status_confusion_matrix,
)

DEFAULT_TEST_FILE = Path("data/raw/test_FD001.txt")
DEFAULT_RUL_FILE = Path("data/raw/RUL_FD001.txt")
DEFAULT_ARTIFACTS_DIR = Path("artifacts")
DEFAULT_REPORTS_DIR = Path("reports")

TABULAR_MODEL_NAMES = ["linear_regression", "random_forest", "xgboost"]


def _load_ground_truth(rul_path: Path, cap_rul: bool, rul_cap: int) -> np.ndarray:
    """Load RUL ground truth array, optionally capped at `rul_cap`."""
    if cap_rul:
        return load_test_targets(rul_path, cap=rul_cap)
    return pd.read_csv(rul_path, sep=r"\s+", header=None)[0].to_numpy(dtype=np.float32)


def _predict_all_models(
    test_scaled: pd.DataFrame,
    config: Dict[str, Any],
    artifacts_dir: Path,
) -> Dict[str, np.ndarray]:
    """Run last-cycle test inference for every trained model found in `artifacts_dir`."""
    kept_cols = config["kept_columns"]
    tabular_cols = config["tabular_feature_columns"]
    window_size = int(config["window_size"])

    predictions: Dict[str, np.ndarray] = {}

    available_tabular = [
        name for name in TABULAR_MODEL_NAMES if (artifacts_dir / f"{name}.joblib").exists()
    ]
    if available_tabular:
        test_feat = build_rolling_features(test_scaled, kept_cols, window=window_size)
        X_test_tab = extract_last_cycle_tabular(test_feat, tabular_cols)
        for name in available_tabular:
            model = joblib.load(artifacts_dir / f"{name}.joblib")
            predictions[name] = np.clip(model.predict(X_test_tab), 0.0, None)

    lstm_path = artifacts_dir / "lstm.keras"
    if lstm_path.exists():
        import tensorflow as tf

        X_test_seq, _ = build_sequence_windows(
            test_scaled, kept_cols, window=window_size, last_only=True
        )
        lstm_model = tf.keras.models.load_model(lstm_path)
        raw_preds = lstm_model.predict(X_test_seq, verbose=0).reshape(-1)
        predictions["lstm"] = np.clip(raw_preds, 0.0, None)

    if not predictions:
        raise FileNotFoundError(
            f"No trained model files found in {artifacts_dir}. Run `python train.py` first."
        )

    return predictions


def run_evaluation(
    test_file: Path = DEFAULT_TEST_FILE,
    rul_file: Path = DEFAULT_RUL_FILE,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    cap_rul: bool = True,
) -> Dict[str, Any]:
    """Evaluate all saved models on the test set and persist CSV/JSON reports."""
    config_path = artifacts_dir / "config.json"
    scaler_path = artifacts_dir / "scaler.joblib"
    if not config_path.exists() or not scaler_path.exists():
        raise FileNotFoundError(
            "Missing config.json or scaler.joblib. Run `python train.py` first."
        )
    if not test_file.exists() or not rul_file.exists():
        raise FileNotFoundError(f"Test dataset not found: {test_file} / {rul_file}")

    with open(config_path, "r", encoding="utf-8") as f:
        config: Dict[str, Any] = json.load(f)

    scaler = joblib.load(scaler_path)
    kept_cols: List[str] = config["kept_columns"]
    rul_cap = int(config["rul_cap"])
    green_min = float(config["status_thresholds"]["green_min"])
    yellow_min = float(config["status_thresholds"]["yellow_min"])
    active_best = config["best_model"]

    raw_test = load_cmapss_file(test_file)
    y_true = _load_ground_truth(rul_file, cap_rul=cap_rul, rul_cap=rul_cap)

    engine_summary = (
        raw_test.groupby("unit_id")["cycle"].max().sort_index()
    )
    engine_ids = engine_summary.index.astype(int).tolist()
    engine_cycles = engine_summary.astype(int).tolist()

    if len(engine_ids) != len(y_true):
        raise ValueError(
            f"Mismatch: {len(engine_ids)} engines in {test_file.name} vs "
            f"{len(y_true)} targets in {rul_file.name}."
        )

    test_scaled = raw_test.copy()
    test_scaled[kept_cols] = scaler.transform(raw_test[kept_cols])

    model_preds = _predict_all_models(test_scaled, config, artifacts_dir)

    summary_rows: List[Dict[str, Any]] = []
    for name, preds in model_preds.items():
        metrics = evaluate_extended(
            y_true, preds, green_min=green_min, yellow_min=yellow_min
        )
        summary_rows.append({"model": name, **metrics})

    summary_df = pd.DataFrame(summary_rows).sort_values("rmse").reset_index(drop=True)
    focus_model = active_best if active_best in model_preds else str(summary_df.iloc[0]["model"])
    focus_preds = model_preds[focus_model]

    y_true_f = np.asarray(y_true, dtype=np.float64)
    focus_preds_f = np.asarray(focus_preds, dtype=np.float64)

    per_engine_df = pd.DataFrame(
        {
            "unit_id": engine_ids,
            "cycles": engine_cycles,
            "true_rul": np.round(y_true_f, 2),
            "true_status": [
                map_rul_status(float(v), green_min, yellow_min) for v in y_true_f
            ],
        }
    )

    for name, preds in model_preds.items():
        preds_f = np.asarray(preds, dtype=np.float64)
        per_engine_df[f"{name}_pred"] = np.round(preds_f, 2)
        per_engine_df[f"{name}_error"] = np.round(preds_f - y_true_f, 2)

    per_engine_df["best_model_pred"] = np.round(focus_preds_f, 2)
    per_engine_df["best_model_error"] = np.round(focus_preds_f - y_true_f, 2)
    per_engine_df["best_model_abs_error"] = np.round(np.abs(focus_preds_f - y_true_f), 2)
    per_engine_df["best_model_status"] = [
        map_rul_status(float(v), green_min, yellow_min) for v in focus_preds_f
    ]
    per_engine_df["status_match"] = (
        per_engine_df["true_status"] == per_engine_df["best_model_status"]
    )

    confusion = status_confusion_matrix(
        y_true, focus_preds, green_min=green_min, yellow_min=yellow_min
    )

    worst_engines = (
        per_engine_df.sort_values("best_model_abs_error", ascending=False)
        .head(10)[
            [
                "unit_id",
                "cycles",
                "true_rul",
                "best_model_pred",
                "best_model_error",
                "true_status",
                "best_model_status",
            ]
        ]
        .to_dict(orient="records")
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(reports_dir / "evaluation_summary.csv", index=False)
    per_engine_df.to_csv(reports_dir / "per_engine_predictions.csv", index=False)

    report: Dict[str, Any] = {
        "dataset": test_file.name,
        "num_engines": len(engine_ids),
        "rul_capped": cap_rul,
        "rul_cap": rul_cap if cap_rul else None,
        "active_best_model": focus_model,
        "summary": summary_df.to_dict(orient="records"),
        "best_model_metrics": summary_df[summary_df["model"] == focus_model].iloc[0].to_dict(),
        "status_labels": STATUS_LABELS,
        "confusion_matrix": confusion,
        "worst_engines": worst_engines,
        "per_engine": per_engine_df[
            [
                "unit_id",
                "cycles",
                "true_rul",
                "best_model_pred",
                "best_model_error",
                "true_status",
                "best_model_status",
                "status_match",
            ]
        ].to_dict(orient="records"),
    }

    with open(reports_dir / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def _print_console_report(report: Dict[str, Any]) -> None:
    """Pretty-print the evaluation summary, confusion matrix, and worst errors."""
    print("=" * 72)
    print(
        f"RUL MODEL EVALUATOR | Dataset: {report['dataset']} "
        f"({report['num_engines']} engines) | Active Best: {report['active_best_model']}"
    )
    print("=" * 72)

    summary_df = pd.DataFrame(report["summary"])
    print("\n1. Model Comparison:")
    print(summary_df.to_string(index=False))

    bm = report["best_model_metrics"]
    print(f"\n2. Best Model ({bm['model']}) Diagnostics:")
    print(
        f"   RMSE={bm['rmse']} | MAE={bm['mae']} | NASA Score={bm['nasa_score']} | R2={bm['r2']}"
    )
    print(
        f"   Mean Bias={bm['mean_error']:+.2f} cycles | Max |Error|={bm['max_abs_error']} | "
        f"Within +/-10 cycles={bm['within_10_pct']}%"
    )
    print(
        f"   Early/On-time={bm['early_count']} | Late (Over-estimated)={bm['late_count']} | "
        f"Status Accuracy={bm['status_accuracy_pct']}% | Red Recall={bm['red_recall_pct']}%"
    )

    print("\n3. Health Status Confusion Matrix (rows=True, cols=Predicted):")
    cm_df = pd.DataFrame(report["confusion_matrix"]).T[STATUS_LABELS]
    print(cm_df.to_string())

    print("\n4. Top 5 Largest-Error Engines:")
    worst_df = pd.DataFrame(report["worst_engines"][:5])
    print(worst_df.to_string(index=False))
    print("\nSaved reports to: reports/evaluation_summary.csv, reports/per_engine_predictions.csv, reports/evaluation_report.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate all trained RUL models on a C-MAPSS test set."
    )
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST_FILE)
    parser.add_argument("--rul-file", type=Path, default=DEFAULT_RUL_FILE)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument(
        "--no-cap",
        action="store_true",
        help="Evaluate against uncapped ground-truth RUL instead of config rul_cap.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    eval_report = run_evaluation(
        test_file=args.test_file,
        rul_file=args.rul_file,
        artifacts_dir=args.artifacts_dir,
        reports_dir=args.reports_dir,
        cap_rul=not args.no_cap,
    )
    _print_console_report(eval_report)
