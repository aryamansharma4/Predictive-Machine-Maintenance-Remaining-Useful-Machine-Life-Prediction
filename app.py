import json
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template, request

from evaluate import run_evaluation
from predict import RULPredictor, parse_uploaded_csv
from src.data import load_cmapss_file

DATA_PATH = Path("data/raw/test_FD001.txt")
METRICS_PATH = Path("reports/metrics.csv")
EVAL_REPORT_PATH = Path("reports/evaluation_report.json")

app = Flask(__name__)

# Loaded once at server start
predictor = RULPredictor()
test_df = load_cmapss_file(DATA_PATH) if DATA_PATH.exists() else pd.DataFrame()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "model": predictor.best_model_name})


@app.get("/api/engines")
def list_engines():
    if test_df.empty:
        return jsonify({"engines": []})
    ids = sorted(test_df["unit_id"].unique().astype(int).tolist())
    return jsonify({"engines": ids})


@app.get("/api/engine/<int:engine_id>")
def get_engine(engine_id: int):
    if test_df.empty:
        return jsonify({"error": "Dataset not loaded"}), 404
    sub = test_df[test_df["unit_id"] == engine_id].sort_values("cycle")
    if sub.empty:
        return jsonify({"error": f"Engine {engine_id} not found"}), 404

    return jsonify(
        {
            "engine_id": engine_id,
            "cycles": sub["cycle"].astype(int).tolist(),
            "sensors": {
                col: sub[col].round(4).tolist()
                for col in predictor.kept_cols
                if col.startswith("sensor_")
            },
        }
    )


@app.post("/api/predict")
def predict_endpoint():
    try:
        if "file" in request.files:
            uploaded = request.files["file"]
            if not uploaded or uploaded.filename == "":
                return jsonify({"error": "No CSV file selected."}), 400
            engine_df = parse_uploaded_csv(uploaded)
        else:
            payload = request.get_json(silent=True)
            if not payload or "engine_id" not in payload:
                return (
                    jsonify(
                        {
                            "error": "Provide JSON {'engine_id': <int>} or upload a CSV 'file'."
                        }
                    ),
                    400,
                )
            try:
                engine_id = int(payload["engine_id"])
            except (TypeError, ValueError):
                return jsonify({"error": "engine_id must be an integer."}), 400

            engine_df = test_df[test_df["unit_id"] == engine_id]
            if engine_df.empty:
                return jsonify({"error": f"Unknown engine_id: {engine_id}"}), 400

        result = predictor.predict(engine_df)
        clean_sorted = predictor.validate_dataframe(engine_df)
        result["cycles"] = clean_sorted["cycle"].astype(int).tolist()
        result["sensors"] = {
            col: clean_sorted[col].round(4).tolist()
            for col in predictor.kept_cols
            if col.startswith("sensor_")
        }
        return jsonify(result), 200

    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 400


@app.get("/api/metrics")
def get_metrics():
    if not METRICS_PATH.exists():
        return jsonify({"metrics": []})
    df = pd.read_csv(METRICS_PATH)
    return jsonify({"metrics": df.to_dict(orient="records")})


@app.get("/api/evaluation")
def get_evaluation():
    try:
        if EVAL_REPORT_PATH.exists():
            with open(EVAL_REPORT_PATH, "r", encoding="utf-8") as f:
                return jsonify(json.load(f)), 200
        report = run_evaluation()
        return jsonify(report), 200
    except Exception as exc:
        return jsonify({"error": f"Evaluation unavailable: {exc}"}), 400


@app.post("/api/evaluate")
def run_evaluation_endpoint():
    try:
        payload = request.get_json(silent=True) or {}
        cap_rul = not bool(payload.get("no_cap", False))
        report = run_evaluation(cap_rul=cap_rul)
        return jsonify(report), 200
    except Exception as exc:
        return jsonify({"error": f"Evaluation failed: {exc}"}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
