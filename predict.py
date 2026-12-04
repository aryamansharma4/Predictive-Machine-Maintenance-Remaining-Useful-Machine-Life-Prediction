import json
from pathlib import Path
from typing import Any, Dict

import pyparsing as pp

# Compatibility shim for httplib2 when pyparsing < 3.1 is installed
if not hasattr(pp, "DelimitedList"):
    pp.DelimitedList = pp.delimitedList

import joblib
import pandas as pd

from src.data import ALL_COLS
from src.features import (
    build_rolling_features,
    build_sequence_windows,
    extract_last_cycle_tabular,
)

ARTIFACTS_DIR = Path("artifacts")


class RULPredictor:
    """Loads saved artifacts once and serves single-engine RUL predictions."""

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        config_path = artifacts_dir / "config.json"
        scaler_path = artifacts_dir / "scaler.joblib"

        if not config_path.exists() or not scaler_path.exists():
            raise FileNotFoundError(
                "Missing artifacts. Run `python train.py` before starting the server."
            )

        with open(config_path, "r", encoding="utf-8") as f:
            self.config: Dict[str, Any] = json.load(f)

        self.scaler = joblib.load(scaler_path)
        self.kept_cols = self.config["kept_columns"]
        self.tabular_cols = self.config["tabular_feature_columns"]
        self.window_size = int(self.config["window_size"])
        self.best_model_name = self.config["best_model"]
        self.thresholds = self.config["status_thresholds"]

        if self.best_model_name == "lstm":
            import tensorflow as tf

            self.model = tf.keras.models.load_model(artifacts_dir / "lstm.keras")
        else:
            self.model = joblib.load(artifacts_dir / f"{self.best_model_name}.joblib")

    def validate_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate uploaded or selected engine data; raise ValueError on invalid input."""
        if df is None or df.empty:
            raise ValueError("Input dataset is empty.")

        required = ["cycle"] + self.kept_cols
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        out = df.copy()
        if "unit_id" not in out.columns:
            out["unit_id"] = 1

        if out["unit_id"].nunique() > 1:
            raise ValueError("CSV upload must contain data for exactly one engine.")

        for col in required:
            out[col] = pd.to_numeric(out[col], errors="coerce")

        if out[required].isna().any().any():
            raise ValueError("Input contains missing or non-numeric sensor/cycle values.")

        return out.sort_values("cycle").reset_index(drop=True)

    def map_status(self, rul: float) -> str:
        """Map predicted RUL cycles to traffic-light status."""
        if rul >= self.thresholds["green_min"]:
            return "green"
        if rul >= self.thresholds["yellow_min"]:
            return "yellow"
        return "red"

    def predict(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Validate, preprocess, predict RUL, and return structured response."""
        clean_df = self.validate_dataframe(df)

        scaled_df = clean_df.copy()
        scaled_df[self.kept_cols] = self.scaler.transform(clean_df[self.kept_cols])

        if self.best_model_name == "lstm":
            X_seq, _ = build_sequence_windows(
                scaled_df, self.kept_cols, window=self.window_size, last_only=True
            )
            pred = float(self.model.predict(X_seq, verbose=0).reshape(-1)[0])
        else:
            feat_df = build_rolling_features(
                scaled_df, self.kept_cols, window=self.window_size
            )
            X_tab = extract_last_cycle_tabular(feat_df, self.tabular_cols)
            pred = float(self.model.predict(X_tab)[0])

        rul = round(max(0.0, pred), 1)
        return {
            "predicted_rul": rul,
            "status": self.map_status(rul),
            "model": self.best_model_name,
            "total_cycles": int(len(clean_df)),
        }


def parse_uploaded_csv(file_storage) -> pd.DataFrame:
    """Parse an uploaded CSV (with headers) or headerless 26-col C-MAPSS snippet."""
    df = pd.read_csv(file_storage)
    if set(ALL_COLS).issubset(df.columns) or "cycle" in df.columns:
        return df

    file_storage.stream.seek(0)
    raw = pd.read_csv(file_storage, sep=r"[,\s]+", engine="python", header=None)
    if raw.shape[1] == len(ALL_COLS):
        raw.columns = ALL_COLS
        return raw

    raise ValueError(
        "CSV must either include named headers (cycle, op_setting_*, sensor_*) "
        "or match the 26-column C-MAPSS layout."
    )
