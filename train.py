import json
from pathlib import Path

import pyparsing as pp

# Compatibility shim for httplib2 when pyparsing < 3.1 is installed
if not hasattr(pp, "DelimitedList"):
    pp.DelimitedList = pp.delimitedList

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

from src.data import (
    RAW_FEATURE_COLS,
    RUL_CAP,
    add_capped_rul,
    find_constant_columns,
    fit_and_scale,
    load_cmapss_file,
    load_test_targets,
    split_by_engine,
)
from src.features import (
    WINDOW_SIZE,
    build_rolling_features,
    build_sequence_windows,
    extract_last_cycle_tabular,
    get_tabular_feature_names,
)
from src.metrics import evaluate_predictions

DATA_DIR = Path("data/raw")
ARTIFACTS_DIR = Path("artifacts")
REPORTS_DIR = Path("reports")


def build_and_train_lstm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 25,
    batch_size: int = 128,
) -> tf.keras.Model:
    """Build and train a two-layer Keras LSTM regressor with early stopping."""
    tf.keras.utils.set_random_seed(42)

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(X_train.shape[1], X_train.shape[2])),
            tf.keras.layers.LSTM(64, return_sequences=True),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.LSTM(32),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(1),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
    )

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )

    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=1,
    )
    return model


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1/5 Loading NASA C-MAPSS FD001 dataset...")
    raw_train_full = load_cmapss_file(DATA_DIR / "train_FD001.txt")
    raw_test = load_cmapss_file(DATA_DIR / "test_FD001.txt")
    y_test = load_test_targets(DATA_DIR / "RUL_FD001.txt", cap=RUL_CAP)

    print("2/5 Labeling, dropping constant sensors, and scaling (train-only fit)...")
    labeled_train = add_capped_rul(raw_train_full, cap=RUL_CAP)
    train_df, val_df = split_by_engine(labeled_train, val_size=0.2, random_state=42)

    dropped_cols = find_constant_columns(train_df, RAW_FEATURE_COLS)
    kept_cols = [c for c in RAW_FEATURE_COLS if c not in dropped_cols]
    print(f"    Dropped {len(dropped_cols)} constant columns: {dropped_cols}")

    train_scaled, val_scaled, test_scaled, scaler = fit_and_scale(
        train_df, val_df, raw_test, kept_cols
    )
    joblib.dump(scaler, ARTIFACTS_DIR / "scaler.joblib")

    print("3/5 Building rolling features and 30-cycle windows...")
    tabular_cols = get_tabular_feature_names(kept_cols)
    train_feat = build_rolling_features(train_scaled, kept_cols, window=WINDOW_SIZE)
    test_feat = build_rolling_features(test_scaled, kept_cols, window=WINDOW_SIZE)

    X_train_tab = train_feat[tabular_cols].to_numpy(dtype=np.float32)
    y_train_tab = train_feat["RUL"].to_numpy(dtype=np.float32)
    X_test_tab = extract_last_cycle_tabular(test_feat, tabular_cols)

    X_train_seq, y_train_seq = build_sequence_windows(train_scaled, kept_cols, WINDOW_SIZE)
    X_val_seq, y_val_seq = build_sequence_windows(val_scaled, kept_cols, WINDOW_SIZE)
    X_test_seq, _ = build_sequence_windows(
        test_scaled, kept_cols, WINDOW_SIZE, last_only=True
    )

    print("4/5 Training models...")
    results = []

    models_tabular = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=150, max_depth=14, n_jobs=-1, random_state=42
        ),
        "xgboost": XGBRegressor(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
        ),
    }

    for name, model in models_tabular.items():
        print(f"  Training {name}...")
        model.fit(X_train_tab, y_train_tab)
        joblib.dump(model, ARTIFACTS_DIR / f"{name}.joblib")
        preds = model.predict(X_test_tab)
        scores = evaluate_predictions(y_test, preds)
        results.append({"model": name, **scores})

    print("  Training lstm...")
    lstm_model = build_and_train_lstm(X_train_seq, y_train_seq, X_val_seq, y_val_seq)
    lstm_model.save(ARTIFACTS_DIR / "lstm.keras")
    lstm_preds = lstm_model.predict(X_test_seq, verbose=0).reshape(-1)
    results.append({"model": "lstm", **evaluate_predictions(y_test, lstm_preds)})

    print("5/5 Saving metrics.csv and config.json...")
    metrics_df = pd.DataFrame(results).sort_values("rmse").reset_index(drop=True)
    metrics_df.to_csv(REPORTS_DIR / "metrics.csv", index=False)
    print("\nTest Set Evaluation:")
    print(metrics_df.to_string(index=False))

    best_model = str(metrics_df.iloc[0]["model"])
    config = {
        "rul_cap": RUL_CAP,
        "window_size": WINDOW_SIZE,
        "dropped_columns": dropped_cols,
        "kept_columns": kept_cols,
        "tabular_feature_columns": tabular_cols,
        "best_model": best_model,
        "status_thresholds": {"green_min": 50, "yellow_min": 20},
    }
    with open(ARTIFACTS_DIR / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print(f"\nBest model selected: {best_model}")


if __name__ == "__main__":
    main()
