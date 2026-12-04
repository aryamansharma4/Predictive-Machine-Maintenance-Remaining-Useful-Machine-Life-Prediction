from typing import List, Tuple

import numpy as np
import pandas as pd

WINDOW_SIZE = 30


def get_tabular_feature_names(feature_cols: List[str]) -> List[str]:
    """Return ordered column names produced by build_rolling_features."""
    cols = list(feature_cols)
    cols += [f"{c}_rmean{WINDOW_SIZE}" for c in feature_cols]
    cols += [f"{c}_rstd{WINDOW_SIZE}" for c in feature_cols]
    return cols


def build_rolling_features(
    df: pd.DataFrame, feature_cols: List[str], window: int = WINDOW_SIZE
) -> pd.DataFrame:
    """Add per-engine rolling mean and std features over `window` cycles."""
    ordered = df.sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    grouped = ordered.groupby("unit_id")[feature_cols]

    rmean = grouped.transform(lambda s: s.rolling(window, min_periods=1).mean())
    rmean.columns = [f"{c}_rmean{window}" for c in feature_cols]

    rstd = grouped.transform(lambda s: s.rolling(window, min_periods=1).std()).fillna(0.0)
    rstd.columns = [f"{c}_rstd{window}" for c in feature_cols]

    return pd.concat([ordered, rmean, rstd], axis=1)


def extract_last_cycle_tabular(
    featured_df: pd.DataFrame, tabular_cols: List[str]
) -> np.ndarray:
    """Take the final cycle row per engine for test/inference prediction."""
    last_rows = (
        featured_df.sort_values(["unit_id", "cycle"])
        .groupby("unit_id")
        .tail(1)
        .sort_values("unit_id")
    )
    return last_rows[tabular_cols].to_numpy(dtype=np.float32)


def build_sequence_windows(
    df: pd.DataFrame,
    feature_cols: List[str],
    window: int = WINDOW_SIZE,
    last_only: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build 3D sequence arrays of shape (N, window, n_features) and targets (N,).
    If `last_only=True`, returns one window per engine (its last `window` cycles).
    """
    sequences = []
    targets = []
    has_rul = "RUL" in df.columns

    for _, group in df.sort_values(["unit_id", "cycle"]).groupby("unit_id"):
        vals = group[feature_cols].to_numpy(dtype=np.float32)
        rul_vals = group["RUL"].to_numpy(dtype=np.float32) if has_rul else None

        if len(vals) < window:
            pad_count = window - len(vals)
            pad_block = np.repeat(vals[:1], pad_count, axis=0)
            padded = np.vstack([pad_block, vals])
            sequences.append(padded)
            if has_rul:
                targets.append(rul_vals[-1])
            continue

        if last_only:
            sequences.append(vals[-window:])
            if has_rul:
                targets.append(rul_vals[-1])
        else:
            for end in range(window, len(vals) + 1):
                sequences.append(vals[end - window : end])
                if has_rul:
                    targets.append(rul_vals[end - 1])

    X = np.asarray(sequences, dtype=np.float32)
    y = (
        np.asarray(targets, dtype=np.float32)
        if has_rul
        else np.empty(0, dtype=np.float32)
    )
    return X, y
