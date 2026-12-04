from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

INDEX_COLS = ["unit_id", "cycle"]
SETTING_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
ALL_COLS = INDEX_COLS + SETTING_COLS + SENSOR_COLS
RAW_FEATURE_COLS = SETTING_COLS + SENSOR_COLS

RUL_CAP = 125


def load_cmapss_file(path: Path) -> pd.DataFrame:
    """Load a raw C-MAPSS space-delimited text file."""
    return pd.read_csv(path, sep=r"\s+", header=None, names=ALL_COLS)


def add_capped_rul(df: pd.DataFrame, cap: int = RUL_CAP) -> pd.DataFrame:
    """Compute piecewise-linear RUL capped at `cap` cycles per engine."""
    out = df.copy()
    max_cycles = out.groupby("unit_id")["cycle"].transform("max")
    out["RUL"] = (max_cycles - out["cycle"]).clip(upper=cap)
    return out


def split_by_engine(
    df: pd.DataFrame, val_size: float = 0.2, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split DataFrame into train and validation sets without splitting engines."""
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=val_size, random_state=random_state
    )
    train_idx, val_idx = next(splitter.split(df, groups=df["unit_id"]))
    return (
        df.iloc[train_idx].reset_index(drop=True),
        df.iloc[val_idx].reset_index(drop=True),
    )


def find_constant_columns(
    train_df: pd.DataFrame, candidate_cols: List[str], tol: float = 1e-6
) -> List[str]:
    """Identify near-constant columns using training data only."""
    stds = train_df[candidate_cols].std()
    return stds[stds < tol].index.tolist()


def fit_and_scale(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Fit StandardScaler on train_df only, then transform train, val, and test."""
    scaler = StandardScaler()
    scaler.fit(train_df[feature_cols])

    train_scaled = train_df.copy()
    val_scaled = val_df.copy()
    test_scaled = test_df.copy()

    train_scaled[feature_cols] = scaler.transform(train_df[feature_cols])
    val_scaled[feature_cols] = scaler.transform(val_df[feature_cols])
    test_scaled[feature_cols] = scaler.transform(test_df[feature_cols])

    return train_scaled, val_scaled, test_scaled, scaler


def load_test_targets(rul_path: Path, cap: int = RUL_CAP) -> np.ndarray:
    """Load true RUL values for the last cycle of each test engine."""
    y_test = pd.read_csv(rul_path, sep=r"\s+", header=None)[0].to_numpy(dtype=np.float32)
    return np.clip(y_test, 0, cap)
