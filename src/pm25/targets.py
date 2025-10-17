"""Target variable engineering for regression and classification."""

import logging
from typing import Tuple

import numpy as np
import pandas as pd


def create_regression_target(df: pd.DataFrame, target_col: str = "PM2.5") -> pd.Series:
    """Create regression target (raw PM2.5 values).

    Args:
        df: Input DataFrame.
        target_col: Name of target column.

    Returns:
        Target Series for regression.
    """
    logging.info(f"Creating regression target from {target_col}")

    y = df[target_col].copy()

    # Basic statistics
    logging.info(f"Target statistics: mean={y.mean():.2f}, std={y.std():.2f}, "
                 f"min={y.min():.2f}, max={y.max():.2f}")

    return y


def create_exceedance_target(
    df: pd.DataFrame,
    target_col: str = "PM2.5",
    threshold: float = 35.0
) -> pd.Series:
    """Create binary exceedance target for classification.

    Args:
        df: Input DataFrame.
        target_col: Name of target column.
        threshold: Exceedance threshold in μg/m³.

    Returns:
        Binary target Series (1 = exceeds, 0 = does not exceed).
    """
    logging.info(f"Creating exceedance target with threshold={threshold} μg/m³")

    z = (df[target_col] >= threshold).astype(int)

    # Class balance
    n_exceed = z.sum()
    n_total = len(z)
    pct_exceed = n_exceed / n_total * 100

    logging.info(f"Exceedance rate: {n_exceed}/{n_total} ({pct_exceed:.1f}%)")

    return z


def create_multi_horizon_targets(
    df: pd.DataFrame,
    target_col: str = "PM2.5",
    horizons: int = 24
) -> pd.DataFrame:
    """Create multi-horizon targets for forecasting.

    Args:
        df: Input DataFrame with datetime index.
        target_col: Name of target column.
        horizons: Number of hours ahead to forecast.

    Returns:
        DataFrame with horizon targets (h1, h2, ..., h{horizons}).
    """
    logging.info(f"Creating {horizons}-horizon targets")

    targets = pd.DataFrame(index=df.index)

    for h in range(1, horizons + 1):
        targets[f"h{h}"] = df[target_col].shift(-h)

    # Log how many complete rows we have
    n_complete = targets.notna().all(axis=1).sum()
    logging.info(f"Complete multi-horizon targets: {n_complete}/{len(targets)} rows")

    return targets


def split_by_time(
    df: pd.DataFrame,
    valid_start: str,
    test_start: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split data by time into train/valid/test.

    Args:
        df: Input DataFrame with datetime index.
        valid_start: Start of validation period (ISO format).
        test_start: Start of test period (ISO format).

    Returns:
        Tuple of (train_df, valid_df, test_df).
    """
    logging.info(f"Splitting data: train < {valid_start}, valid < {test_start}, test >= {test_start}")

    valid_start_dt = pd.to_datetime(valid_start).tz_localize(df.index.tz)
    test_start_dt = pd.to_datetime(test_start).tz_localize(df.index.tz)

    train_df = df[df.index < valid_start_dt]
    valid_df = df[(df.index >= valid_start_dt) & (df.index < test_start_dt)]
    test_df = df[df.index >= test_start_dt]

    logging.info(f"Split sizes: train={len(train_df)}, valid={len(valid_df)}, test={len(test_df)}")

    if len(train_df) == 0:
        raise ValueError("Training set is empty!")
    if len(valid_df) == 0:
        raise ValueError("Validation set is empty!")
    if len(test_df) == 0:
        raise ValueError("Test set is empty!")

    return train_df, valid_df, test_df

