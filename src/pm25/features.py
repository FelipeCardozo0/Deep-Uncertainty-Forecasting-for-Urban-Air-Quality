"""Feature engineering with lags, rolling stats, and calendar features."""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from pm25.config import Config, FeaturesConfig
from pm25.io import save_features
from pm25.targets import create_regression_target, split_by_time


def create_lag_features(
    df: pd.DataFrame,
    target_col: str = "PM2.5",
    lags: List[int] = [1, 2, 3, 6, 12, 24, 48, 72]
) -> pd.DataFrame:
    """Create lagged features.

    Args:
        df: Input DataFrame with datetime index.
        target_col: Column to lag.
        lags: List of lag periods (hours).

    Returns:
        DataFrame with lag features.
    """
    logging.info(f"Creating {len(lags)} lag features for {target_col}")

    features = pd.DataFrame(index=df.index)

    for lag in lags:
        features[f"{target_col}_lag{lag}"] = df[target_col].shift(lag)

    return features


def create_rolling_features(
    df: pd.DataFrame,
    target_col: str = "PM2.5",
    windows: List[int] = [3, 6, 12, 24],
    stats: List[str] = ["mean", "std"]
) -> pd.DataFrame:
    """Create rolling window features.

    Note: All rolling features are shifted by 1 to avoid leakage.

    Args:
        df: Input DataFrame with datetime index.
        target_col: Column to compute rolling stats.
        windows: List of window sizes (hours).
        stats: List of statistics to compute.

    Returns:
        DataFrame with rolling features.
    """
    logging.info(f"Creating rolling features for {target_col}")

    features = pd.DataFrame(index=df.index)

    for window in windows:
        for stat in stats:
            col_name = f"{target_col}_roll{stat}{window}"

            if stat == "mean":
                features[col_name] = df[target_col].shift(1).rolling(window).mean()
            elif stat == "std":
                features[col_name] = df[target_col].shift(1).rolling(window).std()
            elif stat == "min":
                features[col_name] = df[target_col].shift(1).rolling(window).min()
            elif stat == "max":
                features[col_name] = df[target_col].shift(1).rolling(window).max()
            else:
                raise ValueError(f"Unknown statistic: {stat}")

    return features


def create_calendar_features(
    df: pd.DataFrame,
    config: dict
) -> pd.DataFrame:
    """Create calendar-based features.

    Args:
        df: Input DataFrame with datetime index.
        config: Calendar configuration dict.

    Returns:
        DataFrame with calendar features.
    """
    logging.info("Creating calendar features")

    features = pd.DataFrame(index=df.index)

    if config.get("hour", True):
        # Hour as both numeric and cyclical
        features["hour"] = df.index.hour
        features["hour_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
        features["hour_cos"] = np.cos(2 * np.pi * df.index.hour / 24)

    if config.get("dow", True):
        # Day of week (0=Monday)
        features["dow"] = df.index.dayofweek
        features["dow_sin"] = np.sin(2 * np.pi * df.index.dayofweek / 7)
        features["dow_cos"] = np.cos(2 * np.pi * df.index.dayofweek / 7)

    if config.get("month", True):
        # Month
        features["month"] = df.index.month
        features["month_sin"] = np.sin(2 * np.pi * df.index.month / 12)
        features["month_cos"] = np.cos(2 * np.pi * df.index.month / 12)

    if config.get("holiday", True) and "is_holiday" in df.columns:
        features["is_holiday"] = df["is_holiday"]

    return features


def create_weather_features(
    df: pd.DataFrame,
    weather_cols: List[str]
) -> pd.DataFrame:
    """Extract weather features.

    Args:
        df: Input DataFrame.
        weather_cols: List of weather column names.

    Returns:
        DataFrame with weather features.
    """
    logging.info(f"Extracting {len(weather_cols)} weather features")

    features = pd.DataFrame(index=df.index)

    for col in weather_cols:
        if col in df.columns:
            features[col] = df[col]
        else:
            logging.warning(f"Weather column {col} not found in data")

    return features


def build_features(
    df: pd.DataFrame,
    cfg: FeaturesConfig,
    target_col: str = "PM2.5"
) -> Tuple[pd.DataFrame, pd.Series]:
    """Build complete feature matrix.

    Args:
        df: Input DataFrame with datetime index.
        cfg: Features configuration.
        target_col: Name of target column.

    Returns:
        Tuple of (features_df, target_series).
    """
    logging.info("Building complete feature matrix")

    all_features = []

    # Lag features
    if cfg.lags:
        lag_feats = create_lag_features(df, target_col, cfg.lags)
        all_features.append(lag_feats)

    # Rolling features
    if cfg.roll_mean:
        roll_mean_feats = create_rolling_features(
            df, target_col, cfg.roll_mean, stats=["mean"]
        )
        all_features.append(roll_mean_feats)

    if cfg.roll_std:
        roll_std_feats = create_rolling_features(
            df, target_col, cfg.roll_std, stats=["std"]
        )
        all_features.append(roll_std_feats)

    # Calendar features
    calendar_config = cfg.calendar.model_dump() if hasattr(cfg.calendar, 'model_dump') else cfg.calendar
    calendar_feats = create_calendar_features(df, calendar_config)
    all_features.append(calendar_feats)

    # Weather features
    weather_feats = create_weather_features(df, cfg.weather_cols)
    all_features.append(weather_feats)

    # Combine all features
    X = pd.concat(all_features, axis=1)

    # Create target
    y = create_regression_target(df, target_col)

    # Drop rows with any missing values (due to lags/rolling)
    initial_rows = len(X)
    valid_mask = X.notna().all(axis=1) & y.notna()
    X = X[valid_mask]
    y = y[valid_mask]

    logging.info(
        f"Feature matrix: {X.shape[0]} rows × {X.shape[1]} features "
        f"(dropped {initial_rows - X.shape[0]} rows with missing)"
    )

    return X, y


def scale_features(
    X_train: pd.DataFrame,
    X_valid: pd.DataFrame,
    X_test: pd.DataFrame,
    scaler_path: Optional[Path] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Scale features using StandardScaler fit on training data only.

    Args:
        X_train, X_valid, X_test: Feature DataFrames.
        scaler_path: Optional path to save scaler.

    Returns:
        Tuple of (scaled_train, scaled_valid, scaled_test, scaler).
    """
    logging.info("Scaling features...")

    scaler = StandardScaler()
    scaler.fit(X_train)

    X_train_scaled = pd.DataFrame(
        scaler.transform(X_train),
        index=X_train.index,
        columns=X_train.columns
    )
    X_valid_scaled = pd.DataFrame(
        scaler.transform(X_valid),
        index=X_valid.index,
        columns=X_valid.columns
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        index=X_test.index,
        columns=X_test.columns
    )

    if scaler_path:
        scaler_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, scaler_path)
        logging.info(f"Saved scaler to {scaler_path}")

    return X_train_scaled, X_valid_scaled, X_test_scaled, scaler


def build_and_save_features(
    df: pd.DataFrame,
    cfg: Config,
    output_dir: Path
) -> None:
    """Complete feature building pipeline with train/valid/test splits.

    Args:
        df: Cleaned DataFrame with datetime index.
        cfg: Configuration object.
        output_dir: Directory to save features.
    """
    logging.info("Starting feature building pipeline...")

    # Split by time
    train_df, valid_df, test_df = split_by_time(
        df,
        cfg.data.valid_start,
        cfg.data.test_start
    )

    # Build features for each split
    X_train, y_train = build_features(train_df, cfg.features)
    X_valid, y_valid = build_features(valid_df, cfg.features)
    X_test, y_test = build_features(test_df, cfg.features)

    # Scale features
    scaler_path = output_dir / "scaler.pkl"
    X_train, X_valid, X_test, scaler = scale_features(
        X_train, X_valid, X_test, scaler_path
    )

    # Save features
    save_features(
        X_train, X_valid, X_test,
        y_train, y_valid, y_test,
        output_dir
    )

    # Log feature importance-ready info
    logging.info(f"Feature columns: {list(X_train.columns)}")
    logging.info("Feature building complete!")

