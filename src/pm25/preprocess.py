"""Data preprocessing with schema validation, cleaning, and timezone handling."""

import logging
from pathlib import Path
from typing import Optional, Tuple

import holidays
import numpy as np
import pandas as pd

from pm25.config import Config, DataConfig
from pm25.io import read_multiple_csvs, save_parquet, validate_schema


def parse_timestamps(df: pd.DataFrame, tz: str = "Asia/Shanghai") -> pd.DataFrame:
    """Parse and validate timestamps from year/month/day/hour columns.

    Args:
        df: Input DataFrame with time components.
        tz: Timezone for the timestamps.

    Returns:
        DataFrame with datetime index.
    """
    logging.info("Parsing timestamps...")

    # Create datetime from components
    df["timestamp"] = pd.to_datetime(
        df[["year", "month", "day", "hour"]], errors="coerce"
    )

    # Check for parsing errors
    n_invalid = df["timestamp"].isna().sum()
    if n_invalid > 0:
        logging.warning(f"Found {n_invalid} invalid timestamps, dropping...")
        df = df.dropna(subset=["timestamp"])

    # Localize to timezone
    df["timestamp"] = df["timestamp"].dt.tz_localize(tz, ambiguous="NaT", nonexistent="NaT")

    # Drop rows with ambiguous/non-existent times
    n_ambiguous = df["timestamp"].isna().sum()
    if n_ambiguous > 0:
        logging.warning(f"Found {n_ambiguous} ambiguous timestamps, dropping...")
        df = df.dropna(subset=["timestamp"])

    # Set as index
    df = df.set_index("timestamp").sort_index()

    # Check for duplicates
    n_duplicates = df.index.duplicated().sum()
    if n_duplicates > 0:
        logging.warning(f"Found {n_duplicates} duplicate timestamps, keeping first...")
        df = df[~df.index.duplicated(keep="first")]

    # Verify monotonicity
    if not df.index.is_monotonic_increasing:
        logging.warning("Index not monotonic, sorting...")
        df = df.sort_index()

    logging.info(f"Timestamp range: {df.index.min()} to {df.index.max()}")

    return df


def encode_wind_direction(df: pd.DataFrame) -> pd.DataFrame:
    """Encode wind direction as circular sin/cos features.

    Args:
        df: DataFrame with 'wd' column.

    Returns:
        DataFrame with 'wd_sin' and 'wd_cos' columns.
    """
    logging.info("Encoding wind direction...")

    # Map cardinal directions to degrees
    wind_dir_map = {
        "N": 0,
        "NNE": 22.5,
        "NE": 45,
        "ENE": 67.5,
        "E": 90,
        "ESE": 112.5,
        "SE": 135,
        "SSE": 157.5,
        "S": 180,
        "SSW": 202.5,
        "SW": 225,
        "WSW": 247.5,
        "W": 270,
        "WNW": 292.5,
        "NW": 315,
        "NNW": 337.5,
    }

    # Handle missing/unknown values
    df["wd_degrees"] = df["wd"].map(wind_dir_map)

    # For any unmapped values, try to convert if numeric
    missing_mask = df["wd_degrees"].isna()
    if missing_mask.any():
        logging.warning(f"Found {missing_mask.sum()} unmapped wind directions")

    # Convert to radians and compute sin/cos
    df["wd_rad"] = np.deg2rad(df["wd_degrees"])
    df["wd_sin"] = np.sin(df["wd_rad"])
    df["wd_cos"] = np.cos(df["wd_rad"])

    # Fill missing with 0 (represents "calm" or unknown)
    df["wd_sin"] = df["wd_sin"].fillna(0)
    df["wd_cos"] = df["wd_cos"].fillna(0)

    # Drop intermediate columns
    df = df.drop(columns=["wd_degrees", "wd_rad"], errors="ignore")

    return df


def handle_missing_values(
    df: pd.DataFrame, target_col: str = "PM2.5", max_gap_hours: int = 3
) -> pd.DataFrame:
    """Handle missing values in the dataset.

    Strategy:
    - Drop rows with missing target (PM2.5)
    - Forward-fill exogenous variables up to max_gap_hours
    - Create missing flags for larger gaps

    Args:
        df: Input DataFrame.
        target_col: Target column (must not have missing values).
        max_gap_hours: Maximum gap to forward-fill.

    Returns:
        Cleaned DataFrame.
    """
    logging.info("Handling missing values...")

    initial_rows = len(df)

    # Log initial missing counts
    missing_counts = df.isna().sum()
    logging.info(f"Missing values per column:\n{missing_counts[missing_counts > 0]}")

    # Drop rows with missing target
    n_missing_target = df[target_col].isna().sum()
    if n_missing_target > 0:
        logging.info(f"Dropping {n_missing_target} rows with missing {target_col}")
        df = df.dropna(subset=[target_col])

    # Define exogenous columns (all numeric except target and derived features)
    exog_cols = ["PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
    exog_cols = [col for col in exog_cols if col in df.columns]

    # Forward-fill with limit
    for col in exog_cols:
        n_missing = df[col].isna().sum()
        if n_missing > 0:
            # Create missing flag
            df[f"{col}_missing"] = df[col].isna().astype(int)

            # Forward-fill
            df[col] = df[col].fillna(method="ffill", limit=max_gap_hours)

            # If still missing (gap > max_gap_hours), fill with median
            if df[col].isna().any():
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
                logging.info(
                    f"Filled remaining {col} gaps with median: {median_val:.2f}"
                )

    final_rows = len(df)
    logging.info(f"Retained {final_rows}/{initial_rows} rows ({final_rows/initial_rows*100:.1f}%)")

    return df


def detect_outliers(
    df: pd.DataFrame, col: str = "PM2.5", percentile: float = 99.9
) -> pd.Series:
    """Detect outliers using percentile-based method.

    Args:
        df: Input DataFrame.
        col: Column to check.
        percentile: Percentile threshold.

    Returns:
        Boolean Series indicating outliers.
    """
    threshold = df[col].quantile(percentile / 100)
    outliers = df[col] > threshold

    n_outliers = outliers.sum()
    if n_outliers > 0:
        logging.info(
            f"Detected {n_outliers} outliers in {col} (>{threshold:.1f} at {percentile}p)"
        )

    return outliers


def add_holiday_features(df: pd.DataFrame, country: str = "CN") -> pd.DataFrame:
    """Add holiday indicator features.

    Args:
        df: DataFrame with datetime index.
        country: Country code for holidays.

    Returns:
        DataFrame with holiday features.
    """
    logging.info(f"Adding holiday features for {country}...")

    # Get holidays for the date range
    years = range(df.index.year.min(), df.index.year.max() + 1)
    holiday_list = holidays.country_holidays(country, years=years)

    # Create holiday indicator
    df["is_holiday"] = df.index.date.map(lambda x: x in holiday_list).astype(int)

    n_holidays = df["is_holiday"].sum()
    logging.info(f"Marked {n_holidays} holiday hours")

    return df


def filter_stations(
    df: pd.DataFrame, station_filter: Optional[list] = None
) -> pd.DataFrame:
    """Filter data by station names.

    Args:
        df: Input DataFrame.
        station_filter: List of station names to keep, or None for all.

    Returns:
        Filtered DataFrame.
    """
    if station_filter is None:
        return df

    logging.info(f"Filtering stations: {station_filter}")
    df = df[df["station"].isin(station_filter)]
    logging.info(f"Retained {len(df)} rows after station filtering")

    return df


def preprocess_pipeline(
    input_dir: Path,
    output_path: Path,
    config: DataConfig,
) -> pd.DataFrame:
    """Complete preprocessing pipeline.

    Args:
        input_dir: Directory with raw CSV files.
        output_path: Path to save cleaned parquet file.
        config: Data configuration.

    Returns:
        Cleaned DataFrame.
    """
    logging.info("Starting preprocessing pipeline...")

    # Read all CSV files
    df = read_multiple_csvs(input_dir, pattern="*.csv", validate=True, concat=True)

    # Validate schema
    validate_schema(df, strict=False)

    # Parse timestamps
    df = parse_timestamps(df, tz=config.tz)

    # Filter stations if specified
    df = filter_stations(df, config.station_filter)

    # Encode wind direction
    df = encode_wind_direction(df)

    # Handle missing values
    df = handle_missing_values(df, target_col="PM2.5", max_gap_hours=3)

    # Add holiday features
    df = add_holiday_features(df, country="CN")

    # Flag outliers (but don't remove them)
    df["is_outlier"] = detect_outliers(df, col="PM2.5", percentile=99.9)

    # Save cleaned data
    save_parquet(df, output_path)

    logging.info("Preprocessing complete!")
    return df

