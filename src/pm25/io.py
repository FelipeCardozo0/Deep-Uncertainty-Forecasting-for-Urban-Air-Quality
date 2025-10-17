"""I/O operations with schema validation."""

import logging
from pathlib import Path
from typing import List, Optional

import pandas as pd

# Required columns and their expected types
REQUIRED_COLUMNS = {
    "year": "int",
    "month": "int",
    "day": "int",
    "hour": "int",
    "PM2.5": "float",
    "PM10": "float",
    "SO2": "float",
    "NO2": "float",
    "CO": "float",
    "O3": "float",
    "TEMP": "float",
    "PRES": "float",
    "DEWP": "float",
    "RAIN": "float",
    "wd": "object",
    "WSPM": "float",
    "station": "object",
}


def validate_schema(df: pd.DataFrame, strict: bool = True) -> None:
    """Validate dataframe schema against required columns.

    Args:
        df: DataFrame to validate.
        strict: If True, raise error on missing columns. If False, warn only.

    Raises:
        ValueError: If required columns are missing (when strict=True).
    """
    missing_cols = set(REQUIRED_COLUMNS.keys()) - set(df.columns)

    if missing_cols:
        msg = f"Missing required columns: {missing_cols}"
        if strict:
            raise ValueError(msg)
        else:
            logging.warning(msg)

    # Check data types for present columns
    for col, expected_type in REQUIRED_COLUMNS.items():
        if col in df.columns:
            actual_type = df[col].dtype
            if expected_type == "int" and not pd.api.types.is_integer_dtype(actual_type):
                if actual_type != "float":  # Allow float for potential NaN values
                    logging.warning(
                        f"Column {col} expected type {expected_type}, got {actual_type}"
                    )
            elif expected_type == "float" and not pd.api.types.is_numeric_dtype(actual_type):
                logging.warning(
                    f"Column {col} expected type {expected_type}, got {actual_type}"
                )
            elif expected_type == "object" and actual_type != "object":
                logging.warning(
                    f"Column {col} expected type {expected_type}, got {actual_type}"
                )


def read_raw_csv(path: Path, validate: bool = True) -> pd.DataFrame:
    """Read raw CSV file with optional validation.

    Args:
        path: Path to CSV file.
        validate: Whether to validate schema.

    Returns:
        DataFrame with raw data.
    """
    logging.info(f"Reading raw CSV from {path}")
    df = pd.read_csv(path)

    if validate:
        validate_schema(df, strict=False)

    logging.info(f"Loaded {len(df)} rows, {len(df.columns)} columns")
    return df


def read_multiple_csvs(
    directory: Path,
    pattern: str = "*.csv",
    validate: bool = True,
    concat: bool = True,
) -> pd.DataFrame | List[pd.DataFrame]:
    """Read multiple CSV files from a directory.

    Args:
        directory: Directory containing CSV files.
        pattern: Glob pattern for file matching.
        validate: Whether to validate schema.
        concat: Whether to concatenate all files.

    Returns:
        Single concatenated DataFrame or list of DataFrames.
    """
    csv_files = sorted(directory.glob(pattern))

    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {directory} matching {pattern}")

    logging.info(f"Found {len(csv_files)} CSV files")

    dfs = []
    for csv_file in csv_files:
        df = read_raw_csv(csv_file, validate=validate)
        dfs.append(df)

    if concat:
        logging.info("Concatenating all dataframes")
        combined = pd.concat(dfs, ignore_index=True)
        logging.info(f"Combined dataset: {len(combined)} rows")
        return combined
    else:
        return dfs


def save_parquet(df: pd.DataFrame, path: Path, **kwargs) -> None:
    """Save DataFrame to Parquet format.

    Args:
        path: Output path.
        df: DataFrame to save.
        **kwargs: Additional arguments for to_parquet.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, **kwargs)
    logging.info(f"Saved {len(df)} rows to {path}")


def read_parquet(path: Path, **kwargs) -> pd.DataFrame:
    """Read DataFrame from Parquet format.

    Args:
        path: Input path.
        **kwargs: Additional arguments for read_parquet.

    Returns:
        DataFrame.
    """
    logging.info(f"Reading parquet from {path}")
    df = pd.read_parquet(path, **kwargs)
    logging.info(f"Loaded {len(df)} rows, {len(df.columns)} columns")
    return df


def save_features(
    X_train: pd.DataFrame,
    X_valid: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_valid: pd.Series,
    y_test: pd.Series,
    output_dir: Path,
) -> None:
    """Save feature matrices and targets.

    Args:
        X_train, X_valid, X_test: Feature DataFrames.
        y_train, y_valid, y_test: Target Series.
        output_dir: Output directory.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save features
    save_parquet(X_train, output_dir / "X_train.parquet")
    save_parquet(X_valid, output_dir / "X_valid.parquet")
    save_parquet(X_test, output_dir / "X_test.parquet")

    # Save targets as parquet (convert Series to DataFrame)
    pd.DataFrame({"target": y_train}).to_parquet(
        output_dir / "y_train.parquet", index=False
    )
    pd.DataFrame({"target": y_valid}).to_parquet(
        output_dir / "y_valid.parquet", index=False
    )
    pd.DataFrame({"target": y_test}).to_parquet(output_dir / "y_test.parquet", index=False)

    logging.info(f"Saved all feature matrices to {output_dir}")


def load_features(
    input_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Load feature matrices and targets.

    Args:
        input_dir: Input directory.

    Returns:
        Tuple of (X_train, X_valid, X_test, y_train, y_valid, y_test).
    """
    X_train = read_parquet(input_dir / "X_train.parquet")
    X_valid = read_parquet(input_dir / "X_valid.parquet")
    X_test = read_parquet(input_dir / "X_test.parquet")

    y_train = pd.read_parquet(input_dir / "y_train.parquet")["target"]
    y_valid = pd.read_parquet(input_dir / "y_valid.parquet")["target"]
    y_test = pd.read_parquet(input_dir / "y_test.parquet")["target"]

    logging.info(
        f"Loaded features: train={len(X_train)}, valid={len(X_valid)}, test={len(X_test)}"
    )

    return X_train, X_valid, X_test, y_train, y_valid, y_test

