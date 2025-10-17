"""Tests for schema validation."""

import numpy as np
import pandas as pd
import pytest

from pm25.io import validate_schema


def test_valid_schema():
    """Test that valid schema passes validation."""
    df = pd.DataFrame({
        "year": [2013, 2013],
        "month": [1, 1],
        "day": [1, 1],
        "hour": [0, 1],
        "PM2.5": [50.0, 55.0],
        "PM10": [60.0, 65.0],
        "SO2": [10.0, 12.0],
        "NO2": [30.0, 35.0],
        "CO": [1.5, 1.6],
        "O3": [20.0, 22.0],
        "TEMP": [0.0, 1.0],
        "PRES": [1020.0, 1021.0],
        "DEWP": [-10.0, -9.0],
        "RAIN": [0.0, 0.0],
        "wd": ["N", "NE"],
        "WSPM": [2.0, 2.5],
        "station": ["Station1", "Station1"],
    })

    # Should not raise
    validate_schema(df, strict=False)


def test_missing_columns():
    """Test that missing columns are detected."""
    df = pd.DataFrame({
        "year": [2013],
        "month": [1],
        "day": [1],
        "hour": [0],
        "PM2.5": [50.0],
    })

    # Should warn but not raise when strict=False
    validate_schema(df, strict=False)

    # Should raise when strict=True
    with pytest.raises(ValueError):
        validate_schema(df, strict=True)


def test_monotonic_timestamps():
    """Test timestamp monotonicity after parsing."""
    from pm25.preprocess import parse_timestamps

    df = pd.DataFrame({
        "year": [2013, 2013, 2013],
        "month": [1, 1, 1],
        "day": [1, 1, 2],
        "hour": [0, 1, 0],
    })

    df_parsed = parse_timestamps(df, tz="Asia/Shanghai")

    assert df_parsed.index.is_monotonic_increasing

