"""Tests for feature engineering."""

import numpy as np
import pandas as pd
import pytest

from pm25.features import create_lag_features, create_rolling_features


def test_lag_features_no_leakage():
    """Test that lag features don't leak future information."""
    df = pd.DataFrame({
        "PM2.5": [10, 20, 30, 40, 50]
    }, index=pd.date_range("2013-01-01", periods=5, freq="H"))

    lags = [1, 2]
    lag_feats = create_lag_features(df, "PM2.5", lags)

    # Lag 1 at time t should be value at t-1
    assert lag_feats.iloc[1]["PM2.5_lag1"] == 10
    assert lag_feats.iloc[2]["PM2.5_lag1"] == 20

    # Lag 2 at time t should be value at t-2
    assert lag_feats.iloc[2]["PM2.5_lag2"] == 10
    assert lag_feats.iloc[3]["PM2.5_lag2"] == 20


def test_rolling_features_no_leakage():
    """Test that rolling features are shifted to avoid leakage."""
    df = pd.DataFrame({
        "PM2.5": [10, 20, 30, 40, 50]
    }, index=pd.date_range("2013-01-01", periods=5, freq="H"))

    windows = [2]
    roll_feats = create_rolling_features(df, "PM2.5", windows, stats=["mean"])

    # Rolling mean with window=2 at time t should use t-1 and t-2
    # Due to shift(1), at index 2, should be mean of [10, 20] = 15
    assert roll_feats.iloc[2]["PM2.5_rollmean2"] == 15.0


def test_circular_encoding():
    """Test wind direction circular encoding."""
    from pm25.preprocess import encode_wind_direction

    df = pd.DataFrame({
        "wd": ["N", "E", "S", "W"]
    })

    df_encoded = encode_wind_direction(df)

    # North should have sin=0, cos=1
    assert np.isclose(df_encoded.iloc[0]["wd_sin"], 0.0, atol=1e-6)
    assert np.isclose(df_encoded.iloc[0]["wd_cos"], 1.0, atol=1e-6)

    # East should have sin=1, cos=0
    assert np.isclose(df_encoded.iloc[1]["wd_sin"], 1.0, atol=1e-6)
    assert np.isclose(df_encoded.iloc[1]["wd_cos"], 0.0, atol=1e-6)

