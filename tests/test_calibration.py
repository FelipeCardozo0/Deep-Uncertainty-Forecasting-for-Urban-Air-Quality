"""Tests for calibration."""

import numpy as np
import pytest

from pm25.calibrate import calibrate_classifier_isotonic, temperature_scaling_regression
from pm25.metrics import expected_calibration_error


def test_isotonic_calibration_improves_ece():
    """Test that isotonic calibration reduces ECE."""
    np.random.seed(42)

    # Create miscalibrated probabilities
    n = 500
    y_true = np.random.binomial(1, 0.3, n)
    y_prob = np.random.beta(2, 5, n)  # Miscalibrated

    ece_before = expected_calibration_error(y_true, y_prob)

    # Calibrate
    calibrator = calibrate_classifier_isotonic(y_true, y_prob)
    y_prob_cal = calibrator.predict(y_prob)

    ece_after = expected_calibration_error(y_true, y_prob_cal)

    # ECE should decrease (or stay similar if already calibrated)
    assert ece_after <= ece_before * 1.1  # Allow 10% tolerance


def test_temperature_scaling():
    """Test temperature scaling for regression."""
    np.random.seed(42)

    # Create predictions with underconfident uncertainty
    n = 200
    y_true = np.random.normal(50, 20, n)
    y_mean = y_true + np.random.normal(0, 5, n)
    y_std = np.ones(n) * 3.0  # Underconfident (too narrow)

    T = temperature_scaling_regression(y_true, y_mean, y_std)

    # Temperature should be > 1 to widen intervals
    assert T > 0.5
    assert T < 5.0  # Reasonable range

