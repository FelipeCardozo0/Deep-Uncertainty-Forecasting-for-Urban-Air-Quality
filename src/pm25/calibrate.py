"""Calibration for probabilistic predictions (classification and regression)."""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
from scipy.optimize import minimize
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression

from pm25.metrics import expected_calibration_error


def calibrate_classifier_isotonic(
    y_true: np.ndarray,
    y_prob: np.ndarray
) -> IsotonicRegression:
    """Calibrate classifier probabilities using Isotonic Regression.

    Args:
        y_true: True binary labels (calibration set).
        y_prob: Predicted probabilities (calibration set).

    Returns:
        Fitted IsotonicRegression calibrator.
    """
    logging.info("Calibrating classifier with Isotonic Regression...")

    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(y_prob, y_true)

    # Evaluate calibration improvement
    ece_before = expected_calibration_error(y_true, y_prob)
    y_prob_cal = calibrator.predict(y_prob)
    ece_after = expected_calibration_error(y_true, y_prob_cal)

    logging.info(f"ECE before: {ece_before:.4f}, after: {ece_after:.4f}")

    return calibrator


def calibrate_classifier_platt(
    y_true: np.ndarray,
    y_prob: np.ndarray
) -> Tuple[float, float]:
    """Calibrate classifier probabilities using Platt scaling (logistic).

    Args:
        y_true: True binary labels (calibration set).
        y_prob: Predicted probabilities (calibration set).

    Returns:
        Tuple of (a, b) parameters for Platt scaling: p_cal = sigmoid(a * p + b).
    """
    logging.info("Calibrating classifier with Platt scaling...")

    # Convert probabilities to log-odds
    eps = 1e-7
    y_prob_clipped = np.clip(y_prob, eps, 1 - eps)
    logits = np.log(y_prob_clipped / (1 - y_prob_clipped))

    # Fit logistic regression on logits
    def nll(params):
        a, b = params
        z = a * logits + b
        probs = 1 / (1 + np.exp(-z))
        probs = np.clip(probs, eps, 1 - eps)
        return -np.sum(y_true * np.log(probs) + (1 - y_true) * np.log(1 - probs))

    result = minimize(nll, x0=[1.0, 0.0], method="BFGS")
    a, b = result.x

    # Evaluate calibration improvement
    ece_before = expected_calibration_error(y_true, y_prob)
    y_prob_cal = 1 / (1 + np.exp(-(a * logits + b)))
    ece_after = expected_calibration_error(y_true, y_prob_cal)

    logging.info(f"Platt params: a={a:.4f}, b={b:.4f}")
    logging.info(f"ECE before: {ece_before:.4f}, after: {ece_after:.4f}")

    return a, b


def apply_platt_scaling(
    y_prob: np.ndarray,
    a: float,
    b: float
) -> np.ndarray:
    """Apply Platt scaling to probabilities.

    Args:
        y_prob: Predicted probabilities.
        a, b: Platt scaling parameters.

    Returns:
        Calibrated probabilities.
    """
    eps = 1e-7
    y_prob_clipped = np.clip(y_prob, eps, 1 - eps)
    logits = np.log(y_prob_clipped / (1 - y_prob_clipped))
    y_prob_cal = 1 / (1 + np.exp(-(a * logits + b)))
    return y_prob_cal


def temperature_scaling_regression(
    y_true: np.ndarray,
    y_mean: np.ndarray,
    y_std: np.ndarray
) -> float:
    """Temperature scaling for regression uncertainty (scale std deviations).

    Args:
        y_true: True values (calibration set).
        y_mean: Predicted means (calibration set).
        y_std: Predicted standard deviations (calibration set).

    Returns:
        Optimal temperature T (scale factor for std).
    """
    logging.info("Calibrating regression with temperature scaling...")

    # Find T that minimizes negative log-likelihood
    def nll(T):
        T = T[0]
        if T <= 0:
            return 1e10
        std_scaled = y_std * T
        residuals = y_true - y_mean
        nll_val = 0.5 * np.sum(
            np.log(2 * np.pi * std_scaled ** 2) + (residuals / std_scaled) ** 2
        )
        return nll_val

    result = minimize(nll, x0=[1.0], method="L-BFGS-B", bounds=[(0.01, 10.0)])
    T_opt = result.x[0]

    logging.info(f"Optimal temperature: T={T_opt:.4f}")

    return T_opt


def conformal_calibration(
    y_true: np.ndarray,
    quantile_lower: np.ndarray,
    quantile_upper: np.ndarray,
    target_coverage: float = 0.8
) -> float:
    """Conformal prediction adjustment for quantile coverage.

    Args:
        y_true: True values (calibration set).
        quantile_lower: Lower quantile predictions.
        quantile_upper: Upper quantile predictions.
        target_coverage: Desired coverage level.

    Returns:
        Adjustment factor (additive) for interval width.
    """
    logging.info(f"Conformal calibration for {target_coverage*100}% coverage...")

    # Compute residuals (conformity scores)
    residuals = np.maximum(
        quantile_lower - y_true,
        y_true - quantile_upper
    )

    # Find quantile of residuals
    n = len(residuals)
    level = np.ceil((n + 1) * (1 - target_coverage)) / n
    adjustment = np.quantile(residuals, 1 - level)

    # Check empirical coverage
    empirical_cov = np.mean(
        (y_true >= quantile_lower - adjustment) &
        (y_true <= quantile_upper + adjustment)
    )

    logging.info(f"Adjustment: {adjustment:.4f}")
    logging.info(f"Empirical coverage after adjustment: {empirical_cov:.4f}")

    return adjustment


class CalibrationManager:
    """Manager for storing and applying calibration transformations."""

    def __init__(self):
        self.classifier_method: Optional[str] = None
        self.classifier_params: Optional[Dict] = None
        self.regression_method: Optional[str] = None
        self.regression_params: Optional[Dict] = None

    def fit_classifier(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        method: str = "isotonic"
    ) -> None:
        """Fit classifier calibration.

        Args:
            y_true: True labels.
            y_prob: Predicted probabilities.
            method: 'isotonic' or 'platt'.
        """
        self.classifier_method = method

        if method == "isotonic":
            self.classifier_params = {"calibrator": calibrate_classifier_isotonic(y_true, y_prob)}
        elif method == "platt":
            a, b = calibrate_classifier_platt(y_true, y_prob)
            self.classifier_params = {"a": a, "b": b}
        else:
            raise ValueError(f"Unknown calibration method: {method}")

    def transform_classifier(self, y_prob: np.ndarray) -> np.ndarray:
        """Apply classifier calibration.

        Args:
            y_prob: Uncalibrated probabilities.

        Returns:
            Calibrated probabilities.
        """
        if self.classifier_method is None:
            logging.warning("No classifier calibration fitted, returning original")
            return y_prob

        if self.classifier_method == "isotonic":
            return self.classifier_params["calibrator"].predict(y_prob)
        elif self.classifier_method == "platt":
            return apply_platt_scaling(
                y_prob,
                self.classifier_params["a"],
                self.classifier_params["b"]
            )

    def fit_regression(
        self,
        y_true: np.ndarray,
        y_mean: np.ndarray,
        y_std: np.ndarray,
        method: str = "temp_scaling"
    ) -> None:
        """Fit regression calibration.

        Args:
            y_true: True values.
            y_mean: Predicted means.
            y_std: Predicted standard deviations.
            method: 'temp_scaling' for now.
        """
        self.regression_method = method

        if method == "temp_scaling":
            T = temperature_scaling_regression(y_true, y_mean, y_std)
            self.regression_params = {"temperature": T}
        else:
            raise ValueError(f"Unknown calibration method: {method}")

    def transform_regression(
        self,
        y_mean: np.ndarray,
        y_std: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply regression calibration.

        Args:
            y_mean: Uncalibrated means.
            y_std: Uncalibrated standard deviations.

        Returns:
            Tuple of (calibrated_mean, calibrated_std).
        """
        if self.regression_method is None:
            logging.warning("No regression calibration fitted, returning original")
            return y_mean, y_std

        if self.regression_method == "temp_scaling":
            T = self.regression_params["temperature"]
            return y_mean, y_std * T

    def save(self, path: Path) -> None:
        """Save calibration manager.

        Args:
            path: Output path.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        logging.info(f"Saved calibration manager to {path}")

    @staticmethod
    def load(path: Path) -> "CalibrationManager":
        """Load calibration manager.

        Args:
            path: Input path.

        Returns:
            Loaded calibration manager.
        """
        manager = joblib.load(path)
        logging.info(f"Loaded calibration manager from {path}")
        return manager

