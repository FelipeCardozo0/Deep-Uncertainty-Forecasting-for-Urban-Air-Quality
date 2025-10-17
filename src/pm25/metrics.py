"""Comprehensive metrics for regression and classification with uncertainty."""

import logging
from typing import Dict, Optional

import numpy as np
from properscoring import crps_ensemble, crps_gaussian
from scipy import stats
from sklearn.metrics import (
    auc,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
    roc_curve,
)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error.

    Args:
        y_true: True values.
        y_pred: Predicted values.

    Returns:
        RMSE value.
    """
    return np.sqrt(mean_squared_error(y_true, y_pred))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error.

    Args:
        y_true: True values.
        y_pred: Predicted values.

    Returns:
        MAE value.
    """
    return mean_absolute_error(y_true, y_pred)


def mape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-6) -> float:
    """Mean Absolute Percentage Error.

    Args:
        y_true: True values.
        y_pred: Predicted values.
        epsilon: Small value to avoid division by zero.

    Returns:
        MAPE value as percentage.
    """
    return np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))) * 100


def pinball_loss(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    quantile: float
) -> float:
    """Pinball loss for quantile regression.

    Args:
        y_true: True values.
        y_pred: Predicted quantile.
        quantile: Quantile level (0 < quantile < 1).

    Returns:
        Pinball loss.
    """
    residual = y_true - y_pred
    return np.mean(np.maximum(quantile * residual, (quantile - 1) * residual))


def coverage(
    y_true: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray
) -> float:
    """Empirical coverage of prediction intervals.

    Args:
        y_true: True values.
        y_lower: Lower bound of prediction interval.
        y_upper: Upper bound of prediction interval.

    Returns:
        Coverage as fraction (0-1).
    """
    in_interval = (y_true >= y_lower) & (y_true <= y_upper)
    return np.mean(in_interval)


def interval_sharpness(y_lower: np.ndarray, y_upper: np.ndarray) -> float:
    """Mean width of prediction intervals.

    Args:
        y_lower: Lower bound of prediction interval.
        y_upper: Upper bound of prediction interval.

    Returns:
        Mean interval width.
    """
    return np.mean(y_upper - y_lower)


def crps_normal(
    y_true: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray
) -> float:
    """Continuous Ranked Probability Score for Gaussian predictive distributions.

    Args:
        y_true: True values.
        mu: Predicted means.
        sigma: Predicted standard deviations.

    Returns:
        Mean CRPS.
    """
    scores = crps_gaussian(y_true, mu, sigma)
    return np.mean(scores)


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10
) -> float:
    """Expected Calibration Error for probabilistic classifier.

    Args:
        y_true: True binary labels.
        y_prob: Predicted probabilities.
        n_bins: Number of bins for calibration.

    Returns:
        ECE value.
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Find predictions in this bin
        in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
        prop_in_bin = np.mean(in_bin)

        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(y_true[in_bin])
            avg_confidence_in_bin = np.mean(y_prob[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return ece


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_std: Optional[np.ndarray] = None,
    quantiles: Optional[Dict[float, np.ndarray]] = None
) -> Dict[str, float]:
    """Compute comprehensive regression metrics.

    Args:
        y_true: True values.
        y_pred: Point predictions (mean/median).
        y_std: Optional standard deviation predictions.
        quantiles: Optional dict mapping quantile levels to predictions.

    Returns:
        Dictionary of metrics.
    """
    metrics = {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "mape": mape(y_true, y_pred),
    }

    # Quantile-based metrics
    if quantiles:
        for tau, q_pred in quantiles.items():
            metrics[f"pinball_q{int(tau*100)}"] = pinball_loss(y_true, q_pred, tau)

        # Coverage and sharpness for prediction intervals
        if 0.1 in quantiles and 0.9 in quantiles:
            metrics["coverage_80"] = coverage(y_true, quantiles[0.1], quantiles[0.9])
            metrics["sharpness_80"] = interval_sharpness(quantiles[0.1], quantiles[0.9])

        if 0.025 in quantiles and 0.975 in quantiles:
            metrics["coverage_95"] = coverage(y_true, quantiles[0.025], quantiles[0.975])
            metrics["sharpness_95"] = interval_sharpness(quantiles[0.025], quantiles[0.975])

    # CRPS for Gaussian predictions
    if y_std is not None:
        metrics["crps"] = crps_normal(y_true, y_pred, y_std)

    return metrics


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, float]:
    """Compute comprehensive classification metrics.

    Args:
        y_true: True binary labels.
        y_prob: Predicted probabilities.
        threshold: Decision threshold for binary predictions.

    Returns:
        Dictionary of metrics.
    """
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "auroc": roc_auc_score(y_true, y_prob),
        "brier": brier_score_loss(y_true, y_prob),
        "logloss": log_loss(y_true, y_prob),
        "ece": expected_calibration_error(y_true, y_prob),
    }

    # Accuracy, precision, recall at threshold
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    tn = np.sum((y_pred == 0) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))

    metrics["accuracy"] = (tp + tn) / (tp + tn + fp + fn)
    metrics["precision"] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    metrics["recall"] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    metrics["f1"] = (
        2 * metrics["precision"] * metrics["recall"] /
        (metrics["precision"] + metrics["recall"])
        if (metrics["precision"] + metrics["recall"]) > 0 else 0.0
    )

    return metrics


def compute_reliability_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute reliability (calibration) curve.

    Args:
        y_true: True binary labels.
        y_prob: Predicted probabilities.
        n_bins: Number of bins.

    Returns:
        Tuple of (bin_centers, empirical_probs, counts).
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    bin_centers = (bin_lowers + bin_uppers) / 2

    empirical_probs = np.zeros(n_bins)
    counts = np.zeros(n_bins)

    for i, (bin_lower, bin_upper) in enumerate(zip(bin_lowers, bin_uppers)):
        in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
        counts[i] = np.sum(in_bin)

        if counts[i] > 0:
            empirical_probs[i] = np.mean(y_true[in_bin])
        else:
            empirical_probs[i] = np.nan

    return bin_centers, empirical_probs, counts


def log_metrics(metrics: Dict[str, float], prefix: str = "") -> None:
    """Log metrics in a formatted way.

    Args:
        metrics: Dictionary of metric name -> value.
        prefix: Optional prefix for logging.
    """
    if prefix:
        logging.info(f"{prefix} Metrics:")
    else:
        logging.info("Metrics:")

    for name, value in metrics.items():
        if isinstance(value, float):
            logging.info(f"  {name}: {value:.4f}")
        else:
            logging.info(f"  {name}: {value}")

