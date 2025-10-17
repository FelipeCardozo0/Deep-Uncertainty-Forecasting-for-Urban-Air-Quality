"""Logistic Regression for PM2.5 exceedance classification."""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import optuna
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

from pm25.config import LRConfig
from pm25.metrics import compute_classification_metrics
from pm25.targets import create_exceedance_target


def train_logistic_regression(
    X_train: np.ndarray,
    z_train: np.ndarray,
    cfg: LRConfig,
    calibrate: bool = False,
    X_calib: Optional[np.ndarray] = None,
    z_calib: Optional[np.ndarray] = None,
) -> LogisticRegression | CalibratedClassifierCV:
    """Train Logistic Regression classifier for exceedance prediction.

    Args:
        X_train: Training features.
        z_train: Training binary labels.
        cfg: LR configuration.
        calibrate: Whether to apply calibration.
        X_calib: Calibration features (if calibrate=True).
        z_calib: Calibration labels (if calibrate=True).

    Returns:
        Trained (and optionally calibrated) classifier.
    """
    logging.info("Training Logistic Regression classifier...")

    # Base model
    lr = LogisticRegression(
        penalty=cfg.penalty,
        C=cfg.C,
        class_weight=cfg.class_weight,
        solver="lbfgs",
        max_iter=1000,
        random_state=42,
    )

    lr.fit(X_train, z_train)

    # Log coefficients info
    n_features = X_train.shape[1]
    logging.info(f"Trained LR with {n_features} features")
    logging.info(f"Intercept: {lr.intercept_[0]:.4f}")

    if calibrate and X_calib is not None and z_calib is not None:
        logging.info("Applying calibration...")
        calibrated = CalibratedClassifierCV(
            lr,
            method="isotonic",
            cv="prefit"
        )
        calibrated.fit(X_calib, z_calib)
        return calibrated
    else:
        return lr


def predict_proba_lr(
    model: LogisticRegression | CalibratedClassifierCV,
    X: np.ndarray
) -> np.ndarray:
    """Predict class probabilities.

    Args:
        model: Trained LR model.
        X: Features.

    Returns:
        Predicted probabilities for positive class.
    """
    probs = model.predict_proba(X)[:, 1]
    return probs


def tune_lr_hyperparameters(
    X_train: np.ndarray,
    z_train: np.ndarray,
    X_valid: np.ndarray,
    z_valid: np.ndarray,
    n_trials: int = 50,
    metric: str = "auroc"
) -> Tuple[Dict, float]:
    """Tune LR hyperparameters using Optuna.

    Args:
        X_train: Training features.
        z_train: Training labels.
        X_valid: Validation features.
        z_valid: Validation labels.
        n_trials: Number of Optuna trials.
        metric: Metric to optimize ('auroc' or 'brier').

    Returns:
        Tuple of (best_params, best_score).
    """
    logging.info(f"Tuning LR hyperparameters (optimizing {metric})...")

    def objective(trial: optuna.Trial) -> float:
        # Suggest hyperparameters
        C = trial.suggest_float("C", 1e-3, 1e2, log=True)
        penalty = trial.suggest_categorical("penalty", ["l1", "l2"])
        solver = "liblinear" if penalty == "l1" else "lbfgs"

        # Train model
        lr = LogisticRegression(
            C=C,
            penalty=penalty,
            solver=solver,
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
        )

        try:
            lr.fit(X_train, z_train)
            probs = lr.predict_proba(X_valid)[:, 1]

            # Compute metric
            metrics = compute_classification_metrics(z_valid, probs)

            if metric == "auroc":
                return metrics["auroc"]
            elif metric == "brier":
                return -metrics["brier"]  # Minimize Brier
            else:
                raise ValueError(f"Unknown metric: {metric}")

        except Exception as e:
            logging.warning(f"Trial failed: {e}")
            return float("-inf") if metric == "auroc" else float("inf")

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    best_score = study.best_value

    logging.info(f"Best params: {best_params}")
    logging.info(f"Best {metric}: {best_score:.4f}")

    return best_params, best_score


def get_feature_importance_lr(
    model: LogisticRegression | CalibratedClassifierCV,
    feature_names: list
) -> Dict[str, float]:
    """Extract feature importance from LR coefficients.

    Args:
        model: Trained LR model.
        feature_names: List of feature names.

    Returns:
        Dictionary mapping feature name to coefficient.
    """
    # Extract base estimator if calibrated
    if isinstance(model, CalibratedClassifierCV):
        base_model = model.calibrated_classifiers_[0].estimator
    else:
        base_model = model

    coefs = base_model.coef_[0]
    importance = dict(zip(feature_names, coefs))

    # Sort by absolute value
    importance = dict(sorted(importance.items(), key=lambda x: abs(x[1]), reverse=True))

    return importance


def save_lr_model(model: LogisticRegression | CalibratedClassifierCV, path: Path) -> None:
    """Save LR model to disk.

    Args:
        model: Trained model.
        path: Output path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logging.info(f"Saved LR model to {path}")


def load_lr_model(path: Path) -> LogisticRegression | CalibratedClassifierCV:
    """Load LR model from disk.

    Args:
        path: Model path.

    Returns:
        Loaded model.
    """
    model = joblib.load(path)
    logging.info(f"Loaded LR model from {path}")
    return model

