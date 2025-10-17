"""Gaussian Process regression with RBF kernel for PM2.5 forecasting."""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel

from pm25.config import GPConfig


def create_gp_kernel(length_scale: float = 24.0, alpha: float = 1e-4) -> RBF:
    """Create RBF + White kernel for GP.

    Args:
        length_scale: Initial length scale for RBF kernel (hours).
        alpha: Noise level for White kernel.

    Returns:
        Composite kernel.
    """
    kernel = RBF(length_scale=length_scale, length_scale_bounds=(1.0, 1000.0))
    kernel += WhiteKernel(noise_level=alpha, noise_level_bounds=(1e-5, 1e-1))
    return kernel


def subsample_training_data(
    X_train: np.ndarray,
    y_train: np.ndarray,
    max_samples: int,
    method: str = "uniform"
) -> Tuple[np.ndarray, np.ndarray]:
    """Subsample training data for GP scalability.

    Args:
        X_train: Training features.
        y_train: Training targets.
        max_samples: Maximum number of samples to keep.
        method: Subsampling method ('uniform' or 'kmeans').

    Returns:
        Tuple of (X_sub, y_sub).
    """
    n_samples = len(X_train)

    if n_samples <= max_samples:
        return X_train, y_train

    logging.info(f"Subsampling {n_samples} -> {max_samples} using {method}")

    if method == "uniform":
        # Random uniform sampling
        rng = np.random.RandomState(42)
        indices = rng.choice(n_samples, size=max_samples, replace=False)
        return X_train[indices], y_train[indices]

    elif method == "kmeans":
        # K-means based inducing points
        logging.info("Running K-means for inducing points...")
        kmeans = KMeans(n_clusters=max_samples, random_state=42, n_init=10)
        kmeans.fit(X_train)

        # Find nearest training point to each cluster center
        indices = []
        for center in kmeans.cluster_centers_:
            distances = np.linalg.norm(X_train - center, axis=1)
            indices.append(np.argmin(distances))

        indices = np.array(indices)
        return X_train[indices], y_train[indices]

    else:
        raise ValueError(f"Unknown subsampling method: {method}")


def train_gaussian_process(
    X_train: np.ndarray,
    y_train: np.ndarray,
    cfg: GPConfig,
) -> GaussianProcessRegressor:
    """Train Gaussian Process regressor.

    Args:
        X_train: Training features.
        y_train: Training targets.
        cfg: GP configuration.

    Returns:
        Trained GP model.
    """
    logging.info("Training Gaussian Process regressor...")

    # Subsample if needed
    X_train_sub, y_train_sub = subsample_training_data(
        X_train, y_train, cfg.max_train, method="uniform"
    )

    # Create kernel
    kernel = create_gp_kernel(cfg.length_scale_init, cfg.alpha)

    # Train GP
    gp = GaussianProcessRegressor(
        kernel=kernel,
        alpha=cfg.alpha,
        n_restarts_optimizer=5,
        random_state=42,
        normalize_y=True,
    )

    gp.fit(X_train_sub, y_train_sub)

    # Log learned hyperparameters
    logging.info(f"Trained GP on {len(X_train_sub)} samples")
    logging.info(f"Final kernel: {gp.kernel_}")
    logging.info(f"Log marginal likelihood: {gp.log_marginal_likelihood():.2f}")

    return gp


def predict_with_uncertainty(
    model: GaussianProcessRegressor,
    X: np.ndarray,
    return_std: bool = True
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Predict with Gaussian Process, returning mean and std.

    Args:
        model: Trained GP model.
        X: Features.
        return_std: Whether to return standard deviations.

    Returns:
        Tuple of (mean, std) or just mean if return_std=False.
    """
    if return_std:
        mean, std = model.predict(X, return_std=True)
        return mean, std
    else:
        mean = model.predict(X, return_std=False)
        return mean, None


def gp_quantiles(
    mean: np.ndarray,
    std: np.ndarray,
    quantiles: list = [0.1, 0.5, 0.9]
) -> Dict[float, np.ndarray]:
    """Compute quantiles from GP predictive distribution (assumed Gaussian).

    Args:
        mean: Predicted means.
        std: Predicted standard deviations.
        quantiles: List of quantile levels.

    Returns:
        Dictionary mapping quantile level to predictions.
    """
    from scipy import stats

    q_dict = {}
    for q in quantiles:
        q_dict[q] = stats.norm.ppf(q, loc=mean, scale=std)

    return q_dict


def get_lengthscale(model: GaussianProcessRegressor) -> float:
    """Extract learned length scale from GP kernel.

    Args:
        model: Trained GP model.

    Returns:
        Length scale value.
    """
    # Kernel is RBF + White
    kernel = model.kernel_

    # Extract RBF component
    if hasattr(kernel, "k1"):
        rbf_kernel = kernel.k1
    elif isinstance(kernel, RBF):
        rbf_kernel = kernel
    else:
        logging.warning("Could not extract RBF kernel")
        return np.nan

    if hasattr(rbf_kernel, "length_scale"):
        return rbf_kernel.length_scale
    else:
        return np.nan


def save_gp_model(model: GaussianProcessRegressor, path: Path) -> None:
    """Save GP model to disk.

    Args:
        model: Trained model.
        path: Output path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logging.info(f"Saved GP model to {path}")


def load_gp_model(path: Path) -> GaussianProcessRegressor:
    """Load GP model from disk.

    Args:
        path: Model path.

    Returns:
        Loaded model.
    """
    model = joblib.load(path)
    logging.info(f"Loaded GP model from {path}")
    return model

