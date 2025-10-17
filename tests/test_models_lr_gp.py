"""Tests for LR and GP models."""

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression

from pm25.config import LRConfig, GPConfig
from pm25.models_gp import train_gaussian_process
from pm25.models_lr import train_logistic_regression


def test_lr_training():
    """Test LR model can be trained."""
    X, y = make_classification(n_samples=200, n_features=10, random_state=42)

    cfg = LRConfig()
    model = train_logistic_regression(X, y, cfg)

    # Check predictions
    probs = model.predict_proba(X[:10])
    assert probs.shape == (10, 2)
    assert np.all((probs >= 0) & (probs <= 1))


def test_gp_training():
    """Test GP model can be trained on small dataset."""
    X, y = make_regression(n_samples=100, n_features=5, noise=1.0, random_state=42)

    cfg = GPConfig(max_train=100)
    model = train_gaussian_process(X, y, cfg)

    # Check predictions
    y_pred, y_std = model.predict(X[:10], return_std=True)
    assert y_pred.shape == (10,)
    assert y_std.shape == (10,)
    assert np.all(y_std > 0)


def test_gp_lengthscale():
    """Test GP learns reasonable length scale on synthetic data."""
    # Create synthetic data with known temporal correlation
    np.random.seed(42)
    n = 100
    X = np.linspace(0, 10, n).reshape(-1, 1)
    y = np.sin(X.ravel()) + np.random.normal(0, 0.1, n)

    cfg = GPConfig(length_scale_init=1.0, max_train=100)
    model = train_gaussian_process(X, y, cfg)

    from pm25.models_gp import get_lengthscale
    ls = get_lengthscale(model)

    # Length scale should be in reasonable range (not too extreme)
    assert 0.1 < ls < 100

