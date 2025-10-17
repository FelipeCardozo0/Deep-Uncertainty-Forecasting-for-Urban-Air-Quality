"""Common training utilities and orchestration."""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from pm25.config import Config
from pm25.io import load_features
from pm25.models_gp import train_gaussian_process, save_gp_model
from pm25.models_jax import train_jax_mlp, train_jax_logistic_regression, save_jax_model
from pm25.models_lr import train_logistic_regression, save_lr_model
from pm25.models_torch import (
    QuantileRegressionModel,
    train_torch_model,
    save_torch_model,
)
from pm25.targets import create_exceedance_target
from pm25.utils import get_device, set_seed


def train_lr_pipeline(cfg: Config, tune: bool = False) -> None:
    """Train Logistic Regression classifier.

    Args:
        cfg: Configuration.
        tune: Whether to run hyperparameter tuning.
    """
    logging.info("=" * 60)
    logging.info("Training Logistic Regression")
    logging.info("=" * 60)

    set_seed(cfg.seed)

    # Load features
    X_train, X_valid, X_test, y_train, y_valid, y_test = load_features(cfg.paths.processed)

    # Create binary exceedance targets
    z_train = create_exceedance_target(
        pd.DataFrame({"PM2.5": y_train}),
        threshold=cfg.data.exceedance_threshold
    )
    z_valid = create_exceedance_target(
        pd.DataFrame({"PM2.5": y_valid}),
        threshold=cfg.data.exceedance_threshold
    )

    # Train model
    model = train_logistic_regression(
        X_train.values,
        z_train.values,
        cfg.models.lr,
        calibrate=False,  # Will calibrate separately
    )

    # Save model
    model_path = cfg.paths.processed / "model_lr.pkl"
    save_lr_model(model, model_path)

    logging.info("LR training complete!")


def train_gp_pipeline(cfg: Config) -> None:
    """Train Gaussian Process regressor.

    Args:
        cfg: Configuration.
    """
    logging.info("=" * 60)
    logging.info("Training Gaussian Process")
    logging.info("=" * 60)

    set_seed(cfg.seed)

    # Load features
    X_train, X_valid, X_test, y_train, y_valid, y_test = load_features(cfg.paths.processed)

    # Train GP
    model = train_gaussian_process(
        X_train.values,
        y_train.values,
        cfg.models.gp
    )

    # Save model
    model_path = cfg.paths.processed / "model_gp.pkl"
    save_gp_model(model, model_path)

    logging.info("GP training complete!")


def train_torch_pipeline(cfg: Config) -> None:
    """Train PyTorch deep learning model.

    Args:
        cfg: Configuration.
    """
    logging.info("=" * 60)
    logging.info("Training PyTorch Model")
    logging.info("=" * 60)

    set_seed(cfg.seed)
    device = get_device()

    # Load features
    X_train, X_valid, X_test, y_train, y_valid, y_test = load_features(cfg.paths.processed)

    # For single-horizon prediction (adapt for multi-horizon if needed)
    # Here we'll just predict 1-step ahead, but model supports multi-horizon

    # Create DataLoaders
    X_train_t = torch.FloatTensor(X_train.values)
    y_train_t = torch.FloatTensor(y_train.values).unsqueeze(1)  # (N, 1)

    X_valid_t = torch.FloatTensor(X_valid.values)
    y_valid_t = torch.FloatTensor(y_valid.values).unsqueeze(1)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    valid_dataset = TensorDataset(X_valid_t, y_valid_t)

    train_loader = DataLoader(
        train_dataset, batch_size=cfg.models.torch.batch_size, shuffle=True
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=cfg.models.torch.batch_size, shuffle=False
    )

    # Create model
    model = QuantileRegressionModel(
        input_size=X_train.shape[1],
        hidden_sizes=cfg.models.torch.hidden,
        horizons=1,  # Single horizon for now
        quantiles=cfg.models.torch.quantiles,
        arch=cfg.models.torch.arch,
        dropout=cfg.models.torch.dropout,
    )

    logging.info(f"Model architecture: {cfg.models.torch.arch}")
    logging.info(f"Parameters: {sum(p.numel() for p in model.parameters())}")

    # Train
    history = train_torch_model(
        model,
        train_loader,
        valid_loader,
        cfg.models.torch,
        device
    )

    # Save model
    model_path = cfg.paths.processed / "model_torch.pt"
    save_torch_model(model, model_path)

    logging.info("PyTorch training complete!")


def train_jax_pipeline(cfg: Config) -> None:
    """Train JAX/Flax models.

    Args:
        cfg: Configuration.
    """
    logging.info("=" * 60)
    logging.info("Training JAX/Flax Models")
    logging.info("=" * 60)

    set_seed(cfg.seed)

    # Load features
    X_train, X_valid, X_test, y_train, y_valid, y_test = load_features(cfg.paths.processed)

    # Train MLP for regression
    logging.info("Training JAX MLP...")
    state_mlp, history_mlp = train_jax_mlp(
        X_train.values,
        y_train.values,
        X_valid.values,
        y_valid.values,
        cfg.models.jax
    )

    # Save MLP
    model_path_mlp = cfg.paths.processed / "model_jax_mlp.pkl"
    save_jax_model(state_mlp, model_path_mlp)

    # Train LR for classification (parity test)
    logging.info("Training JAX LR for parity test...")
    z_train = create_exceedance_target(
        pd.DataFrame({"PM2.5": y_train}),
        threshold=cfg.data.exceedance_threshold
    )
    z_valid = create_exceedance_target(
        pd.DataFrame({"PM2.5": y_valid}),
        threshold=cfg.data.exceedance_threshold
    )

    state_lr, history_lr = train_jax_logistic_regression(
        X_train.values,
        z_train.values,
        X_valid.values,
        z_valid.values,
        cfg.models.jax
    )

    # Save LR
    model_path_lr = cfg.paths.processed / "model_jax_lr.pkl"
    save_jax_model(state_lr, model_path_lr)

    logging.info("JAX training complete!")


def train_all_models(cfg: Config) -> None:
    """Train all models in sequence.

    Args:
        cfg: Configuration.
    """
    logging.info("Training all models...")

    try:
        train_lr_pipeline(cfg)
    except Exception as e:
        logging.error(f"LR training failed: {e}")

    try:
        train_gp_pipeline(cfg)
    except Exception as e:
        logging.error(f"GP training failed: {e}")

    try:
        train_torch_pipeline(cfg)
    except Exception as e:
        logging.error(f"PyTorch training failed: {e}")

    try:
        train_jax_pipeline(cfg)
    except Exception as e:
        logging.error(f"JAX training failed: {e}")

    logging.info("All model training complete!")

