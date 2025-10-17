"""PyTorch deep learning models (TCN, LSTM, MLP) with quantile loss."""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset

from pm25.config import TorchConfig
from pm25.utils import EarlyStopping, get_device


class TemporalConvNet(nn.Module):
    """Temporal Convolutional Network with dilated causal convolutions."""

    def __init__(
        self,
        input_size: int,
        hidden_sizes: List[int],
        kernel_size: int = 3,
        dropout: float = 0.1,
    ):
        """Initialize TCN.

        Args:
            input_size: Number of input features.
            hidden_sizes: List of hidden layer sizes.
            kernel_size: Convolution kernel size.
            dropout: Dropout rate.
        """
        super().__init__()

        layers = []
        num_levels = len(hidden_sizes)

        for i in range(num_levels):
            dilation = 2 ** i
            in_channels = input_size if i == 0 else hidden_sizes[i - 1]
            out_channels = hidden_sizes[i]

            padding = (kernel_size - 1) * dilation

            layers.append(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size,
                    padding=padding,
                    dilation=dilation,
                )
            )
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor (batch, features, time).

        Returns:
            Output tensor (batch, hidden, time).
        """
        return self.network(x)


class QuantileRegressionModel(nn.Module):
    """Multi-horizon quantile regression model."""

    def __init__(
        self,
        input_size: int,
        hidden_sizes: List[int],
        horizons: int,
        quantiles: List[float],
        arch: str = "MLP",
        dropout: float = 0.1,
    ):
        """Initialize quantile regression model.

        Args:
            input_size: Number of input features.
            hidden_sizes: List of hidden layer sizes.
            horizons: Number of forecast horizons.
            quantiles: List of quantile levels to predict.
            arch: Architecture type ('MLP', 'TCN', 'LSTM').
            dropout: Dropout rate.
        """
        super().__init__()

        self.input_size = input_size
        self.horizons = horizons
        self.quantiles = quantiles
        self.n_quantiles = len(quantiles)
        self.arch = arch

        # Build backbone
        if arch == "MLP":
            layers = []
            prev_size = input_size
            for hidden_size in hidden_sizes:
                layers.append(nn.Linear(prev_size, hidden_size))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(dropout))
                prev_size = hidden_size

            self.backbone = nn.Sequential(*layers)
            self.output_size = prev_size

        elif arch == "TCN":
            self.backbone = TemporalConvNet(
                input_size, hidden_sizes, kernel_size=3, dropout=dropout
            )
            self.output_size = hidden_sizes[-1]

        elif arch == "LSTM":
            self.backbone = nn.LSTM(
                input_size,
                hidden_sizes[0],
                num_layers=len(hidden_sizes),
                dropout=dropout if len(hidden_sizes) > 1 else 0,
                batch_first=True,
            )
            self.output_size = hidden_sizes[0]

        else:
            raise ValueError(f"Unknown architecture: {arch}")

        # Output heads for each quantile and horizon
        self.output_heads = nn.ModuleList([
            nn.Linear(self.output_size, horizons) for _ in range(self.n_quantiles)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor (batch, features) for MLP or (batch, seq, features) for sequential.

        Returns:
            Output tensor (batch, quantiles, horizons).
        """
        if self.arch == "MLP":
            h = self.backbone(x)
        elif self.arch == "TCN":
            # Reshape for TCN: (batch, features, time=1)
            x = x.unsqueeze(-1)
            h = self.backbone(x)
            h = h[:, :, -1]  # Take last timestep
        elif self.arch == "LSTM":
            h, _ = self.backbone(x)
            h = h[:, -1, :]  # Take last timestep

        # Predict quantiles for each horizon
        outputs = []
        for head in self.output_heads:
            outputs.append(head(h))

        # Stack: (batch, quantiles, horizons)
        return torch.stack(outputs, dim=1)


def quantile_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    quantiles: List[float]
) -> torch.Tensor:
    """Compute quantile loss (pinball loss).

    Args:
        preds: Predictions (batch, quantiles, horizons).
        targets: True values (batch, horizons).
        quantiles: List of quantile levels.

    Returns:
        Scalar loss.
    """
    targets = targets.unsqueeze(1)  # (batch, 1, horizons)
    errors = targets - preds

    quantiles_tensor = torch.tensor(quantiles, device=preds.device).view(1, -1, 1)

    loss = torch.mean(
        torch.max(quantiles_tensor * errors, (quantiles_tensor - 1) * errors)
    )

    return loss


def train_torch_model(
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    cfg: TorchConfig,
    device: torch.device,
) -> Dict[str, List[float]]:
    """Train PyTorch model with early stopping.

    Args:
        model: Model to train.
        train_loader: Training data loader.
        valid_loader: Validation data loader.
        cfg: Torch configuration.
        device: Device to train on.

    Returns:
        Training history dictionary.
    """
    logging.info(f"Training {cfg.arch} model on {device}...")

    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    # Learning rate scheduler
    if cfg.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.epochs
        )
    elif cfg.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    else:
        scheduler = None

    early_stopping = EarlyStopping(patience=10, mode="min")

    history = {"train_loss": [], "valid_loss": []}

    for epoch in range(cfg.epochs):
        # Training
        model.train()
        train_losses = []

        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            preds = model(batch_X)
            loss = quantile_loss(preds, batch_y, cfg.quantiles)
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

        # Validation
        model.eval()
        valid_losses = []

        with torch.no_grad():
            for batch_X, batch_y in valid_loader:
                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)

                preds = model(batch_X)
                loss = quantile_loss(preds, batch_y, cfg.quantiles)
                valid_losses.append(loss.item())

        train_loss = np.mean(train_losses)
        valid_loss = np.mean(valid_losses)

        history["train_loss"].append(train_loss)
        history["valid_loss"].append(valid_loss)

        if (epoch + 1) % 5 == 0:
            logging.info(
                f"Epoch {epoch+1}/{cfg.epochs}: "
                f"train_loss={train_loss:.4f}, valid_loss={valid_loss:.4f}"
            )

        # Update scheduler
        if scheduler:
            scheduler.step()

        # Early stopping
        if early_stopping(valid_loss):
            logging.info(f"Early stopping at epoch {epoch+1}")
            break

    logging.info("Training complete!")
    return history


def predict_quantiles(
    model: nn.Module,
    X: torch.Tensor,
    device: torch.device,
    batch_size: int = 256
) -> Dict[str, np.ndarray]:
    """Predict quantiles for multiple horizons.

    Args:
        model: Trained model.
        X: Input features tensor.
        device: Device.
        batch_size: Batch size for inference.

    Returns:
        Dictionary with keys 'quantiles' (levels) and predictions.
    """
    model.eval()
    model = model.to(device)

    predictions = []

    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            batch = X[i : i + batch_size].to(device)
            preds = model(batch)
            predictions.append(preds.cpu().numpy())

    # Concatenate: (n_samples, n_quantiles, horizons)
    predictions = np.concatenate(predictions, axis=0)

    return predictions


def save_torch_model(model: nn.Module, path: Path) -> None:
    """Save PyTorch model state dict.

    Args:
        model: Model to save.
        path: Output path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    logging.info(f"Saved PyTorch model to {path}")


def load_torch_model(
    model: nn.Module,
    path: Path,
    device: torch.device
) -> nn.Module:
    """Load PyTorch model state dict.

    Args:
        model: Model architecture (uninitialized).
        path: Model checkpoint path.
        device: Device to load on.

    Returns:
        Loaded model.
    """
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    logging.info(f"Loaded PyTorch model from {path}")
    return model

