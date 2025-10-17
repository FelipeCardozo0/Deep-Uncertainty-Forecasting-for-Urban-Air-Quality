"""Utility functions for reproducibility, logging, and timing."""

import logging
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Generator, Optional

import numpy as np
import torch


def setup_logging(level: int = logging.INFO, log_file: Optional[Path] = None) -> None:
    """Configure logging for the application.

    Args:
        level: Logging level (default INFO).
        log_file: Optional file path to write logs.
    """
    handlers = [logging.StreamHandler()]
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility across all libraries.

    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # JAX uses a different seeding mechanism, handled per-function
    # Set deterministic behavior for PyTorch
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    logging.info(f"Set random seed to {seed}")


@contextmanager
def timer(name: str = "operation") -> Generator[None, None, None]:
    """Context manager to time operations.

    Args:
        name: Name of the operation being timed.

    Yields:
        None

    Example:
        >>> with timer("data loading"):
        ...     data = load_data()
    """
    start = time.time()
    logging.info(f"Starting {name}...")
    try:
        yield
    finally:
        elapsed = time.time() - start
        logging.info(f"Completed {name} in {elapsed:.2f}s")


def format_seconds(seconds: float) -> str:
    """Format seconds into human-readable time string.

    Args:
        seconds: Time in seconds.

    Returns:
        Formatted string (e.g., "1h 23m 45s").
    """
    hours, remainder = divmod(int(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)

    parts = []
    if hours > 0:
        parts.append(f"{hours}h")
    if minutes > 0:
        parts.append(f"{minutes}m")
    parts.append(f"{seconds}s")

    return " ".join(parts)


def get_device() -> torch.device:
    """Get the best available device (CUDA, MPS, or CPU).

    Returns:
        PyTorch device.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logging.info(f"Using CUDA: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        logging.info("Using Apple Metal Performance Shaders (MPS)")
    else:
        device = torch.device("cpu")
        logging.info("Using CPU")

    return device


def count_parameters(model: torch.nn.Module) -> int:
    """Count trainable parameters in a PyTorch model.

    Args:
        model: PyTorch model.

    Returns:
        Number of trainable parameters.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_dict_as_json(data: Dict[str, Any], path: Path) -> None:
    """Save dictionary as JSON file.

    Args:
        data: Dictionary to save.
        path: Output path.
    """
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    logging.info(f"Saved JSON to {path}")


def load_dict_from_json(path: Path) -> Dict[str, Any]:
    """Load dictionary from JSON file.

    Args:
        path: Input path.

    Returns:
        Dictionary.
    """
    import json

    with open(path, "r") as f:
        return json.load(f)


class EarlyStopping:
    """Early stopping utility for training loops."""

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = "min",
        verbose: bool = True,
    ):
        """Initialize early stopping.

        Args:
            patience: Number of epochs to wait for improvement.
            min_delta: Minimum change to qualify as improvement.
            mode: 'min' to minimize metric, 'max' to maximize.
            verbose: Whether to log messages.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score: float) -> bool:
        """Check if training should stop.

        Args:
            score: Current metric value.

        Returns:
            True if should stop, False otherwise.
        """
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == "min":
            improved = score < (self.best_score - self.min_delta)
        else:
            improved = score > (self.best_score + self.min_delta)

        if improved:
            self.best_score = score
            self.counter = 0
            if self.verbose:
                logging.debug(f"Metric improved to {score:.6f}")
        else:
            self.counter += 1
            if self.verbose:
                logging.debug(
                    f"No improvement for {self.counter}/{self.patience} epochs"
                )

            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    logging.info("Early stopping triggered")
                return True

        return False


def circular_mean(angles_deg: np.ndarray) -> float:
    """Compute circular mean of angles in degrees.

    Args:
        angles_deg: Array of angles in degrees.

    Returns:
        Circular mean in degrees.
    """
    angles_rad = np.deg2rad(angles_deg)
    sin_mean = np.mean(np.sin(angles_rad))
    cos_mean = np.mean(np.cos(angles_rad))
    mean_rad = np.arctan2(sin_mean, cos_mean)
    return np.rad2deg(mean_rad) % 360

