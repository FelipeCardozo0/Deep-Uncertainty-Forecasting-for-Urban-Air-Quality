"""Configuration management with Pydantic."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings


class PathsConfig(BaseModel):
    """Paths configuration."""

    raw: Path = Path("data/raw")
    interim: Path = Path("data/interim")
    processed: Path = Path("data/processed")
    reports: Path = Path("reports")


class DataConfig(BaseModel):
    """Data processing configuration."""

    tz: str = "Asia/Shanghai"
    station_filter: Optional[List[str]] = None
    exceedance_threshold: float = 35.0
    valid_start: str = "2014-01-01 00:00"
    test_start: str = "2015-01-01 00:00"


class CalendarConfig(BaseModel):
    """Calendar features configuration."""

    hour: bool = True
    dow: bool = True
    month: bool = True
    holiday: bool = True


class FeaturesConfig(BaseModel):
    """Features engineering configuration."""

    lags: List[int] = Field(default_factory=lambda: [1, 2, 3, 6, 12, 24, 48, 72])
    roll_mean: List[int] = Field(default_factory=lambda: [3, 6, 12, 24])
    roll_std: List[int] = Field(default_factory=lambda: [6, 12, 24])
    calendar: CalendarConfig = Field(default_factory=CalendarConfig)
    weather_cols: List[str] = Field(
        default_factory=lambda: ["TEMP", "PRES", "DEWP", "WSPM", "wd_sin", "wd_cos"]
    )


class LRConfig(BaseModel):
    """Logistic Regression configuration."""

    penalty: str = "l2"
    C: float = 1.0
    class_weight: str = "balanced"


class GPConfig(BaseModel):
    """Gaussian Process configuration."""

    kernel: str = "RBF+White"
    length_scale_init: float = 24.0
    alpha: float = 1e-4
    max_train: int = 12000


class TorchConfig(BaseModel):
    """PyTorch model configuration."""

    arch: str = "TCN"
    hidden: List[int] = Field(default_factory=lambda: [128, 128])
    dropout: float = 0.1
    horizons: int = 24
    quantiles: List[float] = Field(default_factory=lambda: [0.1, 0.5, 0.9])
    batch_size: int = 256
    epochs: int = 50
    lr: float = 3e-3
    scheduler: str = "cosine"


class JAXConfig(BaseModel):
    """JAX/Flax model configuration."""

    arch: str = "MLP"
    hidden: List[int] = Field(default_factory=lambda: [128, 64])
    lr: float = 3e-3
    epochs: int = 30
    seed: int = 42


class ModelsConfig(BaseModel):
    """Models configuration."""

    lr: LRConfig = Field(default_factory=LRConfig)
    gp: GPConfig = Field(default_factory=GPConfig)
    torch: TorchConfig = Field(default_factory=TorchConfig)
    jax: JAXConfig = Field(default_factory=JAXConfig)


class CalibrationConfig(BaseModel):
    """Calibration configuration."""

    classifier: str = "isotonic"
    regression: str = "temp_scaling"


class BacktestConfig(BaseModel):
    """Backtest configuration."""

    step_hours: int = 24
    max_horizon: int = 24
    windows: str = "rolling"


class PlotsConfig(BaseModel):
    """Plots configuration."""

    dpi: int = 160
    width: float = 10.0
    height: float = 4.0


class Config(BaseModel):
    """Main configuration."""

    paths: PathsConfig = Field(default_factory=PathsConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    plots: PlotsConfig = Field(default_factory=PlotsConfig)
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: Path) -> "Config":
        """Load configuration from YAML file.

        Args:
            path: Path to YAML configuration file.

        Returns:
            Config instance.
        """
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls(**data)

    def to_yaml(self, path: Path) -> None:
        """Save configuration to YAML file.

        Args:
            path: Path to save YAML configuration.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(self.model_dump(), f, default_flow_style=False, sort_keys=False)

    def ensure_paths(self) -> None:
        """Create all configured paths if they don't exist."""
        for path_name in ["raw", "interim", "processed", "reports"]:
            path = getattr(self.paths, path_name)
            path.mkdir(parents=True, exist_ok=True)

        # Create subdirectories in reports
        (self.paths.reports / "figures").mkdir(parents=True, exist_ok=True)
        (self.paths.reports / "metrics").mkdir(parents=True, exist_ok=True)
        (self.paths.reports / "memo").mkdir(parents=True, exist_ok=True)


def load_config(config_path: Optional[Path] = None) -> Config:
    """Load configuration from file or use defaults.

    Args:
        config_path: Optional path to YAML config file.

    Returns:
        Config instance.
    """
    if config_path is None:
        config_path = Path("configs/default.yaml")

    if config_path.exists():
        logging.info(f"Loading config from {config_path}")
        config = Config.from_yaml(config_path)
    else:
        logging.warning(f"Config file {config_path} not found, using defaults")
        config = Config()

    config.ensure_paths()
    return config

