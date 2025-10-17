"""Command-line interface using Typer."""

import logging
from pathlib import Path
from typing import Optional

import typer

from pm25.config import load_config
from pm25.utils import setup_logging

app = typer.Typer(help="PM2.5 Uncertainty Quantification Pipeline")

# Sub-applications
data_app = typer.Typer(help="Data operations")
features_app = typer.Typer(help="Feature engineering")
train_app = typer.Typer(help="Model training")
calibrate_app = typer.Typer(help="Model calibration")
backtest_app = typer.Typer(help="Backtesting")

app.add_typer(data_app, name="data")
app.add_typer(features_app, name="features")
app.add_typer(train_app, name="train")
app.add_typer(calibrate_app, name="calibrate")
app.add_typer(backtest_app, name="backtest")


@data_app.command("pull")
def data_pull():
    """Download dataset from Kaggle."""
    setup_logging()
    logging.info("Pulling data from Kaggle...")

    import subprocess

    try:
        # Use the already downloaded data or pull from Kaggle
        result = subprocess.run(
            [
                "kaggle",
                "datasets",
                "download",
                "-d",
                "sid321axn/beijing-multisite-airquality-data-set",
                "-p",
                "data/raw/",
                "--unzip",
            ],
            capture_output=True,
            text=True,
        )

        if result.returncode == 0:
            logging.info("Data downloaded successfully")
        else:
            logging.error(f"Download failed: {result.stderr}")
            logging.info("If data already exists in data/raw, you can skip this step")

    except FileNotFoundError:
        logging.error("Kaggle CLI not found. Please install: pip install kaggle")
        logging.info("Or manually download data to data/raw/")


@data_app.command("prepare")
def data_prepare(
    config: Optional[Path] = typer.Option(None, help="Path to config file")
):
    """Preprocess raw data."""
    setup_logging()
    logging.info("Preparing data...")

    cfg = load_config(config)

    from pm25.io import read_parquet
    from pm25.preprocess import preprocess_pipeline

    try:
        # Check if already processed
        interim_path = cfg.paths.interim / "clean.parquet"
        if interim_path.exists():
            logging.info(f"Clean data already exists at {interim_path}")
            df = read_parquet(interim_path)
        else:
            df = preprocess_pipeline(
                cfg.paths.raw,
                interim_path,
                cfg.data,
            )

        logging.info(f"Prepared {len(df)} rows")
        logging.info("Data preparation complete!")

    except Exception as e:
        logging.error(f"Data preparation failed: {e}")
        raise typer.Exit(1)


@features_app.command("build")
def features_build(
    config: Optional[Path] = typer.Option(None, help="Path to config file")
):
    """Build feature matrices."""
    setup_logging()
    logging.info("Building features...")

    cfg = load_config(config)

    from pm25.features import build_and_save_features
    from pm25.io import read_parquet

    try:
        # Load clean data
        interim_path = cfg.paths.interim / "clean.parquet"
        df = read_parquet(interim_path)

        # Build features
        build_and_save_features(df, cfg, cfg.paths.processed)

        logging.info("Feature building complete!")

    except Exception as e:
        logging.error(f"Feature building failed: {e}")
        raise typer.Exit(1)


@train_app.command("lr")
def train_lr(
    config: Optional[Path] = typer.Option(None, help="Path to config file"),
    tune: bool = typer.Option(False, help="Run hyperparameter tuning"),
):
    """Train Logistic Regression classifier."""
    setup_logging()
    cfg = load_config(config)

    from pm25.train import train_lr_pipeline

    try:
        train_lr_pipeline(cfg, tune=tune)
        logging.info("LR training complete!")
    except Exception as e:
        logging.error(f"LR training failed: {e}")
        raise typer.Exit(1)


@train_app.command("gp")
def train_gp(
    config: Optional[Path] = typer.Option(None, help="Path to config file")
):
    """Train Gaussian Process regressor."""
    setup_logging()
    cfg = load_config(config)

    from pm25.train import train_gp_pipeline

    try:
        train_gp_pipeline(cfg)
        logging.info("GP training complete!")
    except Exception as e:
        logging.error(f"GP training failed: {e}")
        raise typer.Exit(1)


@train_app.command("torch")
def train_torch(
    config: Optional[Path] = typer.Option(None, help="Path to config file")
):
    """Train PyTorch deep learning model."""
    setup_logging()
    cfg = load_config(config)

    from pm25.train import train_torch_pipeline

    try:
        train_torch_pipeline(cfg)
        logging.info("PyTorch training complete!")
    except Exception as e:
        logging.error(f"PyTorch training failed: {e}")
        raise typer.Exit(1)


@train_app.command("jax")
def train_jax(
    config: Optional[Path] = typer.Option(None, help="Path to config file")
):
    """Train JAX/Flax models."""
    setup_logging()
    cfg = load_config(config)

    from pm25.train import train_jax_pipeline

    try:
        train_jax_pipeline(cfg)
        logging.info("JAX training complete!")
    except Exception as e:
        logging.error(f"JAX training failed: {e}")
        raise typer.Exit(1)


@calibrate_app.command("classifier")
def calibrate_classifier(
    config: Optional[Path] = typer.Option(None, help="Path to config file"),
    method: str = typer.Option("isotonic", help="Calibration method (isotonic/platt)"),
):
    """Calibrate classifier probabilities."""
    setup_logging()
    logging.info(f"Calibrating classifier with {method}...")

    cfg = load_config(config)

    from pm25.calibrate import CalibrationManager
    from pm25.io import load_features
    from pm25.models_lr import load_lr_model, predict_proba_lr
    from pm25.targets import create_exceedance_target
    import pandas as pd

    try:
        # Load model and data
        model = load_lr_model(cfg.paths.processed / "model_lr.pkl")
        X_train, X_valid, X_test, y_train, y_valid, y_test = load_features(cfg.paths.processed)

        z_valid = create_exceedance_target(
            pd.DataFrame({"PM2.5": y_valid}),
            threshold=cfg.data.exceedance_threshold
        )

        # Get predictions
        probs_valid = predict_proba_lr(model, X_valid.values)

        # Calibrate
        calibrator = CalibrationManager()
        calibrator.fit_classifier(z_valid.values, probs_valid, method=method)

        # Save
        calibrator.save(cfg.paths.processed / "calibrator_classifier.pkl")

        logging.info("Classifier calibration complete!")

    except Exception as e:
        logging.error(f"Classifier calibration failed: {e}")
        raise typer.Exit(1)


@calibrate_app.command("regression")
def calibrate_regression(
    config: Optional[Path] = typer.Option(None, help="Path to config file"),
    method: str = typer.Option("temp", help="Calibration method (temp for temperature scaling)"),
):
    """Calibrate regression uncertainty."""
    setup_logging()
    logging.info(f"Calibrating regression with {method}...")

    cfg = load_config(config)

    from pm25.calibrate import CalibrationManager
    from pm25.io import load_features
    from pm25.models_gp import load_gp_model, predict_with_uncertainty

    try:
        # Load model and data
        model = load_gp_model(cfg.paths.processed / "model_gp.pkl")
        X_train, X_valid, X_test, y_train, y_valid, y_test = load_features(cfg.paths.processed)

        # Get predictions
        mean_valid, std_valid = predict_with_uncertainty(model, X_valid.values, return_std=True)

        # Calibrate
        calibrator = CalibrationManager()
        calibrator.fit_regression(y_valid.values, mean_valid, std_valid, method="temp_scaling")

        # Save
        calibrator.save(cfg.paths.processed / "calibrator_regression.pkl")

        logging.info("Regression calibration complete!")

    except Exception as e:
        logging.error(f"Regression calibration failed: {e}")
        raise typer.Exit(1)


@backtest_app.command("run")
def backtest_run(
    config: Optional[Path] = typer.Option(None, help="Path to config file")
):
    """Run rolling origin backtest."""
    setup_logging()
    cfg = load_config(config)

    from pm25.backtest import run_full_backtest

    try:
        results = run_full_backtest(cfg)
        logging.info(f"Backtest complete! Results for {len(results)} models")
    except Exception as e:
        logging.error(f"Backtest failed: {e}")
        raise typer.Exit(1)


@backtest_app.command("report")
def backtest_report(
    config: Optional[Path] = typer.Option(None, help="Path to config file")
):
    """Generate backtest report and visualizations."""
    setup_logging()
    cfg = load_config(config)

    from pm25.backtest import generate_backtest_report
    from pm25.viz import generate_all_plots

    try:
        # Generate metrics report
        generate_backtest_report(cfg)

        # Generate plots
        generate_all_plots(
            cfg.plots,
            cfg.paths.reports / "metrics",
            cfg.paths.reports / "figures",
        )

        logging.info("Backtest report complete!")

    except Exception as e:
        logging.error(f"Report generation failed: {e}")
        raise typer.Exit(1)


@app.command("version")
def version():
    """Show version information."""
    from pm25 import __version__

    typer.echo(f"pm25-uncertainty version {__version__}")


if __name__ == "__main__":
    app()

