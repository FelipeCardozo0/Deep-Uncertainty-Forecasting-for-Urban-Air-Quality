"""Rolling origin backtesting for forecast evaluation."""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from pm25.config import Config
from pm25.io import load_features, read_parquet
from pm25.metrics import compute_regression_metrics, compute_classification_metrics


def rolling_origin_split(
    df: pd.DataFrame,
    start_date: str,
    end_date: str,
    step_hours: int = 24,
    train_window_hours: Optional[int] = None,
) -> List[Dict]:
    """Generate rolling origin train/test splits.

    Args:
        df: DataFrame with datetime index.
        start_date: Start date for backtesting.
        end_date: End date for backtesting.
        step_hours: Hours to step forward each iteration.
        train_window_hours: Fixed training window size (None = expanding).

    Returns:
        List of dicts with 'train_idx' and 'test_idx'.
    """
    start_dt = pd.to_datetime(start_date).tz_localize(df.index.tz)
    end_dt = pd.to_datetime(end_date).tz_localize(df.index.tz)

    splits = []
    current_origin = start_dt

    while current_origin < end_dt:
        # Test set: single observation at origin
        test_mask = df.index == current_origin

        if not test_mask.any():
            # No data at this origin, skip
            current_origin += pd.Timedelta(hours=step_hours)
            continue

        # Training set: all data before origin
        if train_window_hours:
            train_start = current_origin - pd.Timedelta(hours=train_window_hours)
            train_mask = (df.index >= train_start) & (df.index < current_origin)
        else:
            train_mask = df.index < current_origin

        if train_mask.sum() > 0:
            splits.append({
                "origin": current_origin,
                "train_idx": train_mask,
                "test_idx": test_mask,
            })

        current_origin += pd.Timedelta(hours=step_hours)

    logging.info(f"Generated {len(splits)} backtest origins")
    return splits


def backtest_regression_model(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    splits: List[Dict],
    model_type: str = "sklearn",
) -> pd.DataFrame:
    """Run backtest for regression model.

    Args:
        model: Trained model.
        X: Features DataFrame.
        y: Target Series.
        splits: List of train/test splits.
        model_type: Type of model ('sklearn', 'gp', 'torch', 'jax').

    Returns:
        DataFrame with predictions and metrics.
    """
    logging.info(f"Running backtest for {model_type} regression model...")

    results = []

    for split in tqdm(splits, desc="Backtesting"):
        origin = split["origin"]
        test_idx = split["test_idx"]

        X_test = X[test_idx]
        y_test = y[test_idx]

        if len(X_test) == 0:
            continue

        # Make predictions
        if model_type == "gp":
            from pm25.models_gp import predict_with_uncertainty
            y_pred, y_std = predict_with_uncertainty(model, X_test.values, return_std=True)
            y_pred = y_pred[0]
            y_std = y_std[0] if y_std is not None else None
        else:
            # Generic sklearn-like prediction
            y_pred = model.predict(X_test.values)[0]
            y_std = None

        results.append({
            "timestamp": origin,
            "y_true": y_test.iloc[0],
            "y_pred": y_pred,
            "y_std": y_std,
        })

    results_df = pd.DataFrame(results)
    return results_df


def backtest_classifier_model(
    model: Any,
    X: pd.DataFrame,
    z: pd.Series,
    splits: List[Dict],
) -> pd.DataFrame:
    """Run backtest for classification model.

    Args:
        model: Trained classifier.
        X: Features DataFrame.
        z: Binary target Series.
        splits: List of train/test splits.

    Returns:
        DataFrame with predictions and metrics.
    """
    logging.info("Running backtest for classifier...")

    results = []

    for split in tqdm(splits, desc="Backtesting"):
        origin = split["origin"]
        test_idx = split["test_idx"]

        X_test = X[test_idx]
        z_test = z[test_idx]

        if len(X_test) == 0:
            continue

        # Make predictions
        z_prob = model.predict_proba(X_test.values)[0, 1]

        results.append({
            "timestamp": origin,
            "z_true": z_test.iloc[0],
            "z_prob": z_prob,
        })

    results_df = pd.DataFrame(results)
    return results_df


def compute_backtest_metrics(
    results_df: pd.DataFrame,
    task: str = "regression"
) -> Dict[str, float]:
    """Compute aggregate metrics from backtest results.

    Args:
        results_df: DataFrame with predictions.
        task: 'regression' or 'classification'.

    Returns:
        Dictionary of metrics.
    """
    if task == "regression":
        y_true = results_df["y_true"].values
        y_pred = results_df["y_pred"].values

        y_std = results_df["y_std"].values if "y_std" in results_df.columns else None

        metrics = compute_regression_metrics(
            y_true, y_pred, y_std=y_std
        )

    elif task == "classification":
        z_true = results_df["z_true"].values
        z_prob = results_df["z_prob"].values

        metrics = compute_classification_metrics(z_true, z_prob)

    else:
        raise ValueError(f"Unknown task: {task}")

    return metrics


def run_full_backtest(cfg: Config) -> Dict[str, pd.DataFrame]:
    """Run complete backtest pipeline for all models.

    Args:
        cfg: Configuration.

    Returns:
        Dictionary mapping model name to results DataFrame.
    """
    logging.info("Running full backtest pipeline...")

    # Load data
    X_train, X_valid, X_test, y_train, y_valid, y_test = load_features(cfg.paths.processed)

    # Combine for rolling origin (use only train+valid for safety)
    X_all = pd.concat([X_train, X_valid])
    y_all = pd.concat([y_train, y_valid])

    # Generate splits
    splits = rolling_origin_split(
        X_all,
        start_date=cfg.data.valid_start,
        end_date=cfg.data.test_start,
        step_hours=cfg.backtest.step_hours,
        train_window_hours=None,  # Expanding window
    )

    all_results = {}

    # Backtest LR classifier
    try:
        from pm25.models_lr import load_lr_model
        from pm25.targets import create_exceedance_target

        model_lr = load_lr_model(cfg.paths.processed / "model_lr.pkl")
        z_all = create_exceedance_target(
            pd.DataFrame({"PM2.5": y_all}, index=y_all.index),
            threshold=cfg.data.exceedance_threshold
        )

        results_lr = backtest_classifier_model(model_lr, X_all, z_all, splits)
        all_results["lr_classifier"] = results_lr
        logging.info("LR backtest complete")
    except Exception as e:
        logging.error(f"LR backtest failed: {e}")

    # Backtest GP regression
    try:
        from pm25.models_gp import load_gp_model

        model_gp = load_gp_model(cfg.paths.processed / "model_gp.pkl")
        results_gp = backtest_regression_model(
            model_gp, X_all, y_all, splits, model_type="gp"
        )
        all_results["gp_regression"] = results_gp
        logging.info("GP backtest complete")
    except Exception as e:
        logging.error(f"GP backtest failed: {e}")

    # Save results
    results_dir = cfg.paths.reports / "metrics"
    results_dir.mkdir(parents=True, exist_ok=True)

    for model_name, results_df in all_results.items():
        results_df.to_csv(results_dir / f"backtest_{model_name}.csv", index=False)
        logging.info(f"Saved backtest results for {model_name}")

    return all_results


def generate_backtest_report(cfg: Config) -> None:
    """Generate summary report from backtest results.

    Args:
        cfg: Configuration.
    """
    logging.info("Generating backtest report...")

    results_dir = cfg.paths.reports / "metrics"
    metrics_dir = cfg.paths.reports / "metrics"

    summary = {}

    # Load and compute metrics for each model
    for results_file in results_dir.glob("backtest_*.csv"):
        model_name = results_file.stem.replace("backtest_", "")
        results_df = pd.read_csv(results_file)

        if "z_true" in results_df.columns:
            task = "classification"
        else:
            task = "regression"

        metrics = compute_backtest_metrics(results_df, task=task)
        summary[model_name] = metrics

        logging.info(f"{model_name} metrics:")
        for metric_name, value in metrics.items():
            logging.info(f"  {metric_name}: {value:.4f}")

    # Save summary
    summary_df = pd.DataFrame(summary).T
    summary_df.to_csv(metrics_dir / "backtest_summary.csv")
    logging.info(f"Saved backtest summary to {metrics_dir / 'backtest_summary.csv'}")

