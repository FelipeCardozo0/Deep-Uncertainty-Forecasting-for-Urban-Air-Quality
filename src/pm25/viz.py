"""Visualization functions using matplotlib only."""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pm25.config import PlotsConfig
from pm25.metrics import compute_reliability_curve


def setup_plot_style(cfg: PlotsConfig) -> None:
    """Set up matplotlib style.

    Args:
        cfg: Plots configuration.
    """
    plt.rcParams["figure.dpi"] = cfg.dpi
    plt.rcParams["figure.figsize"] = (cfg.width, cfg.height)
    plt.rcParams["font.size"] = 10
    plt.rcParams["axes.labelsize"] = 10
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["xtick.labelsize"] = 9
    plt.rcParams["ytick.labelsize"] = 9
    plt.rcParams["legend.fontsize"] = 9


def plot_fan_chart(
    timestamps: np.ndarray,
    y_true: Optional[np.ndarray],
    y_median: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
    output_path: Path,
    cfg: PlotsConfig,
    title: str = "PM2.5 Forecast with Uncertainty",
) -> None:
    """Plot fan chart with median and uncertainty bands.

    Args:
        timestamps: Array of timestamps.
        y_true: True values (optional).
        y_median: Median predictions.
        y_lower: Lower quantile (e.g., 10%).
        y_upper: Upper quantile (e.g., 90%).
        output_path: Path to save figure.
        cfg: Plots configuration.
        title: Plot title.
    """
    setup_plot_style(cfg)

    fig, ax = plt.subplots()

    # Plot uncertainty band
    ax.fill_between(
        timestamps,
        y_lower,
        y_upper,
        alpha=0.3,
        color="steelblue",
        label="80% Prediction Interval"
    )

    # Plot median
    ax.plot(timestamps, y_median, color="navy", linewidth=2, label="Median Forecast")

    # Plot true values if available
    if y_true is not None:
        ax.plot(timestamps, y_true, color="red", linewidth=1.5,
                alpha=0.7, label="Observed", marker="o", markersize=3)

    ax.set_xlabel("Time")
    ax.set_ylabel("PM2.5 (μg/m³)")
    ax.set_title(title)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=cfg.dpi, bbox_inches="tight")
    plt.close()

    logging.info(f"Saved fan chart to {output_path}")


def plot_reliability_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    output_path: Path,
    cfg: PlotsConfig,
    n_bins: int = 10,
    title: str = "Reliability Diagram",
) -> None:
    """Plot reliability (calibration) curve for classifier.

    Args:
        y_true: True binary labels.
        y_prob: Predicted probabilities.
        output_path: Path to save figure.
        cfg: Plots configuration.
        n_bins: Number of bins.
        title: Plot title.
    """
    setup_plot_style(cfg)

    from pm25.metrics import expected_calibration_error

    # Compute reliability curve
    bin_centers, empirical_probs, counts = compute_reliability_curve(
        y_true, y_prob, n_bins=n_bins
    )

    # Compute ECE
    ece = expected_calibration_error(y_true, y_prob, n_bins=n_bins)

    fig, ax = plt.subplots()

    # Plot perfect calibration line
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect Calibration")

    # Plot reliability curve
    valid_bins = ~np.isnan(empirical_probs)
    ax.plot(
        bin_centers[valid_bins],
        empirical_probs[valid_bins],
        "o-",
        color="steelblue",
        linewidth=2,
        markersize=6,
        label=f"Model (ECE={ece:.3f})"
    )

    # Histogram of predictions
    ax2 = ax.twinx()
    ax2.hist(y_prob, bins=n_bins, alpha=0.2, color="gray", edgecolor="black")
    ax2.set_ylabel("Count", alpha=0.5)
    ax2.tick_params(axis="y", labelcolor="gray")

    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("Observed Frequency")
    ax.set_title(title)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=cfg.dpi, bbox_inches="tight")
    plt.close()

    logging.info(f"Saved reliability curve to {output_path}")


def plot_coverage_vs_horizon(
    horizons: List[int],
    coverage_values: List[float],
    nominal_coverage: float,
    output_path: Path,
    cfg: PlotsConfig,
    title: str = "Coverage vs Forecast Horizon",
) -> None:
    """Plot empirical coverage vs forecast horizon.

    Args:
        horizons: List of forecast horizons.
        coverage_values: Empirical coverage at each horizon.
        nominal_coverage: Target/nominal coverage level.
        output_path: Path to save figure.
        cfg: Plots configuration.
        title: Plot title.
    """
    setup_plot_style(cfg)

    fig, ax = plt.subplots()

    # Plot nominal coverage
    ax.axhline(
        nominal_coverage,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Nominal ({nominal_coverage*100:.0f}%)"
    )

    # Plot empirical coverage
    ax.plot(
        horizons,
        coverage_values,
        "o-",
        color="steelblue",
        linewidth=2,
        markersize=6,
        label="Empirical"
    )

    ax.set_xlabel("Forecast Horizon (hours)")
    ax.set_ylabel("Coverage")
    ax.set_title(title)
    ax.set_ylim([0, 1])
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=cfg.dpi, bbox_inches="tight")
    plt.close()

    logging.info(f"Saved coverage plot to {output_path}")


def plot_feature_importance(
    feature_names: List[str],
    importances: np.ndarray,
    output_path: Path,
    cfg: PlotsConfig,
    top_k: int = 20,
    title: str = "Feature Importance",
) -> None:
    """Plot feature importance as horizontal bar chart.

    Args:
        feature_names: List of feature names.
        importances: Importance values (e.g., coefficients).
        output_path: Path to save figure.
        cfg: Plots configuration.
        top_k: Number of top features to show.
        title: Plot title.
    """
    setup_plot_style(cfg)

    # Sort by absolute importance
    indices = np.argsort(np.abs(importances))[-top_k:]
    sorted_features = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]

    fig, ax = plt.subplots(figsize=(8, max(6, top_k * 0.3)))

    colors = ["green" if x > 0 else "red" for x in sorted_importances]
    ax.barh(range(len(sorted_features)), sorted_importances, color=colors, alpha=0.7)

    ax.set_yticks(range(len(sorted_features)))
    ax.set_yticklabels(sorted_features)
    ax.set_xlabel("Importance")
    ax.set_title(title)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=cfg.dpi, bbox_inches="tight")
    plt.close()

    logging.info(f"Saved feature importance plot to {output_path}")


def plot_exceedance_heatmap(
    timestamps: pd.DatetimeIndex,
    exceedance_probs: np.ndarray,
    output_path: Path,
    cfg: PlotsConfig,
    title: str = "Exceedance Probability Heatmap",
) -> None:
    """Plot heatmap of exceedance probability by hour and day.

    Args:
        timestamps: Datetime index.
        exceedance_probs: Exceedance probabilities.
        output_path: Path to save figure.
        cfg: Plots configuration.
        title: Plot title.
    """
    setup_plot_style(cfg)

    # Create DataFrame
    df = pd.DataFrame({
        "timestamp": timestamps,
        "prob": exceedance_probs
    })

    df["hour"] = df["timestamp"].dt.hour
    df["date"] = df["timestamp"].dt.date

    # Pivot for heatmap
    pivot = df.pivot_table(values="prob", index="hour", columns="date", aggfunc="mean")

    fig, ax = plt.subplots(figsize=(12, 6))

    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)

    ax.set_yticks(range(0, 24, 2))
    ax.set_yticklabels(range(0, 24, 2))
    ax.set_xlabel("Date")
    ax.set_ylabel("Hour of Day")
    ax.set_title(title)

    # Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Exceedance Probability")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=cfg.dpi, bbox_inches="tight")
    plt.close()

    logging.info(f"Saved exceedance heatmap to {output_path}")


def plot_gp_lengthscale_hist(
    lengthscales: List[float],
    output_path: Path,
    cfg: PlotsConfig,
    title: str = "GP Length Scale Distribution",
) -> None:
    """Plot histogram of learned GP length scales.

    Args:
        lengthscales: List of length scale values.
        output_path: Path to save figure.
        cfg: Plots configuration.
        title: Plot title.
    """
    setup_plot_style(cfg)

    fig, ax = plt.subplots()

    ax.hist(lengthscales, bins=20, color="steelblue", alpha=0.7, edgecolor="black")

    ax.set_xlabel("Length Scale (hours)")
    ax.set_ylabel("Frequency")
    ax.set_title(title)
    ax.axvline(np.median(lengthscales), color="red", linestyle="--",
               linewidth=2, label=f"Median={np.median(lengthscales):.1f}")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=cfg.dpi, bbox_inches="tight")
    plt.close()

    logging.info(f"Saved GP length scale histogram to {output_path}")


def generate_all_plots(cfg: PlotsConfig, data_dir: Path, output_dir: Path) -> None:
    """Generate all standard plots.

    Args:
        cfg: Plots configuration.
        data_dir: Directory with backtest results.
        output_dir: Directory to save plots.
    """
    logging.info("Generating all plots...")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Load backtest results
    try:
        results_gp = pd.read_csv(data_dir / "backtest_gp_regression.csv")

        if len(results_gp) > 48:  # Plot only first 48 hours for clarity
            plot_fan_chart(
                timestamps=pd.to_datetime(results_gp["timestamp"][:48]),
                y_true=results_gp["y_true"][:48].values,
                y_median=results_gp["y_pred"][:48].values,
                y_lower=results_gp["y_pred"][:48].values - 1.96 * results_gp["y_std"][:48].values,
                y_upper=results_gp["y_pred"][:48].values + 1.96 * results_gp["y_std"][:48].values,
                output_path=output_dir / "fan_chart_next24h.png",
                cfg=cfg,
            )
    except Exception as e:
        logging.warning(f"Could not generate fan chart: {e}")

    # Reliability curve for classifier
    try:
        results_lr = pd.read_csv(data_dir / "backtest_lr_classifier.csv")

        plot_reliability_curve(
            y_true=results_lr["z_true"].values,
            y_prob=results_lr["z_prob"].values,
            output_path=output_dir / "reliability_classifier.png",
            cfg=cfg,
        )
    except Exception as e:
        logging.warning(f"Could not generate reliability curve: {e}")

    logging.info(f"Plots saved to {output_dir}")

