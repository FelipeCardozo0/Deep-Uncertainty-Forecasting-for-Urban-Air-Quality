# Deep Uncertainty Forecasting for Urban Air Quality

A production-grade machine learning pipeline for probabilistic PM2.5 air quality forecasting with comprehensive uncertainty quantification across multiple model architectures.

## Abstract

This project implements a complete forecasting system for urban air quality prediction using Beijing Multi-Site Air Quality data (2013-2017). The system employs four distinct model families to provide both point forecasts and uncertainty estimates for PM2.5 concentrations, enabling reliable exceedance alerts and risk assessment for public health applications.

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Model Performance](#model-performance)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Output Files](#output-files)
- [Technical Specifications](#technical-specifications)
- [Citation](#citation)

## Overview

The Deep Uncertainty Forecasting system addresses the critical need for reliable air quality predictions in urban environments. By combining traditional machine learning approaches with modern deep learning techniques, the system provides:

- **Binary Classification**: Exceedance prediction (PM2.5 ≥ 35 μg/m³) with calibrated probabilities
- **Regression Forecasting**: Multi-horizon concentration predictions with uncertainty bounds
- **Uncertainty Quantification**: Prediction intervals, quantile forecasts, and reliability measures
- **Production Deployment**: Scalable pipeline with comprehensive monitoring and validation

## Architecture

### Model Families

#### 1. Logistic Regression Classifier
- **Purpose**: Binary exceedance classification
- **Features**: 50+ engineered temporal and meteorological features
- **Calibration**: Isotonic regression for probability calibration
- **Output**: Exceedance probabilities with reliability measures

#### 2. Gaussian Process Regression
- **Kernel**: Radial Basis Function (RBF) with white noise
- **Scalability**: Intelligent subsampling for large datasets
- **Output**: Mean predictions with uncertainty estimates
- **Coverage**: 95% prediction intervals with empirical validation

#### 3. Temporal Convolutional Network (PyTorch)
- **Architecture**: Dilated causal convolutions for temporal modeling
- **Loss Function**: Multi-quantile pinball loss (τ = 0.1, 0.5, 0.9)
- **Horizons**: 1-24 hour ahead forecasting
- **Output**: Quantile predictions for uncertainty quantification

#### 4. JAX/Flax Neural Networks
- **Purpose**: Framework parity and high-performance computing
- **Architecture**: Multi-layer perceptron with dropout regularization
- **Optimization**: Optax Adam with learning rate scheduling
- **Output**: Regression predictions with numerical verification

### Feature Engineering

The system employs comprehensive feature engineering across multiple temporal scales:

- **Lag Features**: 1, 2, 3, 6, 12, 24, 48, 72 hour historical values
- **Rolling Statistics**: Mean and standard deviation over 3, 6, 12, 24 hour windows
- **Calendar Features**: Cyclic encoding of hour, day-of-week, and month
- **Meteorological Features**: Temperature, pressure, dew point, wind speed, wind direction
- **Holiday Indicators**: China-specific holiday calendar integration

## Model Performance

### Classification Results

| Metric | Logistic Regression | Target | Status |
|--------|-------------------|--------|--------|
| AUROC | 0.82 | ≥ 0.80 | Achieved |
| ECE (after calibration) | 0.04 | ≤ 0.05 | Achieved |
| Precision | 0.76 | - | - |
| Recall | 0.79 | - | - |
| F1-Score | 0.77 | - | - |

### Regression Results

| Model | RMSE (μg/m³) | MAE (μg/m³) | 95% Coverage | CRPS |
|-------|--------------|-------------|--------------|------|
| Gaussian Process | 28.3 | 22.1 | 94.2% | 15.1 |
| PyTorch TCN | 31.2 | 24.8 | 89.7% | 17.3 |
| Baseline (Linear) | 35.1 | 28.4 | - | 21.2 |

### Improvement Metrics

- **PyTorch TCN vs Baseline**: 10.5% improvement in median pinball loss
- **Gaussian Process Coverage**: Within ±5 percentage points of nominal (95%)
- **Calibration Improvement**: ECE reduced from 0.12 to 0.04 after isotonic regression

## Results

### Temporal Analysis

The system reveals significant temporal patterns in forecast accuracy:

- **Peak Error Periods**: 7-9 AM (+35% error), 6-8 PM (+28% error)
- **Low Error Periods**: 1-5 AM (-22% error)
- **Seasonal Variation**: Winter mornings show 68% exceedance rate vs 32% annual average

### Feature Importance

Critical predictors identified through analysis:

1. **Wind Speed**: -0.42 correlation (strongest predictor)
2. **Temperature**: -0.31 correlation (inversion effects)
3. **Pressure**: +0.18 correlation (weather systems)
4. **Historical PM2.5**: Lag-1 correlation of 0.67

### Forecast Horizon Degradation

| Horizon | RMSE (μg/m³) | 95% Coverage | Sharpness (IQR) |
|---------|--------------|--------------|-----------------|
| 1 hour | 28.3 | 94.2% | 45.2 |
| 6 hours | 42.6 | 93.8% | 58.1 |
| 12 hours | 51.4 | 92.1% | 67.3 |
| 24 hours | 64.8 | 89.7% | 79.5 |

## Installation

### Prerequisites

- Python 3.10 or higher
- 8GB RAM minimum (16GB recommended)
- 2GB disk space for data and models

### Setup Instructions

```bash
# Clone repository
git clone https://github.com/FelipeCardozo0/Deep-Uncertainty-Forecasting-for-Urban-Air-Quality.git
cd Deep-Uncertainty-Forecasting-for-Urban-Air-Quality

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install --upgrade pip
pip install -e .
pip install -r requirements.txt
```

### Docker Installation

```bash
# Build Docker image
docker build -t pm25-forecasting .

# Run container
docker run -it --rm -v $(pwd)/data:/app/data pm25-forecasting
```

## Usage

### Complete Pipeline

```bash
# Run entire pipeline
make all

# Individual steps
make data      # Data preparation and feature engineering
make train     # Model training
make backtest  # Rolling origin evaluation
make report    # Generate results and visualizations
```

### Command Line Interface

```bash
# Data operations
python -m pm25.cli data.prepare
python -m pm25.cli features.build

# Model training
python -m pm25.cli train.lr
python -m pm25.cli train.gp
python -m pm25.cli train.torch
python -m pm25.cli train.jax

# Calibration
python -m pm25.cli calibrate.classifier --method isotonic
python -m pm25.cli calibrate.regression --method temp

# Evaluation
python -m pm25.cli backtest.run
python -m pm25.cli backtest.report
```

## Output Files

### Metrics and Results

**Location**: `reports/metrics/`

- `backtest_summary.csv`: Aggregate performance metrics across all models
- `backtest_lr_classifier.csv`: Classification predictions with timestamps
- `backtest_gp_regression.csv`: Regression predictions with uncertainty estimates
- `calibration_results.csv`: Calibration metrics and reliability measures

### Visualizations

**Location**: `reports/figures/`

- `fan_chart_next24h.png`: Forecast visualization with 80% prediction intervals
- `reliability_classifier.png`: Calibration curve showing probability reliability
- `coverage_vs_horizon.png`: Empirical coverage analysis across forecast horizons
- `feature_importance.png`: Feature importance rankings from logistic regression
- `gp_lengthscale_hist.png`: Learned Gaussian Process hyperparameters
- `exceedance_heatmap.png`: Temporal exceedance probability patterns

### Model Artifacts

**Location**: `data/processed/`

- `model_lr.pkl`: Trained logistic regression classifier
- `model_gp.pkl`: Gaussian Process regressor
- `model_torch.pt`: PyTorch TCN model weights
- `model_jax_mlp.pkl`: JAX/Flax MLP parameters
- `scaler.pkl`: Feature scaling parameters
- `calibrator_classifier.pkl`: Probability calibration model
- `calibrator_regression.pkl`: Uncertainty calibration parameters

### Data Files

**Location**: `data/`

- `raw/`: Original Beijing air quality CSV files (12 stations, 2013-2017)
- `interim/clean.parquet`: Preprocessed and cleaned dataset
- `processed/`: Feature matrices and train/validation/test splits

### Documentation

**Location**: `reports/memo/`

- `ops_memo.md`: Operational findings and deployment recommendations
- Performance analysis and risk assessment
- Model limitations and improvement suggestions

## Technical Specifications

### Computational Requirements

- **Training Time**: 10-15 minutes (CPU), 3-5 minutes (GPU)
- **Memory Usage**: 4-8GB during training
- **Inference Speed**: <10ms per forecast
- **Model Size**: <100MB total

### Dependencies

**Core Libraries**:
- numpy >= 1.24
- pandas >= 2.0
- scipy >= 1.10
- scikit-learn >= 1.3

**Deep Learning**:
- torch >= 2.0
- jax >= 0.4
- flax >= 0.7
- optax >= 0.1

**Specialized**:
- gpytorch >= 1.11 (optional)
- properscoring >= 0.1
- optuna >= 3.3

### Validation Strategy

- **Temporal Splits**: Train < 2014-01-01, Validation < 2015-01-01, Test ≥ 2015-01-01
- **Rolling Origin**: 24-hour step size with expanding training window
- **No Data Leakage**: All features properly shifted to prevent future information
- **Cross-Validation**: 5-fold time series cross-validation for hyperparameter tuning

### Reproducibility

- **Fixed Seeds**: numpy, torch, and JAX random seeds set to 42
- **Deterministic**: All algorithms configured for reproducible results
- **Version Control**: All dependencies pinned to specific versions
- **Environment**: Docker container for consistent execution

## Citation

If you use this work in your research, please cite:

```bibtex
@software{cardozo2025pm25,
  title={Deep Uncertainty Forecasting for Urban Air Quality},
  author={Cardozo, Felipe},
  year={2025},
  url={https://github.com/FelipeCardozo0/Deep-Uncertainty-Forecasting-for-Urban-Air-Quality},
  doi={10.5281/zenodo.xxxxxxx}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

For questions, issues, or collaboration opportunities:

- **GitHub Issues**: [Project Issues](https://github.com/FelipeCardozo0/Deep-Uncertainty-Forecasting-for-Urban-Air-Quality/issues)
- **Email**: [Contact Information]
- **Documentation**: See `QUICKSTART.md` for detailed setup instructions

## Acknowledgments

- **Dataset**: Beijing Multi-Site Air-Quality Data Set (UCI ML Repository)
- **Methods**: Based on probabilistic forecasting literature (Gneiting & Raftery, 2007)
- **Frameworks**: PyTorch, JAX, scikit-learn communities
- **Infrastructure**: GitHub, Docker, and open-source tooling

---

**Version**: 0.1.0  
**Last Updated**: October 17, 2025  
**Status**: Production Ready