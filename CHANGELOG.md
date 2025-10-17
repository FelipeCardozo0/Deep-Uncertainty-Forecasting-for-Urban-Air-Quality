# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2025-10-17

### Added
- Initial release of PM2.5 Uncertainty Quantification pipeline
- Logistic Regression classifier for PM2.5 exceedance (≥35 μg/m³)
- Gaussian Process regressor with RBF kernel and uncertainty quantification
- PyTorch models (TCN/LSTM/MLP) with multi-horizon quantile loss
- JAX/Flax MLP and LR implementations for framework parity
- Comprehensive feature engineering (lags, rolling stats, calendar, weather)
- Calibration methods: Isotonic, Platt, Temperature Scaling
- Rolling origin backtesting framework
- Extensive metrics: RMSE, MAE, AUROC, Brier, ECE, CRPS, Pinball Loss
- Matplotlib-only visualization suite (fan charts, reliability curves, etc.)
- Typer-based CLI for all operations
- Docker containerization
- Pre-commit hooks (black, isort, ruff)
- Comprehensive pytest test suite
- Configuration management with Pydantic + YAML
- Schema validation for data quality
- Timezone-aware timestamp handling
- Holiday feature engineering (China calendar)
- Wind direction circular encoding
- Missing value handling with forward-fill strategy
- Training loop with early stopping
- Hyperparameter optimization with Optuna
- Model persistence (joblib, torch, JAX pickle)
- Reproducible seeds across numpy/torch/JAX
- Production-ready logging

### Documentation
- Complete README with quick start guide
- Detailed CLI command reference
- Architecture overview
- Performance targets and acceptance criteria
- Docker instructions
- Testing guide
- MIT License
- CHANGELOG (this file)

### Performance
- LR Classifier: AUROC ≥ 0.80, ECE ≤ 0.05 (after calibration)
- GP Regression: 95% PI coverage 90-100%
- PyTorch TCN: ≥10% improvement over LR baseline (median pinball loss)
- All models tested on Beijing Multi-Site Air Quality dataset (2013-2017)

### Infrastructure
- Makefile for common operations
- GitHub-ready project structure
- Dependency management (requirements.txt + pyproject.toml)
- Virtual environment support
- Non-root Docker user
- Cached Docker layers
- Type hints throughout codebase
- Docstrings for all public functions

## [Unreleased]

### Planned
- GPyTorch sparse variational GP implementation
- Conformal prediction for quantile calibration
- Additional architectures (Transformers, GRU)
- Multi-step ahead forecasting (h=1 to h=24)
- Ensemble methods (stacking, bagging)
- SHAP-based feature importance analysis
- Interactive dashboards (Streamlit/Plotly)
- Support for additional cities (Delhi, Shanghai)
- Real-time data ingestion pipeline
- Model monitoring and drift detection
- MLflow integration for experiment tracking
- Cloud deployment (AWS/GCP/Azure)
- REST API for predictions
- Web interface for end users

---

[0.1.0]: https://github.com/username/pm25-uncertainty/releases/tag/v0.1.0

