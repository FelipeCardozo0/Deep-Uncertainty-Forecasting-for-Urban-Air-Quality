# Quick Start Guide

Get up and running with the PM2.5 forecasting pipeline in 5 minutes.

## Prerequisites

- Python 3.10 or higher
- Kaggle API credentials (optional, data already included)

## Installation

```bash
# Navigate to project directory
cd pm25-uncertainty

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install --upgrade pip
pip install -e .
pip install -r requirements.txt
```

## Data Setup

The Beijing air quality data should already be in `data/raw/`. If not:

```bash
# Download from Kaggle (requires API key)
python -m pm25.cli data.pull

# Or manually download from:
# https://www.kaggle.com/datasets/sid321axn/beijing-multisite-airquality-data-set
```

## Run the Pipeline

### Option 1: Complete Pipeline (Recommended for First Run)

```bash
# Preprocess raw data
python -m pm25.cli data.prepare

# Build features
python -m pm25.cli features.build

# Train all models (takes ~10-15 minutes)
python -m pm25.cli train.lr
python -m pm25.cli train.gp
python -m pm25.cli train.torch
python -m pm25.cli train.jax

# Calibrate models
python -m pm25.cli calibrate.classifier --method isotonic
python -m pm25.cli calibrate.regression --method temp

# Run backtest
python -m pm25.cli backtest.run

# Generate report & figures
python -m pm25.cli backtest.report
```

### Option 2: Using Makefile (Fastest)

```bash
# Run everything at once
make all

# Or step by step:
make data      # Prepare data & features
make train     # Train all models
make backtest  # Run evaluation
make report    # Generate outputs
```

## View Results

After running the pipeline, check:

```bash
# Metrics
cat reports/metrics/backtest_summary.csv

# Figures
ls reports/figures/
# - fan_chart_next24h.png
# - reliability_classifier.png
# - coverage_vs_horizon.png

# Operational memo
cat reports/memo/ops_memo.md
```

## Test Your Installation

```bash
# Run test suite
pytest tests/ -v

# Check code quality
make lint
```

## Troubleshooting

### Issue: Missing Kaggle credentials

**Solution**: Data CSVs should already be in `data/raw/`. If not, manually download from Kaggle.

### Issue: CUDA not available

**Solution**: PyTorch will automatically use CPU. Training takes ~3x longer but works fine.

### Issue: Out of memory

**Solution**: Reduce batch size in `configs/default.yaml`:

```yaml
models:
  torch:
    batch_size: 128  # Default is 256
```

### Issue: Import errors

**Solution**: Make sure you installed the package in editable mode:

```bash
pip install -e .
```

## Next Steps

1. **Explore Data**: Check `notebooks/01_eda.ipynb` for exploratory analysis
2. **Tune Models**: Modify `configs/default.yaml` to experiment with hyperparameters
3. **Custom Forecasts**: Use the trained models programmatically:

```python
from pm25.config import load_config
from pm25.models_gp import load_gp_model, predict_with_uncertainty
from pm25.io import load_features

cfg = load_config()
X_train, X_valid, X_test, y_train, y_valid, y_test = load_features(cfg.paths.processed)

model = load_gp_model(cfg.paths.processed / "model_gp.pkl")
mean, std = predict_with_uncertainty(model, X_test.values[:10], return_std=True)

print(f"Forecasts: {mean}")
print(f"Uncertainty: {std}")
```

## Getting Help

- **Documentation**: See `README.md` for detailed architecture
- **Issues**: Open an issue on GitHub
- **Examples**: Check `notebooks/` for usage examples

## What's Next?

- Deploy real-time forecasting API
- Add multi-station spatial models
- Integrate with meteorological forecasts
- Build interactive dashboard

---

**Estimated Time**: 15 minutes (first run)  
**Dependencies**: All automatically installed via requirements.txt  
**Data Size**: ~32 MB (12 CSV files)

