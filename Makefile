.PHONY: setup install data lint test train backtest report build run all clean

# Variables
PYTHON := python3
PIP := $(PYTHON) -m pip
CONFIG := configs/default.yaml

## Setup virtual environment
setup:
	$(PYTHON) -m venv venv
	@echo "Virtual environment created. Activate with: source venv/bin/activate"

## Install dependencies
install:
	$(PIP) install --upgrade pip setuptools wheel
	$(PIP) install -e .
	$(PIP) install -r requirements.txt
	pre-commit install

## Pull and prepare data
data:
	$(PYTHON) -m pm25.cli data.pull
	$(PYTHON) -m pm25.cli data.prepare --config $(CONFIG)
	$(PYTHON) -m pm25.cli features.build --config $(CONFIG)

## Run linting
lint:
	black src/ tests/
	isort src/ tests/
	ruff check src/ tests/

## Run tests
test:
	pytest tests/ -v --cov=src/pm25 --cov-report=html --cov-report=term

## Train all models
train:
	$(PYTHON) -m pm25.cli train.lr --config $(CONFIG)
	$(PYTHON) -m pm25.cli train.gp --config $(CONFIG)
	$(PYTHON) -m pm25.cli train.torch --config $(CONFIG)
	$(PYTHON) -m pm25.cli train.jax --config $(CONFIG)

## Calibrate models
calibrate:
	$(PYTHON) -m pm25.cli calibrate.classifier --method isotonic --config $(CONFIG)
	$(PYTHON) -m pm25.cli calibrate.regression --method temp --config $(CONFIG)

## Run backtests
backtest: calibrate
	$(PYTHON) -m pm25.cli backtest.run --config $(CONFIG)

## Generate reports
report: backtest
	$(PYTHON) -m pm25.cli backtest.report --config $(CONFIG)

## Build Docker image
build:
	docker build -t pm25-uncertainty:latest .

## Run Docker container
run:
	docker run -it --rm -v $(PWD)/data:/app/data pm25-uncertainty:latest

## Run entire pipeline
all: data train calibrate backtest report

## Clean generated files
clean:
	rm -rf data/interim/* data/processed/*
	rm -rf reports/figures/* reports/metrics/*
	rm -rf .pytest_cache __pycache__ .coverage htmlcov
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete

## Help
help:
	@echo "Available targets:"
	@echo "  setup      - Create virtual environment"
	@echo "  install    - Install dependencies"
	@echo "  data       - Pull and prepare data"
	@echo "  lint       - Run code formatters"
	@echo "  test       - Run test suite"
	@echo "  train      - Train all models"
	@echo "  calibrate  - Calibrate model predictions"
	@echo "  backtest   - Run rolling backtests"
	@echo "  report     - Generate reports and figures"
	@echo "  build      - Build Docker image"
	@echo "  run        - Run Docker container"
	@echo "  all        - Run complete pipeline"
	@echo "  clean      - Remove generated files"

