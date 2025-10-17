#!/usr/bin/env python3
"""Verify PM2.5 project installation and structure."""

import sys
from pathlib import Path


def check_structure():
    """Check if all required directories and files exist."""
    print("=" * 60)
    print("PM2.5 Uncertainty - Installation Verification")
    print("=" * 60)

    root = Path(".")
    checks = {
        "Core Directories": [
            "src/pm25",
            "tests",
            "configs",
            "data/raw",
            "data/interim",
            "data/processed",
            "reports/figures",
            "reports/metrics",
            "reports/memo",
        ],
        "Configuration Files": [
            "configs/default.yaml",
            "pyproject.toml",
            "requirements.txt",
            "Makefile",
            "Dockerfile",
            ".pre-commit-config.yaml",
        ],
        "Core Modules": [
            "src/pm25/__init__.py",
            "src/pm25/config.py",
            "src/pm25/io.py",
            "src/pm25/utils.py",
            "src/pm25/preprocess.py",
            "src/pm25/features.py",
            "src/pm25/targets.py",
            "src/pm25/metrics.py",
            "src/pm25/models_lr.py",
            "src/pm25/models_gp.py",
            "src/pm25/models_torch.py",
            "src/pm25/models_jax.py",
            "src/pm25/train.py",
            "src/pm25/calibrate.py",
            "src/pm25/backtest.py",
            "src/pm25/viz.py",
            "src/pm25/cli.py",
        ],
        "Tests": [
            "tests/__init__.py",
            "tests/test_schema.py",
            "tests/test_features.py",
            "tests/test_models_lr_gp.py",
            "tests/test_calibration.py",
        ],
        "Documentation": [
            "README.md",
            "LICENSE",
            "CHANGELOG.md",
            "QUICKSTART.md",
            "reports/memo/ops_memo.md",
        ],
    }

    all_passed = True

    for category, files in checks.items():
        print(f"\n{category}:")
        category_passed = True

        for file_path in files:
            full_path = root / file_path
            if full_path.exists():
                print(f"  ✅ {file_path}")
            else:
                print(f"  ❌ {file_path} - MISSING")
                category_passed = False
                all_passed = False

        if category_passed:
            print(f"  → All {len(files)} items present")

    # Check data files
    print("\nData Files:")
    raw_data = list((root / "data/raw").glob("*.csv"))
    if raw_data:
        print(f"  ✅ Found {len(raw_data)} CSV files in data/raw/")
        print(f"  → Total size: {sum(f.stat().st_size for f in raw_data) / 1024**2:.1f} MB")
    else:
        print("  ⚠️  No CSV files in data/raw/ - run 'python -m pm25.cli data.pull'")

    print("\n" + "=" * 60)

    if all_passed:
        print("✅ Installation verification PASSED")
        print("\nNext steps:")
        print("  1. Activate virtual environment: source venv/bin/activate")
        print("  2. Install dependencies: pip install -e . && pip install -r requirements.txt")
        print("  3. Run pipeline: make all")
        print("\nSee QUICKSTART.md for detailed instructions.")
    else:
        print("❌ Installation verification FAILED")
        print("\nSome files are missing. Please check the installation.")
        sys.exit(1)

    print("=" * 60)


def check_imports():
    """Try importing key modules."""
    print("\nChecking Python imports...")

    required_packages = [
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "matplotlib",
        "pydantic",
        "typer",
        "torch",
        "jax",
        "flax",
        "optax",
    ]

    missing = []

    for package in required_packages:
        try:
            __import__(package)
            print(f"  ✅ {package}")
        except ImportError:
            print(f"  ❌ {package} - NOT INSTALLED")
            missing.append(package)

    if missing:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        print("Install with: pip install -r requirements.txt")
    else:
        print("\n✅ All required packages are installed")


if __name__ == "__main__":
    check_structure()

    # Only check imports if structure is OK
    try:
        check_imports()
    except Exception as e:
        print(f"\n⚠️  Could not check imports: {e}")
        print("This is OK if you haven't installed dependencies yet.")

