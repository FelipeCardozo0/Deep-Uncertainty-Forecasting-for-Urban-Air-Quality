#!/bin/bash
# Quick test to verify installation and basic functionality

set -e  # Exit on error

echo "======================================"
echo "PM2.5 Pipeline - Quick Test"
echo "======================================"

# Check if we're in the right directory
if [ ! -f "verify_installation.py" ]; then
    echo "Error: Please run this script from the pm25-uncertainty directory"
    exit 1
fi

# Check Python version
echo -e "\n1. Checking Python version..."
python3 --version || { echo "Error: Python 3 not found"; exit 1; }

# Verify structure
echo -e "\n2. Verifying project structure..."
python3 verify_installation.py

# Check if virtual environment exists
echo -e "\n3. Checking virtual environment..."
if [ -d "venv" ]; then
    echo "✅ Virtual environment found"
else
    echo "⚠️  No virtual environment found"
    echo "   Run: python3 -m venv venv"
fi

# Check if dependencies are installed (if venv is activated)
if [ -n "$VIRTUAL_ENV" ]; then
    echo -e "\n4. Checking dependencies..."
    python3 -c "import pm25; print('✅ Package pm25 importable')" 2>/dev/null || \
        echo "⚠️  Package not installed. Run: pip install -e ."
else
    echo -e "\n4. Virtual environment not activated"
    echo "   Run: source venv/bin/activate"
fi

# Check data files
echo -e "\n5. Checking data files..."
CSV_COUNT=$(find data/raw -name "*.csv" 2>/dev/null | wc -l)
echo "Found $CSV_COUNT CSV files in data/raw/"

if [ "$CSV_COUNT" -eq 0 ]; then
    echo "⚠️  No data files found. Run: python -m pm25.cli data.pull"
fi

# Summary
echo -e "\n======================================"
echo "Quick Test Complete"
echo "======================================"
echo ""
echo "Next steps:"
echo "  1. source venv/bin/activate"
echo "  2. pip install -e . && pip install -r requirements.txt"
echo "  3. make all"
echo ""
echo "See QUICKSTART.md for detailed instructions."

