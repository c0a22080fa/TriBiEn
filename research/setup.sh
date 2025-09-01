#!/bin/bash
# Serendipity Discovery System - Setup Script
# H2GCN vs GCN Comparative Analysis

echo "🚀 Setting up Serendipity Discovery Research Environment"
echo "=================================================="

# Check Python version
python_version=$(python3 --version 2>&1 | grep -Po '(?<=Python )\d+\.\d+')
if [[ $(echo "$python_version >= 3.7" | bc -l) -eq 1 ]]; then
    echo "✅ Python $python_version detected (compatible)"
else
    echo "❌ Python 3.7+ required, found $python_version"
    exit 1
fi

# Create virtual environment
echo "📦 Creating virtual environment..."
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
echo "📥 Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Verify installation
echo "🔍 Verifying installation..."
python3 -c "import torch; print(f'PyTorch: {torch.__version__}')"
python3 -c "import torch_geometric; print(f'PyTorch Geometric: {torch_geometric.__version__}')"
python3 -c "import pandas; print(f'Pandas: {pandas.__version__}')"

echo ""
echo "✅ Setup complete!"
echo ""
echo "🎯 Quick Start Commands:"
echo "   source .venv/bin/activate"
echo "   python validation/structured_40_trial_validation_fixed.py h2gcn_standard 1"
echo ""
echo "📊 Full Validation:"
echo "   python validation/structured_40_trial_validation_fixed.py all"
echo ""
echo "📋 For more information, see README.md"
