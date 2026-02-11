#!/bin/bash
# Installation script for dmprior / InverseBench
# Creates a venv and installs all dependencies from pyproject.toml
# Requires Python 3.11+ and CUDA 12.1+

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${1:-$SCRIPT_DIR/venv}"

echo "=== dmprior Installation ==="
echo "Venv location: $VENV_DIR"

# Check Python is installed
if ! command -v python3.11 &> /dev/null; then
    echo "Error: python3.11 not found. Please install Python 3.11+"
    exit 1
fi

# Check Python version
PYTHON_VERSION=$(python3.11 --version 2>&1 | cut -d' ' -f2 | cut -d'.' -f1,2)
REQUIRED_VERSION="3.11"

if [ "$(printf '%s\n' "$REQUIRED_VERSION" "$PYTHON_VERSION" | sort -V | head -n1)" != "$REQUIRED_VERSION" ]; then
    echo "Error: Python >= 3.11 required, found $PYTHON_VERSION"
    exit 1
fi
echo "Python version: $PYTHON_VERSION ✓"

# Check CUDA is available (via nvcc or nvidia-smi)
if command -v nvcc &> /dev/null; then
    CUDA_VERSION=$(nvcc --version | grep "release" | sed 's/.*release //' | cut -d',' -f1)
    echo "CUDA version: $CUDA_VERSION ✓"
elif command -v nvidia-smi &> /dev/null; then
    CUDA_VERSION=$(nvidia-smi | grep "CUDA Version" | sed 's/.*CUDA Version: //' | cut -d' ' -f1)
    echo "CUDA version: $CUDA_VERSION (via nvidia-smi) ✓"
else
    echo "Error: CUDA not found. Make sure CUDA is installed and in PATH."
    exit 1
fi

# Create venv
echo ""
echo "=== Creating virtual environment ==="
python3.11 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

# Upgrade pip
pip install --upgrade pip

# Install PyTorch with CUDA 12.1 (not in pyproject.toml due to special index URL)
echo ""
echo "=== Installing PyTorch with CUDA 12.1 ==="
pip install torch==2.4.1+cu121 torchvision==0.19.1+cu121 torchaudio==2.4.1+cu121 \
    --index-url https://download.pytorch.org/whl/cu121

# Verify CUDA is available
echo ""
echo "=== Verifying CUDA ==="
python3.11 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}')"

# Install the package from pyproject.toml (editable mode with all optional deps)
echo ""
echo "=== Installing dmprior from pyproject.toml ==="
pip install -e "$SCRIPT_DIR[full]"

# Install nitorch from source (not on PyPI)
echo ""
echo "=== Installing nitorch from source ==="
pip install git+https://github.com/balbasty/nitorch.git

echo ""
echo "=== Installation complete ==="
echo ""
echo "To activate the environment:"
echo "  source $VENV_DIR/bin/activate"
echo ""
echo "Then run:"
echo "  dmprior --help"
echo "  dmprior sr -i /input -o /output -p /checkpoint.pt -a /affines"
