#!/bin/bash
set -e

echo "Setting up X-VLA playground..."

# Check if uv is installed
if ! command -v uv &> /dev/null; then
    echo "Error: uv is not installed. Please install it first:"
    echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi

# Install dependencies using uv
echo "Installing dependencies with uv..."
uv pip install -e .

echo ""
echo "Setup complete! The lerobot package with xvla extra has been installed."
echo ""
echo "To verify the installation, you can run:"
echo "  uv run test-import"
echo ""
echo "To download the X-VLA base model:"
echo "  uv run download-base"
