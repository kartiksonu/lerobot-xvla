#!/bin/bash
set -euo pipefail

# X-VLA Playground Setup
# Uses uv for hermetic Python and dependency management

echo "=========================================="
echo "X-VLA Playground Setup"
echo "=========================================="

# Check uv
if ! command -v uv &> /dev/null; then
    echo "Error: uv not found. Install: curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi
echo "[OK] uv $(uv --version | head -1)"

# Sync dependencies from lockfile (creates venv, installs Python 3.11)
echo ""
echo "Installing dependencies from uv.lock..."
uv sync

# Verify
echo ""
echo "Verifying installation..."
uv run python -c "
import torch
from lerobot.policies.xvla.modeling_xvla import XVLAPolicy
print(f'  torch:   {torch.__version__}')
print(f'  CUDA:    {torch.cuda.is_available()}')
print(f'  X-VLA:   OK')
"

echo ""
echo "=========================================="
echo "Setup complete!"
echo "=========================================="
echo ""
echo "Usage:"
echo "  source .venv/bin/activate"
echo "  uv pip install -e '.[tfrecord]'  # for Bridge dataset"
echo "  python test_xvla.py --checkpoint lerobot/xvla-widowx --device cuda"
echo ""
echo "Note: Default uses CUDA 12.4 wheels. For other CUDA versions:"
echo "  UV_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu121 uv sync"
echo ""
