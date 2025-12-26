# X-VLA Playground

Minimal reproducible environment for testing [X-VLA](https://huggingface.co/docs/lerobot/xvla) (Vision-Language-Action model) with the LeRobot framework.

## 🚀 Quick Start (3 commands)

```bash
# 1. Install dependencies
./setup.sh

# 2. Run smoke test with inference
python test_xvla.py

# 3. Or test with Bridge dataset (requires TensorFlow)
uv pip install -e ".[tfrecord]"
python test_xvla.py --tfrecord https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/bridge_dataset-train.tfrecord-00000-of-01024
```

## Prerequisites

- **Python 3.9 - 3.11** (required)
- **[uv](https://github.com/astral-sh/uv)** package manager
- **CUDA 12.1** (optional, for GPU acceleration)

### Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## Installation

### Option 1: Automated Setup (Recommended)

```bash
./setup.sh
```

This will:
- Check for uv installation
- Install all dependencies (PyTorch, LeRobot with X-VLA, etc.)
- Set up the virtual environment in `.venv/`

### Option 2: Manual Installation

```bash
# Install core dependencies
uv pip install -e .

# Verify installation
python -c "from lerobot.policies.xvla.modeling_xvla import XVLAPolicy; print('✓ X-VLA import OK')"

# (Optional) Pre-download the model (~3GB)
python -c "from lerobot.policies.xvla import XVLAInference; XVLAInference.from_pretrained('lerobot/xvla-base')"
```

## What Gets Installed?

- **PyTorch** 2.2.0+ with CUDA 12.1 support
- **LeRobot** with X-VLA extra from git HEAD
- **X-VLA model** dependencies (transformers, diffusers, etc.)

## 🧪 Testing & Running Inference

### 1. Quick Import Test

Verify X-VLA can be imported:

```bash
python -c "from lerobot.policies.xvla.modeling_xvla import XVLAPolicy; print('✓ X-VLA import OK')"
```

Expected output: `✓ X-VLA import OK`

### 2. Full Smoke Test (Recommended)

Runs complete inference pipeline:

```bash
python test_xvla.py
```

This will:
1. ✓ Import X-VLA components
2. ✓ Download xvla-base checkpoint (~3GB, cached)
3. ✓ Load sample data from LeRobot dataset
4. ✓ Run inference to predict actions
5. ✓ Report timing and results

**Expected time:** ~30 seconds (after initial model download)

### 3. Custom Smoke Test Options

```bash
# Test with specific checkpoint
python test_xvla.py --checkpoint lerobot/xvla-base

# Test with different dataset
python test_xvla.py --dataset lerobot/droid_real_shiny

# Test with GPU
python test_xvla.py --device cuda

# Combine options
python test_xvla.py --checkpoint lerobot/xvla-base --device cuda --num-samples 3
```

### 4. Bridge Dataset (TFRecord Format)

The Bridge dataset from Berkeley uses TFRecord format. To use it:

**Step 1: Install TensorFlow**
```bash
uv pip install -e ".[tfrecord]"
```

**Step 2: Run inference with Bridge dataset**
```bash
# From URL (recommended for testing)
python test_xvla.py --tfrecord https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/bridge_dataset-train.tfrecord-00000-of-01024

# From local file
python test_xvla.py --tfrecord /path/to/bridge_dataset.tfrecord

# With additional options
python test_xvla.py \
  --tfrecord https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/bridge_dataset-train.tfrecord-00000-of-01024 \
  --device cuda \
  --num-samples 5
```

The `tfrecord_loader.py` module automatically converts Bridge format to LeRobot format.

## 📁 Project Structure

```
xvla-playground/
├── pyproject.toml         # Project config & dependencies
├── setup.sh               # Automated setup script
├── test_xvla.py          # Comprehensive smoke test
├── tfrecord_loader.py    # Bridge dataset loader
├── README.md             # This file
└── .venv/                # Virtual environment (auto-created)
```

## 🔧 Optional Dependencies

### Simulation & Evaluation (LIBERO, MuJoCo)
```bash
uv pip install -e ".[sim]"
```

### Development Tools (pytest, black, ruff)
```bash
uv pip install -e ".[dev]"
```

### TFRecord Support (for Bridge dataset)
```bash
uv pip install -e ".[tfrecord]"
```

## 📊 Quick Commands

| Command | Description |
|---------|-------------|
| `python -c "from lerobot.policies.xvla import XVLAInference; print('✓ OK')"` | Quick import test |
| `python test_xvla.py` | Full inference smoke test |
| `python test_xvla.py --help` | See all options |

## 🎯 Example Workflows

### Workflow 1: Quick Validation
```bash
./setup.sh
python -c "from lerobot.policies.xvla import XVLAInference; print('✓ OK')"
python test_xvla.py
```

### Workflow 2: Test with Bridge Dataset
```bash
./setup.sh
uv pip install -e ".[tfrecord]"
python test_xvla.py --tfrecord https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/bridge_dataset-train.tfrecord-00000-of-01024
```

### Workflow 3: GPU Inference
```bash
./setup.sh
python test_xvla.py --device cuda --num-samples 10
```

## 📝 Notes

- **X-VLA extra** is only in git HEAD (as of Dec 2025)
- **CUDA 12.1** wheels used by default (configurable in `pyproject.toml`)
- **Virtual environment** kept in `.venv/` for reproducibility
- **Model cache** stored in `~/.cache/huggingface/hub/`

## 🐛 Troubleshooting

### Import errors
```bash
# Make sure you're using Python 3.9-3.11
python --version

# Reinstall dependencies
rm -rf .venv
./setup.sh
```

### uv not found
```bash
# Update uv
uv self update

# Or reinstall
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### CUDA errors
```bash
# Check CUDA availability
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

# Use CPU instead
python test_xvla.py --device cpu
```

### Dataset loading fails
```bash
# Some datasets may require authentication
huggingface-cli login

# Or use synthetic data (automatic fallback)
```

### TFRecord errors
```bash
# Make sure TensorFlow is installed
uv pip install -e ".[tfrecord]"

# Check TensorFlow installation
python -c "import tensorflow as tf; print(tf.__version__)"
```

## 🔗 Resources

- [X-VLA Documentation](https://huggingface.co/docs/lerobot/xvla)
- [LeRobot GitHub](https://github.com/huggingface/lerobot)
- [X-VLA Paper](https://arxiv.org/abs/2510.10274)
- [Bridge Dataset](https://rail.eecs.berkeley.edu/datasets/bridge.html)

## 📄 License

Apache 2.0 (follows LeRobot licensing)
