# X-VLA Playground

Minimal reproducible environment for testing [X-VLA](https://huggingface.co/docs/lerobot/xvla) (Vision-Language-Action model) with the LeRobot framework.

## 🚀 Quick Start (3 commands)

```bash
# 1. Install dependencies
./setup.sh

# 2. Activate the virtual environment
source .venv/bin/activate

# 3. Run smoke test with inference
python test_xvla.py
```

**Or test with Bridge dataset:**
```bash
source .venv/bin/activate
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

# Activate the virtual environment
source .venv/bin/activate

# Verify installation
python -c "from lerobot.policies.xvla.modeling_xvla import XVLAPolicy; print('✓ X-VLA import OK')"

# (Optional) Pre-download the model (~3GB)
python -c "from lerobot.policies.xvla.modeling_xvla import XVLAPolicy; XVLAPolicy.from_pretrained('lerobot/xvla-base')"
```

## 🔌 Virtual Environment Usage

### Activating the Virtual Environment

After running `./setup.sh`, activate the virtual environment to run commands directly:

**Linux/macOS:**
```bash
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
.venv\Scripts\Activate.ps1
```

**Windows (CMD):**
```cmd
.venv\Scripts\activate.bat
```

### Running Commands in the Virtual Environment

Once activated, you can run Python commands directly without prefixing with `.venv/bin/python`:

```bash
# With venv activated
python test_xvla.py                    # ✓ Works
python -c "import torch; print(torch.cuda.is_available())"  # ✓ Works

# Without venv activated (requires full path)
.venv/bin/python test_xvla.py          # Also works, but verbose
```

### Deactivating the Virtual Environment

When you're done, deactivate the virtual environment:

```bash
deactivate
```

**Note:** Your shell prompt will show `(.venv)` when the virtual environment is active.

## What Gets Installed?

- **PyTorch** 2.2.0+ with CUDA 12.1 support
- **LeRobot** with X-VLA extra from git HEAD
- **X-VLA model** dependencies (transformers, diffusers, etc.)

## 🧪 Testing & Running Inference

**Important:** Activate the virtual environment first!

```bash
source .venv/bin/activate  # Activate venv
```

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

**Remember to activate the venv first:** `source .venv/bin/activate`

```bash
# Test with specific checkpoint
python test_xvla.py --checkpoint lerobot/xvla-base

# Test with different dataset
python test_xvla.py --dataset lerobot/droid_real_shiny

# Test with GPU
python test_xvla.py --device cuda

# Combine options
python test_xvla.py --checkpoint lerobot/xvla-base --device cuda --num-samples 3

# Get help
python test_xvla.py --help
```

### 4. Bridge Dataset with Visualizations (TFRecord Format)

The Bridge dataset from Berkeley uses TFRecord format. When using TFRecord files, the smoke test automatically generates visualizations similar to OpenVLA's smoke test.

**Step 1: Activate venv and install TensorFlow**
```bash
source .venv/bin/activate
uv pip install -e ".[tfrecord]"
```

**Step 2: Run inference with visualizations**
```bash
# From URL (recommended for testing)
python test_xvla.py --tfrecord https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/bridge_dataset-train.tfrecord-00000-of-01024

# With custom settings
python test_xvla.py \
  --tfrecord https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/bridge_dataset-train.tfrecord-00000-of-01024 \
  --device cuda \
  --max-steps 20 \
  --output-dir ./my_outputs
```

**Generated Visualizations:**
```
smoke_test_output/
└── [episode-name]/
    ├── action_comparison.png     # 2x3 grid: X/Y/Z + Roll/Pitch/Yaw deltas
    ├── trajectory_3d.png         # 3D trajectory with start/end markers
    ├── gripper_comparison.png    # Gripper commands over time
    ├── trajectory.gif            # Animated: 3D traj + camera view
    └── statistics.txt            # Per-step errors and metrics
```

The `tfrecord_loader.py` module automatically converts Bridge format to LeRobot format.

## 📁 Project Structure

```
xvla-playground/
├── pyproject.toml         # Project config & dependencies
├── setup.sh               # Automated setup script
├── test_xvla.py          # Comprehensive smoke test with visualization
├── visualize_xvla.py     # Visualization module (plots & GIFs)
├── tfrecord_loader.py    # Bridge dataset loader (TFRecord support)
├── README.md             # This file
├── .venv/                # Virtual environment (auto-created)
└── smoke_test_output/    # Visualization outputs (auto-created)
    └── [episode-name]/
        ├── action_comparison.png
        ├── trajectory_3d.png
        ├── gripper_comparison.png
        ├── trajectory.gif
        └── statistics.txt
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

**First, activate the venv:** `source .venv/bin/activate`

| Command | Description |
|---------|-------------|
| `python -c "from lerobot.policies.xvla.modeling_xvla import XVLAPolicy; print('✓ OK')"` | Quick import test |
| `python test_xvla.py` | Full inference smoke test |
| `python test_xvla.py --help` | See all options |
| `deactivate` | Exit virtual environment |

## 🎯 Example Workflows

### Workflow 1: Quick Validation
```bash
# Setup and activate
./setup.sh
source .venv/bin/activate

# Test import
python -c "from lerobot.policies.xvla.modeling_xvla import XVLAPolicy; print('✓ OK')"

# Run inference
python test_xvla.py

# Deactivate when done
deactivate
```

### Workflow 2: Test with Bridge Dataset
```bash
# Setup and activate
./setup.sh
source .venv/bin/activate

# Install TFRecord support
uv pip install -e ".[tfrecord]"

# Run with Bridge dataset
python test_xvla.py --tfrecord https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/bridge_dataset-train.tfrecord-00000-of-01024

# Deactivate when done
deactivate
```

### Workflow 3: GPU Inference
```bash
# Setup and activate
./setup.sh
source .venv/bin/activate

# Run GPU inference
python test_xvla.py --device cuda --num-samples 10

# Deactivate when done
deactivate
```

### Workflow 4: Development Session
```bash
# Activate venv (do this once per terminal session)
source .venv/bin/activate

# Now run multiple commands without reactivating
python test_xvla.py --device cpu
python test_xvla.py --num-samples 5
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# Deactivate when completely done
deactivate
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
