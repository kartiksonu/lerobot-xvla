# X-VLA Playground

Minimal reproducible environment for testing [X-VLA](https://huggingface.co/docs/lerobot/xvla) with the Bridge dataset.

## Quick Start

```bash
# Install (requires uv: curl -LsSf https://astral.sh/uv/install.sh | sh)
./setup.sh

# Run smoke test
source .venv/bin/activate
python test_xvla.py --episode 0 --device cuda
```

## Usage

```bash
# Test different episodes (0-1023)
python test_xvla.py --episode 42
python test_xvla.py --episode 100 --device cuda

# CPU-only
python test_xvla.py --episode 0 --device cpu

# Custom TFRecord URL
python test_xvla.py --tfrecord /path/to/custom.tfrecord

# All options
python test_xvla.py --help
```

## What It Does

1. Loads Bridge dataset episode from TFRecord
2. Runs X-VLA (xvla-widowx) inference
3. Converts ee6d (20D) → Bridge (7D) format
4. Converts absolute positions → delta actions
5. Generates comparison visualizations

## Key Discovery

**X-VLA outputs ABSOLUTE positions**, but Bridge ground truth contains **DELTA actions**.

The script handles this conversion automatically:
- Position: `delta[i] = pos[i] - pos[i-1]`
- Rotation: `delta[i] = rpy[i] - rpy[i-1]`

Results after conversion:
- Position Error: 0.0128
- Correlation: 0.74
- Scale Ratio: 0.82x

## Output

```
smoke_test_output/
└── [episode]/
    ├── action_comparison.png   # Position & rotation comparison
    ├── trajectory_3d.png       # 3D trajectory plot
    ├── gripper_comparison.png  # Gripper commands
    ├── trajectory.gif          # Animated visualization
    └── statistics.txt          # Error metrics
```

## Project Structure

```
├── test_xvla.py             # Main smoke test
├── visualize_xvla.py        # Visualization & ee6d→Bridge conversion
├── bridge_dataset_loader.py # Bridge TFRecord loader
├── setup.sh                 # Setup script (runs uv sync)
├── pyproject.toml           # Dependencies (pinned lerobot commit)
└── uv.lock                  # Locked versions
```

## CUDA Versions

Default: CUDA 12.4. For other versions:
```bash
UV_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu121 uv sync  # CUDA 12.1
UV_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu118 uv sync  # CUDA 11.8
UV_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu uv sync    # CPU only
```

## Resources

- [X-VLA Documentation](https://huggingface.co/docs/lerobot/xvla)
- [Bridge Dataset](https://rail.eecs.berkeley.edu/datasets/bridge.html)
- [LeRobot GitHub](https://github.com/huggingface/lerobot)
