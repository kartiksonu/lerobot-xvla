# X-VLA Playground

Minimal reproducible environment for X-VLA with uv package manager.

## Prerequisites

- Python 3.9 - 3.11
- [uv](https://github.com/astral-sh/uv) package manager

Install uv if you haven't already:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## Quick Start

### Option 1: Using the setup script (Recommended)

```bash
./setup.sh
```

### Option 2: Manual installation

```bash
# Install dependencies
uv pip install -e .

# Verify installation
uv run test-import

# Download X-VLA base model (optional)
uv run download-base
```

## What gets installed?

This project installs:
- PyTorch with CUDA 12.1 support
- LeRobot with X-VLA extra from the latest git HEAD
- Additional dependencies required for X-VLA

## Project Structure

- `pyproject.toml` - Project configuration and dependencies
- `setup.sh` - Automated setup script
- `test_xvla.py` - Comprehensive smoke test for X-VLA
- `tfrecord_loader.py` - TFRecord dataset loader (Bridge dataset support)
- `.venv/` - Virtual environment (created automatically)

## Testing the Installation

### Quick Import Test

Verify that X-VLA can be imported:

```bash
uv run test-import
```

You should see "✓ X-VLA import OK" if the installation was successful.

### Comprehensive Smoke Test

Run the full smoke test that loads the model, downloads sample data, and runs inference:

```bash
uv run smoke-test
```

Or with custom options:

```bash
python test_xvla.py --checkpoint lerobot/xvla-base --dataset lerobot/droid_real_shiny
```

The smoke test will:
1. Import X-VLA components
2. Download and load the xvla-base checkpoint (~3GB)
3. Load sample images from a pre-training dataset
4. Run inference to predict actions
5. Report timing and success information

You should see output within 30 seconds (after initial download).

### Using Bridge Dataset (TFRecord)

To test with the Bridge dataset from Berkeley, first install TensorFlow:

```bash
uv pip install -e ".[tfrecord]"
```

Then run the smoke test with the Bridge dataset URL:

```bash
python test_xvla.py --tfrecord https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/bridge_dataset-train.tfrecord-00000-of-01024
```

Or with a local TFRecord file:

```bash
python test_xvla.py --tfrecord /path/to/bridge_dataset.tfrecord
```

The `tfrecord_loader.py` module handles conversion from TFRecord format to LeRobot-compatible format automatically.

## Optional Dependencies

### Simulation & Evaluation
```bash
uv pip install -e ".[sim]"
```

### Development Tools
```bash
uv pip install -e ".[dev]"
```

### TFRecord Support (for Bridge Dataset)
```bash
uv pip install -e ".[tfrecord]"
```

This installs TensorFlow to enable loading data from TFRecord files, such as the Bridge dataset.

## Notes

- The X-VLA extra is only available in the git HEAD version of lerobot (as of Dec 2025)
- CUDA 12.1 wheels are used by default (see pyproject.toml for configuration)
- Virtual environment is kept inside the repo at `.venv/`

## Troubleshooting

If you encounter issues:

1. Make sure you're using Python 3.9-3.11
2. Ensure uv is up to date: `uv self update`
3. Try removing the virtual environment and reinstalling: `rm -rf .venv && ./setup.sh`
