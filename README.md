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
- `.venv/` - Virtual environment (created automatically)

## Testing the Installation

After installation, verify that X-VLA can be imported:

```bash
uv run test-import
```

You should see "OK" if the installation was successful.

## Optional Dependencies

### Simulation & Evaluation
```bash
uv pip install -e ".[sim]"
```

### Development Tools
```bash
uv pip install -e ".[dev]"
```

## Notes

- The X-VLA extra is only available in the git HEAD version of lerobot (as of Dec 2025)
- CUDA 12.1 wheels are used by default (see pyproject.toml for configuration)
- Virtual environment is kept inside the repo at `.venv/`

## Troubleshooting

If you encounter issues:

1. Make sure you're using Python 3.9-3.11
2. Ensure uv is up to date: `uv self update`
3. Try removing the virtual environment and reinstalling: `rm -rf .venv && ./setup.sh`
