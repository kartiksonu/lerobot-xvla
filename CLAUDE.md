# CLAUDE.md

Guidance for Claude Code when working with this repository.

## Project Overview

X-VLA smoke test for Bridge dataset. Uses LeRobot's X-VLA implementation with `lerobot/xvla-widowx` checkpoint.

## Key Insight

**X-VLA outputs ABSOLUTE positions, Bridge GT contains DELTA actions.**

Conversion in `test_xvla.py`:
1. ee6d (20D) → Bridge (7D) via `convert_ee6d_to_bridge()`
2. Absolute → Delta: `delta[i] = pos[i] - pos[i-1]`

## Commands

```bash
# Setup
./setup.sh
source .venv/bin/activate

# Run smoke test (episode 0-1023)
python test_xvla.py --episode 0 --device cuda
python test_xvla.py --episode 42
python test_xvla.py --help
```

## Files

| File | Purpose |
|------|---------|
| `test_xvla.py` | Main smoke test |
| `visualize_xvla.py` | Visualization & ee6d→Bridge conversion |
| `bridge_dataset_loader.py` | Bridge TFRecord loader |
| `pyproject.toml` | Dependencies (pinned lerobot commit) |
| `uv.lock` | Locked versions |

## Data Format

Bridge TFRecord:
- Images: JPEG/PNG bytes
- Actions: 7D deltas [dx, dy, dz, droll, dpitch, dyaw, gripper]
- State: 7D robot joints

X-VLA output (ee6d):
- 20D: [xyz(3), rot6d(6), gripper(1), arm2(10)]

## Reproducibility

- Python 3.11 (managed by uv)
- lerobot pinned to commit `12043b3b5cfd104c7d6201992d761fa39576fb5c`
- All packages locked in `uv.lock`
- Default CUDA 12.4; override: `UV_EXTRA_INDEX_URL=...cu121 uv sync`
