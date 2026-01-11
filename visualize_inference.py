#!/usr/bin/env python3
"""
Visualization Script for X-VLA Inference Data
==============================================

Generates plots from saved inference_data.npz files.

KEY ADJUSTMENTS FROM RAW DATA:
------------------------------
1. GT TRAJECTORY:
   - RAW: gt_actions are DELTA actions (small per-step changes)
   - WRONG: cumsum(gt_actions) starts at [0,0,0] - not actual robot position!
   - CORRECT: Use gt_states[:, :3] which contains ACTUAL robot positions

2. X-VLA PREDICTIONS:
   - X-VLA outputs ABSOLUTE end-effector positions (not deltas)
   - Action chunk [A_0, A_1, ..., A_29] = trajectory of target positions
   - A_i means "robot should be at position A_i at timestep i"
   - Plot directly - no conversion needed

3. COORDINATE FRAMES:
   - Bridge dataset: X-VLA trained on this, predictions align with gt_states
   - LeRobot SO101: Different coordinate frame, expect ~6cm offset from Bridge

Usage:
    python visualize_inference.py inference_data.npz
    python visualize_inference.py inference_data.npz --output-dir custom_output/
"""

import argparse
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


# =============================================================================
# DATA LOADING
# =============================================================================

@dataclass
class InferenceData:
    """Container for loaded inference data."""
    # Metadata
    instruction: str
    num_frames: int
    num_queries: int
    chunk_size: int

    # Ground truth
    gt_actions: np.ndarray      # [N, 7] - DELTA actions
    gt_states: np.ndarray       # [N, 7] - ABSOLUTE robot positions (use this!)

    # Predictions
    all_chunks: np.ndarray      # [N, num_queries, chunk_size, 7] - ABSOLUTE positions


def load_inference_data(npz_path: Path) -> InferenceData:
    """
    Load inference data from .npz file.

    Expected keys:
        - gt_actions: [N, 7] delta actions
        - gt_states: [N, 7] absolute robot state (XYZ + RPY + gripper)
        - all_chunks: [N, num_queries, chunk_size, 7] predicted action chunks
        - instruction: task description string
    """
    data = np.load(npz_path, allow_pickle=True)

    gt_states = data['gt_states']
    all_chunks = data['all_chunks']

    return InferenceData(
        instruction=str(data['instruction']) if 'instruction' in data else "unknown task",
        num_frames=gt_states.shape[0],
        num_queries=all_chunks.shape[1],
        chunk_size=all_chunks.shape[2],
        gt_actions=data['gt_actions'],
        gt_states=gt_states,
        all_chunks=all_chunks,
    )


# =============================================================================
# MAIN VISUALIZATION: ALL FRAMES CHUNK VS GT
# =============================================================================

def plot_all_frames_chunk_vs_gt(
    data: InferenceData,
    output_path: Path,
    num_queries_to_plot: int = 10,
    title_suffix: str = ""
):
    """
    Generate grid visualization of action chunks vs GT trajectory.

    For each frame:
        - Left: 3D view
        - Right: XY top-down view

    Shows:
        - Rainbow trajectories: Predicted 30-step action chunks (absolute positions)
        - Black line: Full GT trajectory (from gt_states, NOT cumsum of deltas!)
        - Blue line: GT future trajectory from current position
        - Green star: START position
        - Red square: GOAL position
        - Black dot: Current GT position

    CRITICAL ADJUSTMENT:
        GT trajectory = gt_states[:, :3]  (actual robot positions)
        NOT cumsum(gt_actions) which would start at [0,0,0]!
    """
    print(f"  Generating {output_path.name}...")

    num_frames = data.num_frames
    chunk_size = data.chunk_size

    # =========================================================================
    # ADJUSTMENT 1: Use gt_states for GT trajectory (NOT cumsum of deltas!)
    # =========================================================================
    # WRONG:  gt_trajectory = np.cumsum(data.gt_actions[:, :3], axis=0)
    # RIGHT:  gt_trajectory = data.gt_states[:, :3]
    gt_trajectory = data.gt_states[:, :3]  # Actual robot XYZ positions

    START = gt_trajectory[0]
    GOAL = gt_trajectory[-1]

    print(f"    GT trajectory: {num_frames} points")
    print(f"    GT X range: [{gt_trajectory[:,0].min():.3f}, {gt_trajectory[:,0].max():.3f}]")
    print(f"    Pred X range: [{data.all_chunks[:,:,:,0].min():.3f}, {data.all_chunks[:,:,:,0].max():.3f}]")

    # =========================================================================
    # ADJUSTMENT 2: X-VLA predictions are ABSOLUTE positions
    # =========================================================================
    # No conversion needed - plot all_chunks directly
    # Each chunk[frame, query, :, :3] is a 30-step trajectory of absolute positions

    # Setup colors for queries
    query_colors = plt.cm.rainbow(np.linspace(0, 1, num_queries_to_plot))

    # Grid layout: 4 frames per row, 2 subplots (3D + XY) per frame
    cols = 8
    rows = (num_frames + 3) // 4

    fig = plt.figure(figsize=(24, 4 * rows))
    fig.suptitle(
        f'Action Chunks vs GT Trajectory{title_suffix}\n'
        f'{num_queries_to_plot} queries × {chunk_size} steps per frame | "{data.instruction}"\n'
        f'★ START (green) | ■ GOAL (red) | ● Current (black) | Blue = GT future',
        fontsize=12
    )

    for frame_idx in range(num_frames):
        row = frame_idx // 4
        col_base = (frame_idx % 4) * 2
        gt_pos = gt_trajectory[frame_idx]

        # ===== 3D PLOT =====
        ax3d = fig.add_subplot(rows, cols, row * cols + col_base + 1, projection='3d')

        for q in range(num_queries_to_plot):
            # Get the 30-step chunk (already absolute positions)
            chunk = data.all_chunks[frame_idx, q, :, :3]  # [30, 3]

            # Plot the full predicted trajectory
            ax3d.plot(chunk[:, 0], chunk[:, 1], chunk[:, 2],
                      color=query_colors[q], alpha=0.5, linewidth=0.8)

        # Full GT trajectory (thin gray)
        ax3d.plot(gt_trajectory[:, 0], gt_trajectory[:, 1], gt_trajectory[:, 2],
                  'k-', linewidth=1, alpha=0.4)

        # START marker (green star)
        ax3d.scatter(*START, c='lime', s=150, marker='*',
                     edgecolors='black', linewidths=1, zorder=15)

        # GOAL marker (red square)
        ax3d.scatter(*GOAL, c='red', s=100, marker='s',
                     edgecolors='black', linewidths=1, zorder=15)

        # Current position (black circle)
        ax3d.scatter(*gt_pos, c='black', s=60, marker='o',
                     edgecolors='white', linewidths=1.5, zorder=10)

        # GT future trajectory (thick blue)
        future_end = min(frame_idx + chunk_size, num_frames)
        if future_end > frame_idx:
            ax3d.plot(gt_trajectory[frame_idx:future_end, 0],
                      gt_trajectory[frame_idx:future_end, 1],
                      gt_trajectory[frame_idx:future_end, 2],
                      'b-', linewidth=2.5, alpha=0.8)

        ax3d.set_title(f'F{frame_idx} 3D', fontsize=8)
        ax3d.tick_params(labelsize=6)

        # ===== 2D XY PLOT =====
        ax2d = fig.add_subplot(rows, cols, row * cols + col_base + 2)

        for q in range(num_queries_to_plot):
            chunk = data.all_chunks[frame_idx, q, :, :3]
            ax2d.plot(chunk[:, 0], chunk[:, 1],
                      color=query_colors[q], alpha=0.5, linewidth=0.8)

        ax2d.plot(gt_trajectory[:, 0], gt_trajectory[:, 1], 'k-', linewidth=1, alpha=0.4)

        ax2d.scatter(START[0], START[1], c='lime', s=150, marker='*',
                     edgecolors='black', linewidths=1, zorder=15)
        ax2d.scatter(GOAL[0], GOAL[1], c='red', s=100, marker='s',
                     edgecolors='black', linewidths=1, zorder=15)
        ax2d.scatter(gt_pos[0], gt_pos[1], c='black', s=60, marker='o',
                     edgecolors='white', linewidths=1.5, zorder=10)

        if future_end > frame_idx:
            ax2d.plot(gt_trajectory[frame_idx:future_end, 0],
                      gt_trajectory[frame_idx:future_end, 1],
                      'b-', linewidth=2.5, alpha=0.8)

        ax2d.set_title(f'F{frame_idx} XY', fontsize=8)
        ax2d.tick_params(labelsize=6)
        ax2d.set_aspect('equal')
        ax2d.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {output_path}")


def plot_summary(data: InferenceData, output_path: Path):
    """
    Generate a single-page summary plot showing:
    - 3D trajectory comparison
    - XY top-down view
    - Statistics
    """
    print(f"  Generating {output_path.name}...")

    gt_trajectory = data.gt_states[:, :3]

    # Compute mean prediction trajectory (first action of each chunk)
    mean_pred = np.mean(data.all_chunks[:, :, 0, :3], axis=1)  # [N, 3]

    fig = plt.figure(figsize=(16, 6))

    # 3D plot
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.plot(gt_trajectory[:, 0], gt_trajectory[:, 1], gt_trajectory[:, 2],
             'b-', linewidth=2, label='GT')
    ax1.plot(mean_pred[:, 0], mean_pred[:, 1], mean_pred[:, 2],
             'r--', linewidth=2, label='Pred (mean)')
    ax1.scatter(*gt_trajectory[0], c='lime', s=200, marker='*', label='Start')
    ax1.scatter(*gt_trajectory[-1], c='blue', s=100, marker='o', label='GT End')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.set_title('3D Trajectory')
    ax1.legend(fontsize=8)

    # XY plot
    ax2 = fig.add_subplot(132)
    ax2.plot(gt_trajectory[:, 0], gt_trajectory[:, 1], 'b-', linewidth=2, label='GT')
    ax2.plot(mean_pred[:, 0], mean_pred[:, 1], 'r--', linewidth=2, label='Pred')
    ax2.scatter(gt_trajectory[0, 0], gt_trajectory[0, 1], c='lime', s=200, marker='*')
    ax2.scatter(gt_trajectory[-1, 0], gt_trajectory[-1, 1], c='blue', s=100, marker='o')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_title('Top-Down View (XY)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect('equal')

    # Statistics
    ax3 = fig.add_subplot(133)
    ax3.axis('off')

    # Compute errors
    position_diff = mean_pred - gt_trajectory
    rmse = np.sqrt(np.mean(position_diff**2, axis=0))
    mean_offset = np.mean(position_diff, axis=0)

    stats_text = f"""
INFERENCE SUMMARY
=================

Task: {data.instruction}

Data Shape:
  Frames: {data.num_frames}
  Queries: {data.num_queries}
  Chunk size: {data.chunk_size}

GT Trajectory Range:
  X: [{gt_trajectory[:,0].min():.4f}, {gt_trajectory[:,0].max():.4f}]
  Y: [{gt_trajectory[:,1].min():.4f}, {gt_trajectory[:,1].max():.4f}]
  Z: [{gt_trajectory[:,2].min():.4f}, {gt_trajectory[:,2].max():.4f}]

Prediction Range:
  X: [{mean_pred[:,0].min():.4f}, {mean_pred[:,0].max():.4f}]
  Y: [{mean_pred[:,1].min():.4f}, {mean_pred[:,1].max():.4f}]
  Z: [{mean_pred[:,2].min():.4f}, {mean_pred[:,2].max():.4f}]

Error (Pred - GT):
  Mean offset: [{mean_offset[0]:.4f}, {mean_offset[1]:.4f}, {mean_offset[2]:.4f}]
  RMSE: [{rmse[0]:.4f}, {rmse[1]:.4f}, {rmse[2]:.4f}]

NOTES:
  - GT uses gt_states (actual positions)
  - Predictions are absolute EE targets
  - Large offset indicates coordinate frame mismatch
"""
    ax3.text(0.05, 0.95, stats_text, transform=ax3.transAxes,
             fontsize=9, verticalalignment='top', fontfamily='monospace')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {output_path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Visualize X-VLA inference data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python visualize_inference.py inference_data.npz
    python visualize_inference.py inference_data.npz --output-dir plots/

KEY ADJUSTMENTS:
    1. GT trajectory uses gt_states (actual robot positions)
       NOT cumsum(gt_actions) which starts at [0,0,0]

    2. X-VLA predictions are ABSOLUTE positions
       Each action chunk is a trajectory of target EE positions
"""
    )
    parser.add_argument("npz_file", type=str, help="Path to inference_data.npz")
    parser.add_argument("--output-dir", "-o", type=str, default=None,
                        help="Output directory (default: same as input file)")
    parser.add_argument("--queries", "-q", type=int, default=10,
                        help="Number of queries to plot (default: 10)")

    args = parser.parse_args()

    npz_path = Path(args.npz_file)
    if not npz_path.exists():
        print(f"[ERROR] File not found: {npz_path}")
        return 1

    output_dir = Path(args.output_dir) if args.output_dir else npz_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("X-VLA INFERENCE VISUALIZATION")
    print("=" * 70)
    print(f"\n  Input: {npz_path}")
    print(f"  Output: {output_dir}")

    # Load data
    print("\n  Loading data...")
    data = load_inference_data(npz_path)

    print(f"\n  Task: '{data.instruction}'")
    print(f"  Frames: {data.num_frames}")
    print(f"  Queries: {data.num_queries}")
    print(f"  Chunk size: {data.chunk_size}")

    print("\n" + "-" * 70)
    print("ADJUSTMENTS APPLIED:")
    print("-" * 70)
    print("  1. GT trajectory = gt_states[:, :3] (actual robot positions)")
    print("     NOT cumsum(gt_actions) which would start at [0,0,0]")
    print("  2. Predictions plotted directly (already absolute positions)")
    print("-" * 70)

    # Generate plots
    print("\n  Generating plots...")

    plot_all_frames_chunk_vs_gt(
        data,
        output_dir / "all_frames_chunk_vs_gt.png",
        num_queries_to_plot=args.queries
    )

    plot_summary(
        data,
        output_dir / "summary.png"
    )

    print(f"\n{'='*70}")
    print("DONE")
    print(f"{'='*70}")
    print(f"  Outputs saved to: {output_dir}\n")

    return 0


if __name__ == "__main__":
    exit(main())
