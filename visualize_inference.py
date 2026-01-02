#!/usr/bin/env python3
"""
Visualization Script for X-VLA Inference Data
==============================================

Generates plots from saved inference_data.npz files without re-running inference.

Usage:
    python visualize_inference.py inference_data.npz
    python visualize_inference.py inference_data.npz --output-dir custom_output/
    python visualize_inference.py inference_data.npz --plots action trajectory chunk
"""

import argparse
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation
from PIL import Image


# =============================================================================
# DATA LOADING
# =============================================================================

@dataclass
class InferenceData:
    """Container for loaded inference data."""
    # Metadata
    episode_id: str
    instruction: str
    num_frames: int
    original_length: int
    skip_frames: int
    effective_fps: float
    downsampled: bool
    checkpoint: str
    num_queries: int
    chunk_size: int

    # Ground truth
    gt_actions: np.ndarray      # [N, 7]
    gt_states: np.ndarray       # [N, 7]
    images: np.ndarray          # [N, H, W, 3] uint8

    # Predictions
    pred_actions_delta: np.ndarray   # [N, 7]
    pred_actions_abs: np.ndarray     # [N, 7]
    all_queries: np.ndarray          # [N, num_queries, 7]
    all_chunks: np.ndarray           # [N, num_queries, chunk_size, 7]


def load_inference_data(npz_path: Path) -> InferenceData:
    """Load inference data from .npz file."""
    data = np.load(npz_path, allow_pickle=True)

    return InferenceData(
        episode_id=str(data['episode_id']),
        instruction=str(data['instruction']),
        num_frames=int(data['num_frames']),
        original_length=int(data['original_length']),
        skip_frames=int(data['skip_frames']),
        effective_fps=float(data['effective_fps']),
        downsampled=bool(data['downsampled']),
        checkpoint=str(data['checkpoint']),
        num_queries=int(data['num_queries']),
        chunk_size=int(data['chunk_size']),
        gt_actions=data['gt_actions'],
        gt_states=data['gt_states'],
        images=data['images'],
        pred_actions_delta=data['pred_actions_delta'],
        pred_actions_abs=data['pred_actions_abs'],
        all_queries=data['all_queries'],
        all_chunks=data['all_chunks'],
    )


# =============================================================================
# VISUALIZATION HELPERS
# =============================================================================

def get_alpha_linewidth(num_queries: int):
    """Get appropriate alpha and linewidth for number of queries."""
    if num_queries <= 10:
        return 0.5, 1.5
    elif num_queries <= 30:
        return 0.25, 1.2
    elif num_queries <= 50:
        return 0.15, 1.0
    elif num_queries <= 100:
        return 0.10, 0.8
    else:
        return max(0.05, 5.0 / num_queries), 0.6


# =============================================================================
# PLOT FUNCTIONS
# =============================================================================

def plot_action_comparison(data: InferenceData, output_dir: Path):
    """Plot GT vs predicted actions for each dimension."""
    print("  Generating action_comparison.png...")

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    title = f"Action Comparison: '{data.instruction}'\n"
    title += f"Episode: {data.episode_id} | {data.num_frames} steps @ {data.effective_fps:.1f} Hz"
    fig.suptitle(title, fontsize=11)

    gt = data.gt_actions
    pred = data.pred_actions_delta

    for i, (label, color) in enumerate(zip(['X', 'Y', 'Z'], ['r', 'g', 'b'])):
        axes[0, i].plot(gt[:, i], f'{color}-', label='Ground Truth', linewidth=2)
        axes[0, i].plot(pred[:, i], f'{color}--', label='Predicted', linewidth=2)
        axes[0, i].set_xlabel('Step')
        axes[0, i].set_ylabel(f'{label} Delta (m)')
        axes[0, i].set_title(f'Position {label}')
        axes[0, i].legend()
        axes[0, i].grid(True, alpha=0.3)

    for i, (label, color) in enumerate(zip(['Roll', 'Pitch', 'Yaw'], ['r', 'g', 'b'])):
        axes[1, i].plot(gt[:, i+3], f'{color}-', label='Ground Truth', linewidth=2)
        axes[1, i].plot(pred[:, i+3], f'{color}--', label='Predicted', linewidth=2)
        axes[1, i].set_xlabel('Step')
        axes[1, i].set_ylabel(f'{label} Delta (rad)')
        axes[1, i].set_title(f'Rotation {label}')
        axes[1, i].legend()
        axes[1, i].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'action_comparison.png', dpi=150)
    plt.close()


def plot_trajectory_3d(data: InferenceData, output_dir: Path):
    """Plot 3D trajectory comparison."""
    print("  Generating trajectory_3d.png...")

    gt_positions = np.cumsum(data.gt_actions[:, :3], axis=0)
    pred_positions = np.cumsum(data.pred_actions_delta[:, :3], axis=0)
    pred_positions = pred_positions - pred_positions[0] + gt_positions[0]

    fig = plt.figure(figsize=(12, 5))

    ax1 = fig.add_subplot(121, projection='3d')
    ax1.plot(gt_positions[:, 0], gt_positions[:, 1], gt_positions[:, 2],
             'b-', linewidth=2, label='Ground Truth')
    ax1.plot(pred_positions[:, 0], pred_positions[:, 1], pred_positions[:, 2],
             'r--', linewidth=2, label='Predicted')
    ax1.scatter(*gt_positions[0], c='green', s=150, marker='*', label='Start')
    ax1.scatter(*gt_positions[-1], c='blue', s=100, marker='o', label='GT End')
    ax1.scatter(*pred_positions[-1], c='red', s=100, marker='^', label='Pred End')
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Z (m)')
    ax1.set_title(f'3D Trajectory\n"{data.instruction}"')
    ax1.legend(fontsize=8)

    ax2 = fig.add_subplot(122)
    ax2.plot(gt_positions[:, 0], gt_positions[:, 1], 'b-', linewidth=2, label='GT')
    ax2.plot(pred_positions[:, 0], pred_positions[:, 1], 'r--', linewidth=2, label='Pred')
    ax2.scatter(gt_positions[0, 0], gt_positions[0, 1], c='green', s=150, marker='*')
    ax2.scatter(gt_positions[-1, 0], gt_positions[-1, 1], c='blue', s=100, marker='o')
    ax2.scatter(pred_positions[-1, 0], pred_positions[-1, 1], c='red', s=100, marker='^')
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_title('Top-Down View (X-Y)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect('equal')

    plt.tight_layout()
    plt.savefig(output_dir / 'trajectory_3d.png', dpi=150)
    plt.close()


def plot_gripper(data: InferenceData, output_dir: Path):
    """Plot gripper comparison."""
    print("  Generating gripper_comparison.png...")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(data.gt_actions[:, 6], 'b-', label='Ground Truth', linewidth=2, marker='o', markersize=3)
    ax.plot(data.pred_actions_delta[:, 6], 'r--', label='Predicted', linewidth=2, marker='^', markersize=3)
    ax.axhline(y=0.5, color='gray', linestyle=':', label='Open/Close threshold')
    ax.set_xlabel('Step')
    ax.set_ylabel('Gripper Value')
    ax.set_title(f"Gripper Command\n'{data.instruction}'")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.1, 1.1)

    plt.tight_layout()
    plt.savefig(output_dir / 'gripper_comparison.png', dpi=150)
    plt.close()


def plot_action_distribution(data: InferenceData, output_dir: Path):
    """Plot action distribution across all queries."""
    if data.num_queries <= 1:
        print("  Skipping action_distribution.png (only 1 query)")
        return

    print(f"  Generating action_distribution.png ({data.num_queries} queries)...")

    alpha, lw = get_alpha_linewidth(data.num_queries)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    title = f"Action Distribution: '{data.instruction}'\n"
    title += f"{data.num_queries} queries per frame | alpha={alpha:.2f}"
    fig.suptitle(title, fontsize=11)

    gt = data.gt_actions
    pred = data.pred_actions_delta
    queries = data.all_queries

    for dim_idx, (label, color) in enumerate(zip(['X', 'Y', 'Z'], ['r', 'g', 'b'])):
        ax = axes[0, dim_idx]
        for q in range(data.num_queries):
            ax.plot(queries[:, q, dim_idx], color=color, alpha=alpha, linewidth=lw)
        ax.plot(gt[:, dim_idx], 'k-', linewidth=2.5, label='GT')
        ax.plot(pred[:, dim_idx], color=color, linestyle='--', linewidth=2, label='Pred (mean)')
        ax.set_xlabel('Step')
        ax.set_ylabel(f'{label} Delta (m)')
        ax.set_title(f'Position {label}')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    for dim_idx, (label, color) in enumerate(zip(['Roll', 'Pitch', 'Yaw'], ['r', 'g', 'b'])):
        ax = axes[1, dim_idx]
        for q in range(data.num_queries):
            ax.plot(queries[:, q, dim_idx + 3], color=color, alpha=alpha, linewidth=lw)
        ax.plot(gt[:, dim_idx + 3], 'k-', linewidth=2.5, label='GT')
        ax.plot(pred[:, dim_idx + 3], color=color, linestyle='--', linewidth=2, label='Pred (mean)')
        ax.set_xlabel('Step')
        ax.set_ylabel(f'{label} Delta (rad)')
        ax.set_title(f'Rotation {label}')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'action_distribution.png', dpi=150)
    plt.close()


def plot_trajectory_cloud(data: InferenceData, output_dir: Path):
    """Plot trajectory cloud from all queries."""
    if data.num_queries <= 1:
        print("  Skipping trajectory_cloud.png (only 1 query)")
        return

    print(f"  Generating trajectory_cloud.png ({data.num_queries} queries)...")

    alpha, lw = get_alpha_linewidth(data.num_queries)

    gt_positions = np.cumsum(data.gt_actions[:, :3], axis=0)
    pred_positions = np.cumsum(data.pred_actions_delta[:, :3], axis=0)
    pred_positions = pred_positions - pred_positions[0] + gt_positions[0]

    # Compute all query trajectories
    all_trajectories = []
    for q in range(data.num_queries):
        query_pos = np.cumsum(data.all_queries[:, q, :3], axis=0)
        query_pos = query_pos - query_pos[0] + gt_positions[0]
        all_trajectories.append(query_pos)
    all_trajectories = np.array(all_trajectories)

    fig = plt.figure(figsize=(14, 6))

    ax1 = fig.add_subplot(121, projection='3d')
    for q in range(data.num_queries):
        ax1.plot(all_trajectories[q, :, 0], all_trajectories[q, :, 1],
                 all_trajectories[q, :, 2], 'r-', alpha=alpha, linewidth=lw)
    ax1.plot(gt_positions[:, 0], gt_positions[:, 1], gt_positions[:, 2],
             'b-', linewidth=3, label='GT')
    ax1.plot(pred_positions[:, 0], pred_positions[:, 1], pred_positions[:, 2],
             'r--', linewidth=2, label='Pred (mean)')
    ax1.scatter(*gt_positions[0], c='green', s=200, marker='*', label='Start')
    ax1.scatter(*gt_positions[-1], c='blue', s=100, marker='o', label='GT End')
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Z (m)')
    ax1.set_title(f'Trajectory Cloud ({data.num_queries} samples)\n"{data.instruction}"')
    ax1.legend(fontsize=8)

    ax2 = fig.add_subplot(122)
    for q in range(data.num_queries):
        ax2.plot(all_trajectories[q, :, 0], all_trajectories[q, :, 1],
                 'r-', alpha=alpha, linewidth=lw)
    ax2.plot(gt_positions[:, 0], gt_positions[:, 1], 'b-', linewidth=3, label='GT')
    ax2.plot(pred_positions[:, 0], pred_positions[:, 1], 'r--', linewidth=2, label='Pred (mean)')
    ax2.scatter(gt_positions[0, 0], gt_positions[0, 1], c='green', s=200, marker='*')
    ax2.scatter(gt_positions[-1, 0], gt_positions[-1, 1], c='blue', s=100, marker='o')
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_title(f'Top-Down View ({data.num_queries} samples)')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect('equal')

    plt.tight_layout()
    plt.savefig(output_dir / 'trajectory_cloud.png', dpi=150)
    plt.close()


def plot_action_chunk_horizon(data: InferenceData, output_dir: Path):
    """Plot predicted action chunks showing the 30-step horizon."""
    if data.chunk_size <= 1:
        print("  Skipping action_chunk_horizon.png (no chunk data)")
        return

    print(f"  Generating action_chunk_horizon.png (chunk_size={data.chunk_size})...")

    num_steps = data.num_frames

    # Select key frames
    key_frames = sorted(set([
        0, num_steps // 4, num_steps // 2, 3 * num_steps // 4, num_steps - 1
    ]))

    # Mean chunks across queries
    mean_chunks = np.mean(data.all_chunks, axis=1)  # [N, chunk_size, 7]

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f"Action Chunk Horizon (chunk_size={data.chunk_size})\n'{data.instruction}'", fontsize=12)

    colors = plt.cm.viridis(np.linspace(0, 1, len(key_frames)))

    for dim_idx, (label, ax) in enumerate(zip(['X', 'Y', 'Z'], axes[0])):
        for color_idx, frame_idx in enumerate(key_frames):
            chunk = mean_chunks[frame_idx, :, dim_idx]
            ax.plot(range(data.chunk_size), chunk, color=colors[color_idx],
                    linewidth=2, label=f'Frame {frame_idx}', alpha=0.8)
            ax.scatter(0, chunk[0], color=colors[color_idx], s=50, zorder=5)
        ax.set_xlabel('Horizon Step')
        ax.set_ylabel(f'{label} (absolute)')
        ax.set_title(f'Position {label}')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    for dim_idx, (label, ax) in enumerate(zip(['Roll', 'Pitch', 'Yaw'], axes[1])):
        for color_idx, frame_idx in enumerate(key_frames):
            chunk = mean_chunks[frame_idx, :, dim_idx + 3]
            ax.plot(range(data.chunk_size), chunk, color=colors[color_idx],
                    linewidth=2, label=f'Frame {frame_idx}', alpha=0.8)
            ax.scatter(0, chunk[0], color=colors[color_idx], s=50, zorder=5)
        ax.set_xlabel('Horizon Step')
        ax.set_ylabel(f'{label} (rad)')
        ax.set_title(f'Rotation {label}')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'action_chunk_horizon.png', dpi=150)
    plt.close()


def plot_trajectory_horizon(data: InferenceData, output_dir: Path):
    """Plot predicted trajectory horizons from different starting frames."""
    if data.chunk_size <= 1:
        print("  Skipping trajectory_horizon.png (no chunk data)")
        return

    print(f"  Generating trajectory_horizon.png...")

    num_steps = data.num_frames
    key_frames = sorted(set([
        0, num_steps // 4, num_steps // 2, 3 * num_steps // 4, num_steps - 1
    ]))

    mean_chunks = np.mean(data.all_chunks, axis=1)
    gt_positions = np.cumsum(data.gt_actions[:, :3], axis=0)

    colors = plt.cm.viridis(np.linspace(0, 1, len(key_frames)))

    fig = plt.figure(figsize=(16, 8))

    ax1 = fig.add_subplot(121, projection='3d')
    for color_idx, frame_idx in enumerate(key_frames):
        chunk_xyz = mean_chunks[frame_idx, :, :3]
        ax1.plot(chunk_xyz[:, 0], chunk_xyz[:, 1], chunk_xyz[:, 2],
                 color=colors[color_idx], linewidth=2,
                 label=f'Frame {frame_idx}', alpha=0.8)
        ax1.scatter(chunk_xyz[0, 0], chunk_xyz[0, 1], chunk_xyz[0, 2],
                    color=colors[color_idx], s=80, marker='o')
    ax1.plot(gt_positions[:, 0], gt_positions[:, 1], gt_positions[:, 2],
             'k--', linewidth=1.5, alpha=0.5, label='GT')
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Z (m)')
    ax1.set_title(f'Predicted Trajectory Horizons\n(chunk_size={data.chunk_size})')
    ax1.legend(fontsize=7)

    ax2 = fig.add_subplot(122)
    for color_idx, frame_idx in enumerate(key_frames):
        chunk_xyz = mean_chunks[frame_idx, :, :3]
        ax2.plot(chunk_xyz[:, 0], chunk_xyz[:, 1],
                 color=colors[color_idx], linewidth=2,
                 label=f'Frame {frame_idx}', alpha=0.8)
        ax2.scatter(chunk_xyz[0, 0], chunk_xyz[0, 1],
                    color=colors[color_idx], s=80, marker='o')
    ax2.plot(gt_positions[:, 0], gt_positions[:, 1],
             'k--', linewidth=1.5, alpha=0.5, label='GT')
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_title('Top-Down View')
    ax2.legend(fontsize=7)
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect('equal')

    plt.tight_layout()
    plt.savefig(output_dir / 'trajectory_horizon.png', dpi=150)
    plt.close()


def plot_gif(data: InferenceData, output_dir: Path):
    """Generate animated GIF of trajectory."""
    print("  Generating trajectory.gif...")

    alpha, lw = get_alpha_linewidth(data.num_queries)

    gt_positions = np.cumsum(data.gt_actions[:, :3], axis=0)
    pred_positions = np.cumsum(data.pred_actions_delta[:, :3], axis=0)
    pred_positions = pred_positions - pred_positions[0] + gt_positions[0]

    # Compute query trajectories if multi-query
    all_query_trajectories = None
    if data.num_queries > 1:
        all_query_trajectories = []
        for q in range(data.num_queries):
            query_pos = np.cumsum(data.all_queries[:, q, :3], axis=0)
            query_pos = query_pos - query_pos[0] + gt_positions[0]
            all_query_trajectories.append(query_pos)
        all_query_trajectories = np.array(all_query_trajectories)
        all_pos = np.vstack([gt_positions, pred_positions] +
                           [all_query_trajectories[q] for q in range(data.num_queries)])
    else:
        all_pos = np.vstack([gt_positions, pred_positions])

    margin = 0.02
    x_min, x_max = all_pos[:, 0].min() - margin, all_pos[:, 0].max() + margin
    y_min, y_max = all_pos[:, 1].min() - margin, all_pos[:, 1].max() + margin
    z_min, z_max = all_pos[:, 2].min() - margin, all_pos[:, 2].max() + margin

    fig = plt.figure(figsize=(14, 6))
    ax_3d = fig.add_subplot(121, projection='3d')
    ax_img = fig.add_subplot(122)

    num_steps = data.num_frames
    images = data.images
    gt_actions = data.gt_actions
    pred_actions = data.pred_actions_delta

    def update(frame):
        ax_3d.clear()
        ax_img.clear()

        ax_3d.set_xlim([x_min, x_max])
        ax_3d.set_ylim([y_min, y_max])
        ax_3d.set_zlim([z_min, z_max])

        if frame > 0:
            if all_query_trajectories is not None:
                for q in range(data.num_queries):
                    ax_3d.plot(all_query_trajectories[q, :frame+1, 0],
                               all_query_trajectories[q, :frame+1, 1],
                               all_query_trajectories[q, :frame+1, 2],
                               'r-', alpha=alpha, linewidth=lw)

            ax_3d.plot(gt_positions[:frame+1, 0], gt_positions[:frame+1, 1],
                       gt_positions[:frame+1, 2], 'b-', linewidth=2.5, label='GT')
            ax_3d.plot(pred_positions[:frame+1, 0], pred_positions[:frame+1, 1],
                       pred_positions[:frame+1, 2], 'r--', linewidth=2, label='Pred')

        ax_3d.scatter(*gt_positions[0], c='green', s=150, marker='*', label='Start')
        if frame > 0:
            ax_3d.scatter(*gt_positions[frame], c='blue', s=80, marker='o')
            ax_3d.scatter(*pred_positions[frame], c='red', s=80, marker='^')

        ax_3d.set_xlabel('X (m)')
        ax_3d.set_ylabel('Y (m)')
        ax_3d.set_zlabel('Z (m)')
        ax_3d.set_title(f'Step {frame+1}/{num_steps}')
        ax_3d.legend(fontsize=8, loc='upper left')
        ax_3d.view_init(elev=20, azim=45 + frame * 2)

        ax_img.imshow(images[frame])
        ax_img.set_title(f"'{data.instruction}'")
        ax_img.axis('off')

        return []

    anim = animation.FuncAnimation(fig, update, frames=num_steps, interval=500, blit=False)
    anim.save(output_dir / 'trajectory.gif', writer='pillow', fps=2)
    plt.close()


def plot_chunk_cloud(data: InferenceData, output_dir: Path):
    """
    Plot GT trajectory + ALL predicted chunk trajectories for ALL frames.

    Like the GIF but static:
      - GT trajectory as solid blue line
      - For EACH of the 33 frames, plot ALL 100 queries × 30 chunk actions
      - Total: 33 × 100 × 30 = 99,000 trajectory segments!

    IMPORTANT: The chunks contain absolute positions in Bridge coordinate frame.
    We need to convert them to deltas and integrate from the GT position at each frame.
    """
    if data.chunk_size <= 1 or data.num_queries <= 1:
        print("  Skipping chunk_cloud.png (need multi-query with chunks)")
        return

    print(f"  Generating chunk_cloud.png...")

    num_steps = data.num_frames
    chunk_size = data.chunk_size
    num_queries = data.num_queries

    total_per_frame = num_queries * chunk_size
    total_trajectories = num_steps * total_per_frame

    print(f"    {num_steps} frames × {num_queries} queries × {chunk_size} actions")
    print(f"    = {total_trajectories:,} total trajectory segments!")

    # Compute alpha based on total trajectories
    if total_trajectories <= 10000:
        alpha = 0.02
    elif total_trajectories <= 50000:
        alpha = 0.008
    elif total_trajectories <= 100000:
        alpha = 0.004
    else:
        alpha = max(0.001, 500.0 / total_trajectories)

    print(f"    Using alpha={alpha:.4f}")

    # Compute GT trajectory (integrated deltas)
    gt_positions = np.cumsum(data.gt_actions[:, :3], axis=0)

    # all_chunks shape: [N, num_queries, chunk_size, 7]
    # These are ABSOLUTE positions in Bridge frame - need to convert to aligned trajectories

    # For each chunk, compute deltas within the chunk, then integrate from GT position
    print(f"    Converting chunks to aligned trajectories...")

    # --- Figure: GT + Full Chunk Cloud ---
    fig = plt.figure(figsize=(16, 7))

    ax1 = fig.add_subplot(121, projection='3d')
    ax2 = fig.add_subplot(122)

    # Plot ALL chunk trajectories for ALL frames (the cloud)
    print(f"    Plotting {total_trajectories:,} trajectories...")
    for frame_idx in range(num_steps):
        # Get GT position at this frame (this is where prediction should start)
        gt_pos_at_frame = gt_positions[frame_idx]

        for q in range(num_queries):
            # Get the chunk (absolute positions): [chunk_size, 3]
            chunk_abs = data.all_chunks[frame_idx, q, :, :3]

            # Convert to deltas within the chunk
            # delta[i] = chunk[i] - chunk[i-1], with delta[0] = 0
            chunk_deltas = np.zeros_like(chunk_abs)
            chunk_deltas[1:] = chunk_abs[1:] - chunk_abs[:-1]

            # Integrate deltas starting from GT position at this frame
            chunk_aligned = np.cumsum(chunk_deltas, axis=0) + gt_pos_at_frame

            # Plot as semi-transparent red lines
            ax1.plot(chunk_aligned[:, 0], chunk_aligned[:, 1], chunk_aligned[:, 2],
                     'r-', alpha=alpha, linewidth=0.3)
            ax2.plot(chunk_aligned[:, 0], chunk_aligned[:, 1],
                     'r-', alpha=alpha, linewidth=0.3)

    # Plot GT trajectory on top (solid blue)
    ax1.plot(gt_positions[:, 0], gt_positions[:, 1], gt_positions[:, 2],
             'b-', linewidth=3, label='Ground Truth', zorder=10)
    ax1.scatter(*gt_positions[0], c='green', s=200, marker='*',
                label='Start', zorder=11, edgecolors='black')
    ax1.scatter(*gt_positions[-1], c='blue', s=150, marker='o',
                label='GT End', zorder=11, edgecolors='black')

    ax2.plot(gt_positions[:, 0], gt_positions[:, 1],
             'b-', linewidth=3, label='Ground Truth', zorder=10)
    ax2.scatter(gt_positions[0, 0], gt_positions[0, 1], c='green', s=200,
                marker='*', zorder=11, edgecolors='black')
    ax2.scatter(gt_positions[-1, 0], gt_positions[-1, 1], c='blue', s=150,
                marker='o', zorder=11, edgecolors='black')

    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Z (m)')
    ax1.set_title(f"GT + Prediction Cloud\n{total_trajectories:,} predicted trajectories (alpha={alpha:.4f})")
    ax1.legend(fontsize=9, loc='upper left')

    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_title(f"Top-Down View\n'{data.instruction}'")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect('equal')

    plt.tight_layout()
    plt.savefig(output_dir / 'chunk_cloud.png', dpi=150)
    plt.close()
    print(f"    Saved chunk_cloud.png")


def plot_chunk_cloud_gif(data: InferenceData, output_dir: Path):
    """
    Generate animated GIF showing GT trajectory + chunk predictions as scatter points.

    Colors are assigned by chunk index (0-29), showing how far into the future:
      - Action 0 (immediate) → violet/blue
      - Action 15 (mid-horizon) → green
      - Action 29 (far future) → red
    """
    if data.chunk_size <= 1 or data.num_queries <= 1:
        print("  Skipping chunk_cloud.gif (need multi-query with chunks)")
        return

    print(f"  Generating chunk_cloud.gif...")

    num_steps = data.num_frames
    chunk_size = data.chunk_size
    num_queries = data.num_queries

    print(f"    {num_steps} frames, {num_queries} queries, {chunk_size} chunk size")
    print(f"    Coloring by chunk index (0-{chunk_size-1}): violet→red = near→far future")

    # Compute alpha for scatter points
    alpha = max(0.15, 10.0 / num_queries)
    point_size = 15  # Bigger blobs
    print(f"    Using alpha={alpha:.3f}, point_size={point_size}")

    # Compute GT trajectory
    gt_positions = np.cumsum(data.gt_actions[:, :3], axis=0)

    # Pre-compute all aligned chunk trajectories
    print(f"    Pre-computing aligned trajectories...")
    aligned_chunks = np.zeros((num_steps, num_queries, chunk_size, 3))

    for frame_idx in range(num_steps):
        gt_pos_at_frame = gt_positions[frame_idx]
        for q in range(num_queries):
            chunk_abs = data.all_chunks[frame_idx, q, :, :3]
            chunk_deltas = np.zeros_like(chunk_abs)
            chunk_deltas[1:] = chunk_abs[1:] - chunk_abs[:-1]
            aligned_chunks[frame_idx, q] = np.cumsum(chunk_deltas, axis=0) + gt_pos_at_frame

    # Create color map for chunk indices (skip index 0 which is on GT)
    # So we need colors for indices 1 to chunk_size-1 (29 colors)
    chunk_colors = plt.cm.rainbow(np.linspace(0, 1, chunk_size - 1))
    # Prepend a dummy color for index 0 (won't be used)
    chunk_colors = np.vstack([[0, 0, 0, 0], chunk_colors])

    # Pre-build scatter points for each frame (cumulative)
    # For each chunk position (0-29), collect all points across all frames/queries
    print(f"    Pre-building scatter points...")

    # Build cumulative point arrays per chunk index
    # points_by_chunk[chunk_idx] = array of [x, y, z] for all frames/queries
    points_by_chunk = [[] for _ in range(chunk_size)]
    frame_boundaries = [0]  # Track where each frame's points end

    for f in range(num_steps):
        for q in range(num_queries):
            chunk = aligned_chunks[f, q]  # [chunk_size, 3]
            for i in range(chunk_size):
                points_by_chunk[i].append(chunk[i])
        frame_boundaries.append(len(points_by_chunk[0]))

    # Convert to numpy arrays
    points_by_chunk = [np.array(pts) for pts in points_by_chunk]

    # Compute bounds
    margin = 0.01
    x_min, x_max = aligned_chunks[:,:,:,0].min() - margin, aligned_chunks[:,:,:,0].max() + margin
    y_min, y_max = aligned_chunks[:,:,:,1].min() - margin, aligned_chunks[:,:,:,1].max() + margin
    z_min, z_max = aligned_chunks[:,:,:,2].min() - margin, aligned_chunks[:,:,:,2].max() + margin

    # Create figure
    fig = plt.figure(figsize=(16, 7))
    ax1 = fig.add_subplot(121, projection='3d')
    ax2 = fig.add_subplot(122)

    print(f"    Rendering {num_steps} frames...")

    def update(frame):
        ax1.clear()
        ax2.clear()

        ax1.set_xlim([x_min, x_max])
        ax1.set_ylim([y_min, y_max])
        ax1.set_zlim([z_min, z_max])
        ax2.set_xlim([x_min, x_max])
        ax2.set_ylim([y_min, y_max])

        # Get cumulative points up to this frame
        end_idx = frame_boundaries[frame + 1]

        # Scatter plot for each chunk index with its color
        # Skip index 0 (it's exactly on GT position)
        for chunk_idx in range(1, chunk_size):
            pts = points_by_chunk[chunk_idx][:end_idx]
            color = chunk_colors[chunk_idx]

            # 3D scatter
            ax1.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                       c=[color], s=point_size, alpha=alpha, edgecolors='none')
            # 2D scatter
            ax2.scatter(pts[:, 0], pts[:, 1],
                       c=[color], s=point_size, alpha=alpha, edgecolors='none')

        # Plot GT trajectory up to current frame (thinner line)
        if frame > 0:
            ax1.plot(gt_positions[:frame+1, 0], gt_positions[:frame+1, 1],
                     gt_positions[:frame+1, 2], 'k-', linewidth=1.5, label='GT')
            ax2.plot(gt_positions[:frame+1, 0], gt_positions[:frame+1, 1],
                     'k-', linewidth=1.5, label='GT')

        # Markers
        ax1.scatter(*gt_positions[frame], c='black', s=100, marker='o',
                    edgecolors='white', linewidths=1.5, zorder=10)
        ax2.scatter(gt_positions[frame, 0], gt_positions[frame, 1],
                    c='black', s=100, marker='o', edgecolors='white', linewidths=1.5, zorder=10)
        ax1.scatter(*gt_positions[0], c='lime', s=150, marker='*',
                    edgecolors='black', zorder=11, label='Start')
        ax2.scatter(gt_positions[0, 0], gt_positions[0, 1], c='lime', s=150,
                    marker='*', edgecolors='black', zorder=11)

        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_zlabel('Z (m)')
        ax1.set_title(f"Frame {frame+1}/{num_steps}\nColor = horizon (violet=near, red=far)")
        ax1.legend(fontsize=8, loc='upper left')
        ax1.view_init(elev=20, azim=45 + frame * 3)

        ax2.set_xlabel('X (m)')
        ax2.set_ylabel('Y (m)')
        ax2.set_title(f"'{data.instruction}'")
        ax2.grid(True, alpha=0.3)
        ax2.set_aspect('equal')

        if (frame + 1) % 5 == 0:
            print(f"      Frame {frame+1}/{num_steps}")

        return []

    anim = animation.FuncAnimation(fig, update, frames=num_steps, interval=300, blit=False)
    anim.save(output_dir / 'chunk_cloud.gif', writer='pillow', fps=3)
    plt.close()
    print(f"    Saved chunk_cloud.gif")


def plot_chunk_step_gif(data: InferenceData, output_dir: Path):
    """
    Generate GIF showing chunk predictions for CURRENT frame only (no accumulation).

    This clearly shows the variation in action chunk predictions at each timestep.
    Each frame displays:
      - GT trajectory (thin line for reference)
      - Current frame's chunk predictions (100 queries × 30 actions = 3000 points)
    """
    if data.chunk_size <= 1 or data.num_queries <= 1:
        print("  Skipping chunk_step.gif (need multi-query with chunks)")
        return

    print(f"  Generating chunk_step.gif...")

    num_steps = data.num_frames
    chunk_size = data.chunk_size
    num_queries = data.num_queries

    print(f"    {num_steps} frames, {num_queries} queries, {chunk_size} chunk size")
    print(f"    Showing current frame only (no accumulation)")

    # Compute alpha for scatter points
    alpha = max(0.2, 15.0 / num_queries)
    point_size = 20
    print(f"    Using alpha={alpha:.3f}, point_size={point_size}")

    # Compute GT trajectory
    gt_positions = np.cumsum(data.gt_actions[:, :3], axis=0)

    # Pre-compute all aligned chunk trajectories
    print(f"    Pre-computing aligned trajectories...")
    aligned_chunks = np.zeros((num_steps, num_queries, chunk_size, 3))

    for frame_idx in range(num_steps):
        gt_pos_at_frame = gt_positions[frame_idx]
        for q in range(num_queries):
            chunk_abs = data.all_chunks[frame_idx, q, :, :3]
            chunk_deltas = np.zeros_like(chunk_abs)
            chunk_deltas[1:] = chunk_abs[1:] - chunk_abs[:-1]
            aligned_chunks[frame_idx, q] = np.cumsum(chunk_deltas, axis=0) + gt_pos_at_frame

    # Create color map for chunk indices (skip index 0)
    chunk_colors = plt.cm.rainbow(np.linspace(0, 1, chunk_size - 1))
    chunk_colors = np.vstack([[0, 0, 0, 0], chunk_colors])  # Dummy for index 0

    # Compute bounds (include all possible points)
    margin = 0.01
    x_min, x_max = aligned_chunks[:,:,:,0].min() - margin, aligned_chunks[:,:,:,0].max() + margin
    y_min, y_max = aligned_chunks[:,:,:,1].min() - margin, aligned_chunks[:,:,:,1].max() + margin
    z_min, z_max = aligned_chunks[:,:,:,2].min() - margin, aligned_chunks[:,:,:,2].max() + margin

    # Create figure
    fig = plt.figure(figsize=(16, 7))
    ax1 = fig.add_subplot(121, projection='3d')
    ax2 = fig.add_subplot(122)

    print(f"    Rendering {num_steps} frames...")

    def update(frame):
        ax1.clear()
        ax2.clear()

        ax1.set_xlim([x_min, x_max])
        ax1.set_ylim([y_min, y_max])
        ax1.set_zlim([z_min, z_max])
        ax2.set_xlim([x_min, x_max])
        ax2.set_ylim([y_min, y_max])

        # Plot ONLY current frame's chunk predictions
        for chunk_idx in range(1, chunk_size):  # Skip index 0 (on GT)
            # Gather all points for this chunk index across all queries
            pts = aligned_chunks[frame, :, chunk_idx, :]  # [num_queries, 3]
            color = chunk_colors[chunk_idx]

            ax1.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                       c=[color], s=point_size, alpha=alpha, edgecolors='none')
            ax2.scatter(pts[:, 0], pts[:, 1],
                       c=[color], s=point_size, alpha=alpha, edgecolors='none')

        # Plot full GT trajectory (thin, for reference)
        ax1.plot(gt_positions[:, 0], gt_positions[:, 1], gt_positions[:, 2],
                 'k-', linewidth=1, alpha=0.5, label='GT trajectory')
        ax2.plot(gt_positions[:, 0], gt_positions[:, 1],
                 'k-', linewidth=1, alpha=0.5, label='GT trajectory')

        # Mark current GT position (large marker)
        ax1.scatter(*gt_positions[frame], c='black', s=200, marker='o',
                    edgecolors='white', linewidths=2, zorder=10, label='Current')
        ax2.scatter(gt_positions[frame, 0], gt_positions[frame, 1],
                    c='black', s=200, marker='o', edgecolors='white', linewidths=2, zorder=10)

        # Start marker
        ax1.scatter(*gt_positions[0], c='lime', s=150, marker='*',
                    edgecolors='black', zorder=11, label='Start')
        ax2.scatter(gt_positions[0, 0], gt_positions[0, 1], c='lime', s=150,
                    marker='*', edgecolors='black', zorder=11)

        # End marker
        ax1.scatter(*gt_positions[-1], c='red', s=100, marker='s',
                    edgecolors='black', zorder=11, label='End')
        ax2.scatter(gt_positions[-1, 0], gt_positions[-1, 1], c='red', s=100,
                    marker='s', edgecolors='black', zorder=11)

        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_zlabel('Z (m)')
        ax1.set_title(f"Frame {frame+1}/{num_steps} - Chunk Predictions\n"
                      f"{num_queries} queries × {chunk_size-1} horizon steps = {num_queries*(chunk_size-1)} points\n"
                      f"Color: violet=near future, red=far future")
        ax1.legend(fontsize=8, loc='upper left')
        ax1.view_init(elev=25, azim=45 + frame * 5)

        ax2.set_xlabel('X (m)')
        ax2.set_ylabel('Y (m)')
        ax2.set_title(f"'{data.instruction}'")
        ax2.grid(True, alpha=0.3)
        ax2.set_aspect('equal')

        if (frame + 1) % 5 == 0:
            print(f"      Frame {frame+1}/{num_steps}")

        return []

    anim = animation.FuncAnimation(fig, update, frames=num_steps, interval=400, blit=False)
    anim.save(output_dir / 'chunk_step.gif', writer='pillow', fps=2.5)
    plt.close()
    print(f"    Saved chunk_step.gif")


def plot_horizon_bundle(data: InferenceData, output_dir: Path):
    """
    Bundle actions by horizon index across all timesteps.

    Instead of plotting each chunk as a trajectory (30 actions from one frame),
    we bundle by horizon position:
      - Trajectory 0: [A_0, B_0, C_0, ...] = first action from each frame's chunk
      - Trajectory 1: [A_1, B_1, C_1, ...] = second action from each frame's chunk
      - ...
      - Trajectory 29: [A_29, B_29, C_29, ...] = last action from each frame's chunk

    With 100 queries, we get 30 × 100 = 3000 trajectories.
    Each horizon index gets a unique color (violet=0, red=29).
    """
    if data.chunk_size <= 1 or data.num_queries <= 1:
        print("  Skipping horizon_bundle.png (need multi-query with chunks)")
        return

    print(f"  Generating horizon_bundle.png...")

    num_steps = data.num_frames
    chunk_size = data.chunk_size
    num_queries = data.num_queries

    print(f"    {num_steps} frames, {num_queries} queries, {chunk_size} horizon positions")
    print(f"    Creating {chunk_size} × {num_queries} = {chunk_size * num_queries} bundled trajectories")

    # Compute alpha based on total number of trajectories
    total_trajectories = chunk_size * num_queries
    alpha = max(0.03, 5.0 / num_queries)
    linewidth = 0.8
    print(f"    Using alpha={alpha:.3f}, linewidth={linewidth}")

    # Compute GT trajectory
    gt_positions = np.cumsum(data.gt_actions[:, :3], axis=0)

    # Pre-compute aligned chunk positions for all frames/queries
    print(f"    Pre-computing aligned trajectories...")
    aligned_chunks = np.zeros((num_steps, num_queries, chunk_size, 3))

    for frame_idx in range(num_steps):
        gt_pos_at_frame = gt_positions[frame_idx]
        for q in range(num_queries):
            chunk_abs = data.all_chunks[frame_idx, q, :, :3]
            chunk_deltas = np.zeros_like(chunk_abs)
            chunk_deltas[1:] = chunk_abs[1:] - chunk_abs[:-1]
            aligned_chunks[frame_idx, q] = np.cumsum(chunk_deltas, axis=0) + gt_pos_at_frame

    # Create bundled trajectories
    # bundled[horizon_idx, query, frame, xyz]
    # For each horizon index, collect that position from all frames
    print(f"    Bundling by horizon index...")
    bundled = np.zeros((chunk_size, num_queries, num_steps, 3))

    for horizon_idx in range(chunk_size):
        for q in range(num_queries):
            for frame_idx in range(num_steps):
                bundled[horizon_idx, q, frame_idx, :] = aligned_chunks[frame_idx, q, horizon_idx, :]

    # Create color map for horizon indices
    horizon_colors = plt.cm.rainbow(np.linspace(0, 1, chunk_size))

    # Compute bounds
    margin = 0.01
    x_min = min(gt_positions[:, 0].min(), bundled[:, :, :, 0].min()) - margin
    x_max = max(gt_positions[:, 0].max(), bundled[:, :, :, 0].max()) + margin
    y_min = min(gt_positions[:, 1].min(), bundled[:, :, :, 1].min()) - margin
    y_max = max(gt_positions[:, 1].max(), bundled[:, :, :, 1].max()) + margin
    z_min = min(gt_positions[:, 2].min(), bundled[:, :, :, 2].min()) - margin
    z_max = max(gt_positions[:, 2].max(), bundled[:, :, :, 2].max()) + margin

    # Create figure
    fig = plt.figure(figsize=(18, 8))
    ax1 = fig.add_subplot(121, projection='3d')
    ax2 = fig.add_subplot(122)

    print(f"    Plotting {total_trajectories} bundled trajectories...")

    # Plot bundled trajectories
    for horizon_idx in range(chunk_size):
        color = horizon_colors[horizon_idx]
        for q in range(num_queries):
            traj = bundled[horizon_idx, q, :, :]  # [num_steps, 3]

            ax1.plot(traj[:, 0], traj[:, 1], traj[:, 2],
                     color=color, alpha=alpha, linewidth=linewidth)
            ax2.plot(traj[:, 0], traj[:, 1],
                     color=color, alpha=alpha, linewidth=linewidth)

    # Plot GT trajectory (thick black)
    ax1.plot(gt_positions[:, 0], gt_positions[:, 1], gt_positions[:, 2],
             'k-', linewidth=2.5, label='GT', zorder=10)
    ax2.plot(gt_positions[:, 0], gt_positions[:, 1],
             'k-', linewidth=2.5, label='GT', zorder=10)

    # Markers
    ax1.scatter(*gt_positions[0], c='lime', s=200, marker='*', edgecolors='black',
                zorder=11, label='Start')
    ax1.scatter(*gt_positions[-1], c='red', s=150, marker='s', edgecolors='black',
                zorder=11, label='End')
    ax2.scatter(gt_positions[0, 0], gt_positions[0, 1], c='lime', s=200, marker='*',
                edgecolors='black', zorder=11)
    ax2.scatter(gt_positions[-1, 0], gt_positions[-1, 1], c='red', s=150, marker='s',
                edgecolors='black', zorder=11)

    ax1.set_xlim([x_min, x_max])
    ax1.set_ylim([y_min, y_max])
    ax1.set_zlim([z_min, z_max])
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Z (m)')
    ax1.set_title(f"Horizon-Bundled Trajectories\n"
                  f"{chunk_size} horizon positions × {num_queries} queries = {total_trajectories} trajectories\n"
                  f"Color: violet=horizon 0 (immediate), red=horizon {chunk_size-1} (far)")
    ax1.legend(fontsize=8, loc='upper left')

    ax2.set_xlim([x_min, x_max])
    ax2.set_ylim([y_min, y_max])
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_title(f"'{data.instruction}'\nTop-Down View")
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect('equal')
    ax2.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(output_dir / 'horizon_bundle.png', dpi=150)
    plt.close()
    print(f"    Saved horizon_bundle.png")


def compute_statistics(data: InferenceData, output_dir: Path):
    """Compute and save statistics."""
    print("  Computing statistics...")

    gt = data.gt_actions
    pred = data.pred_actions_delta

    position_errors = [np.linalg.norm(pred[i, :3] - gt[i, :3]) for i in range(data.num_frames)]
    rotation_errors = [np.linalg.norm(pred[i, 3:6] - gt[i, 3:6]) for i in range(data.num_frames)]
    total_errors = [np.linalg.norm(pred[i, :6] - gt[i, :6]) for i in range(data.num_frames)]

    # Cosine similarity
    cosine_sims = []
    for i in range(data.num_frames):
        gt_vec = gt[i, :3]
        pred_vec = pred[i, :3]
        gt_norm = np.linalg.norm(gt_vec)
        pred_norm = np.linalg.norm(pred_vec)
        if gt_norm > 0.01 and pred_norm > 0.01:
            cosine_sims.append(np.dot(gt_vec, pred_vec) / (gt_norm * pred_norm))

    stats = {
        'mean_position_error': np.mean(position_errors),
        'mean_rotation_error': np.mean(rotation_errors),
        'mean_total_error': np.mean(total_errors),
        'position_correlation': np.mean(cosine_sims) if cosine_sims else 0.0,
    }

    with open(output_dir / 'statistics.txt', 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("X-VLA INFERENCE STATISTICS\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Episode: {data.episode_id}\n")
        f.write(f"Instruction: {data.instruction}\n")
        f.write(f"Checkpoint: {data.checkpoint}\n")
        f.write(f"Frames: {data.num_frames} @ {data.effective_fps:.2f} Hz\n")
        f.write(f"Queries: {data.num_queries}\n")
        f.write(f"Chunk size: {data.chunk_size}\n\n")
        f.write("-" * 70 + "\n")
        f.write("ERRORS\n")
        f.write("-" * 70 + "\n")
        f.write(f"Mean Position Error: {stats['mean_position_error']:.6f}\n")
        f.write(f"Mean Rotation Error: {stats['mean_rotation_error']:.6f}\n")
        f.write(f"Mean Total Error: {stats['mean_total_error']:.6f}\n")
        f.write(f"Position Correlation: {stats['position_correlation']:.4f}\n")

    return stats


# =============================================================================
# MAIN
# =============================================================================

PLOT_FUNCTIONS = {
    'action': plot_action_comparison,
    'trajectory': plot_trajectory_3d,
    'gripper': plot_gripper,
    'distribution': plot_action_distribution,
    'cloud': plot_trajectory_cloud,
    'chunk': plot_action_chunk_horizon,
    'horizon': plot_trajectory_horizon,
    'chunk_cloud': plot_chunk_cloud,
    'chunk_gif': plot_chunk_cloud_gif,
    'chunk_step': plot_chunk_step_gif,
    'horizon_bundle': plot_horizon_bundle,
    'gif': plot_gif,
    'stats': compute_statistics,
}


def main():
    parser = argparse.ArgumentParser(
        description="Visualize X-VLA inference data from saved .npz files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate all plots
  python visualize_inference.py inference_data.npz

  # Generate specific plots
  python visualize_inference.py inference_data.npz --plots action trajectory chunk

  # Custom output directory
  python visualize_inference.py inference_data.npz --output-dir new_plots/

Available plots:
  action       - GT vs predicted action comparison
  trajectory   - 3D trajectory plot
  gripper      - Gripper state comparison
  distribution - Action distribution across queries (multi-query only)
  cloud        - Trajectory cloud from queries (multi-query only)
  chunk        - Action chunk horizon visualization
  horizon      - Trajectory horizon from different frames
  chunk_cloud  - Full chunk cloud (queries × chunk_size trajectories per frame)
  chunk_gif    - Animated GIF of chunk cloud (accumulating)
  chunk_step   - Animated GIF showing CURRENT frame's chunk only (no accumulation)
  gif          - Animated trajectory GIF
  stats        - Compute and save statistics
        """
    )
    parser.add_argument("npz_file", type=str, help="Path to inference_data.npz")
    parser.add_argument("--output-dir", "-o", type=str, default=None,
                        help="Output directory (default: same as input file)")
    parser.add_argument("--plots", "-p", nargs='+', default=None,
                        choices=list(PLOT_FUNCTIONS.keys()),
                        help="Specific plots to generate (default: all)")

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

    print(f"\n  Episode: {data.episode_id}")
    print(f"  Instruction: '{data.instruction}'")
    print(f"  Frames: {data.num_frames}")
    print(f"  Queries: {data.num_queries}")
    print(f"  Chunk size: {data.chunk_size}")

    # Generate plots
    plots_to_generate = args.plots if args.plots else list(PLOT_FUNCTIONS.keys())

    print(f"\n  Generating {len(plots_to_generate)} plots...")

    for plot_name in plots_to_generate:
        PLOT_FUNCTIONS[plot_name](data, output_dir)

    print(f"\n{'='*70}")
    print("DONE")
    print(f"{'='*70}")
    print(f"  Outputs saved to: {output_dir}\n")

    return 0


if __name__ == "__main__":
    exit(main())
