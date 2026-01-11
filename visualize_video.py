#!/usr/bin/env python3
"""
Video Visualization of X-VLA Action Chunks
==========================================

Generates an MP4 video showing:
- Left: 3D trajectory with aligned action chunks + GT trajectory
- Right: Camera observation at current timestep

Usage:
    python visualize_video.py inference_data.npz
    python visualize_video.py inference_data.npz --output video.mp4
    python visualize_video.py inference_data.npz --fps 5
"""

import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D


def load_data(npz_path: Path) -> dict:
    """Load inference data from .npz file."""
    data = np.load(npz_path, allow_pickle=True)
    return {
        'instruction': str(data['instruction']) if 'instruction' in data else "unknown",
        'gt_states': data['gt_states'],      # [N, 7] actual robot positions
        'gt_actions': data['gt_actions'],    # [N, 7] delta actions
        'all_chunks': data['all_chunks'],    # [N, queries, chunk_size, 7] absolute positions
        'images': data['images'],            # [N, H, W, 3] RGB images
    }


def compute_aligned_chunks(all_chunks: np.ndarray, gt_states: np.ndarray) -> np.ndarray:
    """
    Compute aligned chunk trajectories by removing absolute position offset.

    Method: aligned_i = GT_pos + (A_i - A_0)
    This anchors predicted motion to GT position.
    """
    num_frames, num_queries, chunk_size, _ = all_chunks.shape
    aligned = np.zeros((num_frames, num_queries, chunk_size, 3))

    for f in range(num_frames):
        gt_pos = gt_states[f, :3]
        for q in range(num_queries):
            chunk = all_chunks[f, q, :, :3]
            chunk_start = chunk[0]
            relative = chunk - chunk_start
            aligned[f, q] = gt_pos + relative

    return aligned


def create_video(
    gt_states: np.ndarray,
    aligned_chunks: np.ndarray,
    images: np.ndarray,
    instruction: str,
    output_path: Path,
    fps: int = 3,
    num_queries_to_plot: int = 20
):
    """
    Create MP4 video showing action chunks + observations.

    Args:
        gt_states: [N, 7] GT robot states
        aligned_chunks: [N, queries, chunk_size, 3] aligned trajectories
        images: [N, H, W, 3] observation images
        instruction: Task description
        output_path: Output MP4 path
        fps: Frames per second
        num_queries_to_plot: Number of query trajectories to show
    """
    num_frames = gt_states.shape[0]
    chunk_size = aligned_chunks.shape[2]
    num_queries = min(num_queries_to_plot, aligned_chunks.shape[1])

    gt_trajectory = gt_states[:, :3]
    START = gt_trajectory[0]
    GOAL = gt_trajectory[-1]

    # Compute bounds for consistent axis limits
    all_points = [gt_trajectory]
    for f in range(num_frames):
        for q in range(num_queries):
            all_points.append(aligned_chunks[f, q])
    all_points = np.vstack(all_points)

    margin = 0.02
    x_min, x_max = all_points[:, 0].min() - margin, all_points[:, 0].max() + margin
    y_min, y_max = all_points[:, 1].min() - margin, all_points[:, 1].max() + margin
    z_min, z_max = all_points[:, 2].min() - margin, all_points[:, 2].max() + margin

    # Colors for queries
    query_colors = plt.cm.rainbow(np.linspace(0, 1, num_queries))

    # Adaptive alpha based on query count
    if num_queries <= 10:
        alpha = 0.6
        linewidth = 1.5
    elif num_queries <= 30:
        alpha = 0.3
        linewidth = 1.0
    else:
        alpha = 0.15
        linewidth = 0.8

    # Create figure
    fig = plt.figure(figsize=(16, 7))

    # 3D trajectory plot
    ax3d = fig.add_subplot(121, projection='3d')

    # Image plot
    ax_img = fig.add_subplot(122)

    def update(frame_idx):
        ax3d.clear()
        ax_img.clear()

        gt_pos = gt_trajectory[frame_idx]

        # === 3D Plot ===
        ax3d.set_xlim([x_min, x_max])
        ax3d.set_ylim([y_min, y_max])
        ax3d.set_zlim([z_min, z_max])

        # Plot aligned action chunks for this frame
        for q in range(num_queries):
            chunk = aligned_chunks[frame_idx, q]
            ax3d.plot(chunk[:, 0], chunk[:, 1], chunk[:, 2],
                      color=query_colors[q], alpha=alpha, linewidth=linewidth)

        # Full GT trajectory (thin gray)
        ax3d.plot(gt_trajectory[:, 0], gt_trajectory[:, 1], gt_trajectory[:, 2],
                  'k-', linewidth=1, alpha=0.4, label='GT trajectory')

        # GT future from current position (thick blue)
        future_end = min(frame_idx + chunk_size, num_frames)
        if future_end > frame_idx:
            ax3d.plot(gt_trajectory[frame_idx:future_end, 0],
                      gt_trajectory[frame_idx:future_end, 1],
                      gt_trajectory[frame_idx:future_end, 2],
                      'b-', linewidth=3, alpha=0.9, label='GT future')

        # Markers
        ax3d.scatter(*START, c='lime', s=200, marker='*',
                     edgecolors='black', linewidths=1, zorder=15, label='Start')
        ax3d.scatter(*GOAL, c='red', s=150, marker='s',
                     edgecolors='black', linewidths=1, zorder=15, label='Goal')
        ax3d.scatter(*gt_pos, c='blue', s=100, marker='o',
                     edgecolors='white', linewidths=2, zorder=20, label='Current')

        ax3d.set_xlabel('X (m)', fontsize=10)
        ax3d.set_ylabel('Y (m)', fontsize=10)
        ax3d.set_zlabel('Z (m)', fontsize=10)
        ax3d.set_title(f'Frame {frame_idx}/{num_frames-1} | Aligned Action Chunks\n'
                       f'{num_queries} queries × {chunk_size} steps', fontsize=11)
        ax3d.legend(loc='upper left', fontsize=8)

        # Rotate view slightly with frame for better 3D perception
        ax3d.view_init(elev=25, azim=45 + frame_idx * 2)

        # === Image Plot ===
        ax_img.imshow(images[frame_idx])
        ax_img.set_title(f'Observation | Frame {frame_idx}\n"{instruction}"', fontsize=11)
        ax_img.axis('off')

        # Add position info text
        info_text = f'GT Position: [{gt_pos[0]:.3f}, {gt_pos[1]:.3f}, {gt_pos[2]:.3f}]'
        ax_img.text(0.5, -0.05, info_text, transform=ax_img.transAxes,
                    fontsize=10, ha='center', va='top', family='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        plt.tight_layout()
        return []

    print(f"  Rendering {num_frames} frames...")

    # Create animation
    anim = animation.FuncAnimation(
        fig, update, frames=num_frames, interval=1000//fps, blit=False
    )

    # Save as MP4
    print(f"  Encoding MP4 at {fps} fps...")
    writer = animation.FFMpegWriter(fps=fps, bitrate=2000)
    anim.save(str(output_path), writer=writer)
    plt.close()

    print(f"  Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate video of action chunks + observations",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("npz_file", type=str, help="Path to inference_data.npz")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Output MP4 path (default: <input_dir>/trajectory_video.mp4)")
    parser.add_argument("--fps", type=int, default=3,
                        help="Frames per second (default: 3)")
    parser.add_argument("--queries", "-q", type=int, default=20,
                        help="Number of queries to plot (default: 20)")

    args = parser.parse_args()

    npz_path = Path(args.npz_file)
    if not npz_path.exists():
        print(f"[ERROR] File not found: {npz_path}")
        return 1

    output_path = Path(args.output) if args.output else npz_path.parent / "trajectory_video.mp4"

    print("\n" + "=" * 70)
    print("VIDEO GENERATION: Action Chunks + Observations")
    print("=" * 70)
    print(f"\n  Input: {npz_path}")
    print(f"  Output: {output_path}")
    print(f"  FPS: {args.fps}")

    # Load data
    print("\n  Loading data...")
    data = load_data(npz_path)

    gt_states = data['gt_states']
    all_chunks = data['all_chunks']
    images = data['images']
    instruction = data['instruction']

    num_frames, num_queries, chunk_size, _ = all_chunks.shape
    print(f"\n  Task: '{instruction}'")
    print(f"  Frames: {num_frames}")
    print(f"  Queries: {num_queries}")
    print(f"  Chunk size: {chunk_size}")
    print(f"  Image shape: {images.shape}")

    # Compute aligned chunks
    print("\n  Computing aligned trajectories...")
    aligned_chunks = compute_aligned_chunks(all_chunks, gt_states)

    # Create video
    print("\n  Creating video...")
    create_video(
        gt_states,
        aligned_chunks,
        images,
        instruction,
        output_path,
        fps=args.fps,
        num_queries_to_plot=args.queries
    )

    print(f"\n{'='*70}")
    print("DONE")
    print(f"{'='*70}")
    print(f"  Video saved to: {output_path}\n")

    return 0


if __name__ == "__main__":
    exit(main())
