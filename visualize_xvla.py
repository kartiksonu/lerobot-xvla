#!/usr/bin/env python3
"""
X-VLA Visualization Module

Generates comparison plots and GIFs for X-VLA inference results.
Based on OpenVLA's visualization approach.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation
from pathlib import Path


def generate_visualizations(images, gt_actions, pred_actions, instruction, output_dir, episode_name):
    """
    Generate all visualization outputs for an episode.

    Args:
        images: List of PIL Images for each step
        gt_actions: Ground truth actions array (num_steps, action_dim)
        pred_actions: Predicted actions array (num_steps, action_dim)
        instruction: Task instruction string
        output_dir: Path to save outputs
        episode_name: Name of the episode for titles

    Returns:
        dict: Statistics including errors
    """
    num_steps = len(images)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # X-VLA actions are 20-dim but we focus on the first 7 (position, rotation, gripper)
    # Extract relevant dimensions (assuming similar to Bridge dataset format)
    gt_actions_7d = gt_actions[:, :7] if gt_actions.shape[1] >= 7 else gt_actions
    pred_actions_7d = pred_actions[:, :7] if pred_actions.shape[1] >= 7 else pred_actions

    # Compute cumulative EE positions from action deltas
    gt_positions = np.cumsum(gt_actions_7d[:, :3], axis=0)
    pred_positions = np.cumsum(pred_actions_7d[:, :3], axis=0)

    # ========== 1. Action Comparison Plot ==========
    _generate_action_comparison(gt_actions_7d, pred_actions_7d, instruction, episode_name, output_dir)

    # ========== 2. 3D Trajectory Plot ==========
    _generate_trajectory_3d(gt_positions, pred_positions, instruction, output_dir)

    # ========== 3. Gripper Comparison ==========
    if gt_actions_7d.shape[1] >= 7 and pred_actions_7d.shape[1] >= 7:
        _generate_gripper_comparison(gt_actions_7d[:, 6], pred_actions_7d[:, 6], instruction, output_dir)

    # ========== 4. Animated GIF ==========
    _generate_trajectory_gif(images, gt_positions, pred_positions, gt_actions_7d, pred_actions_7d,
                             instruction, num_steps, output_dir)

    # ========== 5. Save Statistics ==========
    stats = _compute_and_save_stats(gt_actions_7d, pred_actions_7d, episode_name, instruction,
                                    num_steps, output_dir)

    return stats


def _generate_action_comparison(gt_actions, pred_actions, instruction, episode_name, output_dir):
    """Generate 2x3 grid comparing position and rotation deltas."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f"Episode: '{instruction}'\n{episode_name}", fontsize=12)

    # Position components (X, Y, Z)
    for i, (label, color) in enumerate(zip(['X', 'Y', 'Z'], ['r', 'g', 'b'])):
        axes[0, i].plot(gt_actions[:, i], f'{color}-', label='Ground Truth', linewidth=2)
        axes[0, i].plot(pred_actions[:, i], f'{color}--', label='Predicted', linewidth=2)
        axes[0, i].set_xlabel('Step')
        axes[0, i].set_ylabel(f'{label} Delta (m)')
        axes[0, i].set_title(f'Position {label}')
        axes[0, i].legend()
        axes[0, i].grid(True, alpha=0.3)

    # Rotation components (Roll, Pitch, Yaw)
    for i, (label, color) in enumerate(zip(['Roll', 'Pitch', 'Yaw'], ['r', 'g', 'b'])):
        axes[1, i].plot(gt_actions[:, i+3], f'{color}-', label='Ground Truth', linewidth=2)
        axes[1, i].plot(pred_actions[:, i+3], f'{color}--', label='Predicted', linewidth=2)
        axes[1, i].set_xlabel('Step')
        axes[1, i].set_ylabel(f'{label} Delta (rad)')
        axes[1, i].set_title(f'Rotation {label}')
        axes[1, i].legend()
        axes[1, i].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'action_comparison.png', dpi=150)
    plt.close()


def _generate_trajectory_3d(gt_positions, pred_positions, instruction, output_dir):
    """Generate 3D trajectory visualization."""
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    ax.plot(gt_positions[:, 0], gt_positions[:, 1], gt_positions[:, 2],
            'b-', linewidth=2, label='Ground Truth')
    ax.plot(pred_positions[:, 0], pred_positions[:, 1], pred_positions[:, 2],
            'r--', linewidth=2, label='Predicted')

    ax.scatter(*gt_positions[0], c='green', s=150, marker='*', label='Start')
    ax.scatter(*gt_positions[-1], c='blue', s=100, marker='o', label='GT End')
    ax.scatter(*pred_positions[-1], c='red', s=100, marker='^', label='Pred End')

    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(f"3D End-Effector Trajectory\n'{instruction}'")
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_dir / 'trajectory_3d.png', dpi=150)
    plt.close()


def _generate_gripper_comparison(gt_gripper, pred_gripper, instruction, output_dir):
    """Generate gripper command comparison."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(gt_gripper, 'b-', label='Ground Truth', linewidth=2, marker='o')
    ax.plot(pred_gripper, 'r--', label='Predicted', linewidth=2, marker='^')
    ax.axhline(y=0.5, color='gray', linestyle=':', label='Open/Close threshold')
    ax.set_xlabel('Step')
    ax.set_ylabel('Gripper Value')
    ax.set_title(f"Gripper Command\n'{instruction}'")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.1, 1.1)

    plt.tight_layout()
    plt.savefig(output_dir / 'gripper_comparison.png', dpi=150)
    plt.close()


def _generate_trajectory_gif(images, gt_positions, pred_positions, gt_actions, pred_actions,
                             instruction, num_steps, output_dir):
    """Generate animated GIF showing trajectory building and camera view."""
    fig = plt.figure(figsize=(14, 6))
    ax_3d = fig.add_subplot(121, projection='3d')
    ax_img = fig.add_subplot(122)

    # Determine axis limits
    all_pos = np.vstack([gt_positions, pred_positions])
    margin = 0.02
    x_min, x_max = all_pos[:, 0].min() - margin, all_pos[:, 0].max() + margin
    y_min, y_max = all_pos[:, 1].min() - margin, all_pos[:, 1].max() + margin
    z_min, z_max = all_pos[:, 2].min() - margin, all_pos[:, 2].max() + margin

    def update(frame):
        ax_3d.clear()
        ax_img.clear()

        ax_3d.set_xlim([x_min, x_max])
        ax_3d.set_ylim([y_min, y_max])
        ax_3d.set_zlim([z_min, z_max])

        # Draw trajectory up to current frame
        if frame > 0:
            ax_3d.plot(gt_positions[:frame+1, 0], gt_positions[:frame+1, 1], gt_positions[:frame+1, 2],
                       'b-', linewidth=2, label='Ground Truth')
            ax_3d.plot(pred_positions[:frame+1, 0], pred_positions[:frame+1, 1], pred_positions[:frame+1, 2],
                       'r--', linewidth=2, label='Predicted')

        # Current positions
        ax_3d.scatter(*gt_positions[frame], c='blue', s=100, marker='o', edgecolors='black', zorder=5)
        ax_3d.scatter(*pred_positions[frame], c='red', s=100, marker='^', edgecolors='black', zorder=5)
        ax_3d.scatter(*gt_positions[0], c='green', s=150, marker='*', edgecolors='black', label='Start')

        ax_3d.set_xlabel('X (m)')
        ax_3d.set_ylabel('Y (m)')
        ax_3d.set_zlabel('Z (m)')
        ax_3d.set_title(f'End-Effector Trajectory\nStep {frame+1}/{num_steps}')
        ax_3d.legend(loc='upper left')
        ax_3d.view_init(elev=20, azim=45 + frame * 2)

        # Camera view
        ax_img.imshow(images[frame])
        ax_img.set_title(f"Camera View - Step {frame+1}\n'{instruction}'")
        ax_img.axis('off')

        # Action info text
        if gt_actions.shape[1] >= 7 and pred_actions.shape[1] >= 7:
            gt_grip = "open" if gt_actions[frame, 6] > 0.5 else "close"
            pred_grip = "open" if pred_actions[frame, 6] > 0.5 else "close"
            info_text = f"GT: [{gt_actions[frame, 0]:.3f}, {gt_actions[frame, 1]:.3f}, {gt_actions[frame, 2]:.3f}] grip:{gt_grip}\n"
            info_text += f"Pred: [{pred_actions[frame, 0]:.3f}, {pred_actions[frame, 1]:.3f}, {pred_actions[frame, 2]:.3f}] grip:{pred_grip}"
        else:
            info_text = f"GT: [{gt_actions[frame, 0]:.3f}, {gt_actions[frame, 1]:.3f}, {gt_actions[frame, 2]:.3f}]\n"
            info_text += f"Pred: [{pred_actions[frame, 0]:.3f}, {pred_actions[frame, 1]:.3f}, {pred_actions[frame, 2]:.3f}]"

        ax_img.text(0.5, -0.1, info_text, transform=ax_img.transAxes, fontsize=9,
                    ha='center', va='top', family='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        plt.tight_layout()
        return []

    anim = animation.FuncAnimation(fig, update, frames=num_steps, interval=800, blit=False)
    anim.save(output_dir / 'trajectory.gif', writer='pillow', fps=1.5)
    plt.close()


def _compute_and_save_stats(gt_actions, pred_actions, episode_name, instruction, num_steps, output_dir):
    """Compute error statistics and save to file."""
    stats = {
        'episode_name': episode_name,
        'instruction': instruction,
        'num_steps': num_steps,
        'position_errors': [np.linalg.norm(pred_actions[i, :3] - gt_actions[i, :3]) for i in range(num_steps)],
        'rotation_errors': [np.linalg.norm(pred_actions[i, 3:6] - gt_actions[i, 3:6]) for i in range(num_steps)],
        'total_errors': [np.linalg.norm(pred_actions[i] - gt_actions[i]) for i in range(num_steps)],
    }
    stats['mean_position_error'] = np.mean(stats['position_errors'])
    stats['mean_rotation_error'] = np.mean(stats['rotation_errors'])
    stats['mean_total_error'] = np.mean(stats['total_errors'])

    with open(output_dir / 'statistics.txt', 'w') as f:
        f.write(f"Episode: {episode_name}\n")
        f.write(f"Instruction: {instruction}\n")
        f.write(f"Number of steps: {num_steps}\n")
        f.write(f"\nMean Position Error: {stats['mean_position_error']:.4f}\n")
        f.write(f"Mean Rotation Error: {stats['mean_rotation_error']:.4f}\n")
        f.write(f"Mean Total Error: {stats['mean_total_error']:.4f}\n")
        f.write(f"\nPer-step errors:\n")
        for i in range(num_steps):
            f.write(f"  Step {i+1}: pos={stats['position_errors'][i]:.4f}, "
                   f"rot={stats['rotation_errors'][i]:.4f}, total={stats['total_errors'][i]:.4f}\n")

    return stats
