#!/usr/bin/env python3
"""
Compute Bridge Dataset Normalization Statistics

This script computes the mean and std for Bridge dataset actions
from the loaded episode data.
"""

import numpy as np
from tfrecord_loader import BridgeTFRecordDataset

def compute_stats(tfrecord_path, max_episodes=1):
    """Compute normalization statistics from Bridge dataset."""
    print(f"Loading data from: {tfrecord_path}")

    dataset = BridgeTFRecordDataset(tfrecord_path, max_steps=None)

    if not dataset.episode_data:
        print("No episode data found!")
        return None

    # Get all actions from episode
    actions = np.array([act.cpu().numpy() if hasattr(act, 'cpu') else act
                       for act in dataset.episode_data['actions']])

    print(f"\nLoaded {len(actions)} actions")
    print(f"Action shape: {actions.shape}")

    # Compute statistics
    mean = np.mean(actions, axis=0)
    std = np.std(actions, axis=0)
    min_val = np.min(actions, axis=0)
    max_val = np.max(actions, axis=0)

    print(f"\n{'='*70}")
    print("Bridge Dataset Action Statistics (from episode)")
    print('='*70)

    dim_names = ['dx', 'dy', 'dz', 'droll', 'dpitch', 'dyaw', 'gripper']

    print(f"\n{'Dimension':<10} {'Mean':<12} {'Std':<12} {'Min':<12} {'Max':<12}")
    print('-'*70)
    for i in range(min(7, len(mean))):
        print(f"{dim_names[i]:<10} {mean[i]:<12.6f} {std[i]:<12.6f} {min_val[i]:<12.6f} {max_val[i]:<12.6f}")

    print(f"\n{'='*70}")
    print("Statistics for code:")
    print('='*70)
    print(f"bridge_action_mean = np.array({mean.tolist()})")
    print(f"bridge_action_std = np.array({std.tolist()})")

    return {
        'mean': mean,
        'std': std,
        'min': min_val,
        'max': max_val,
        'num_samples': len(actions)
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compute Bridge dataset statistics")
    parser.add_argument(
        "--tfrecord",
        default="https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/bridge_dataset-train.tfrecord-00000-of-01024",
        help="Path or URL to TFRecord file"
    )

    args = parser.parse_args()

    stats = compute_stats(args.tfrecord)

    if stats:
        print(f"\n✓ Statistics computed from {stats['num_samples']} samples")
        print("\nNote: These are from a single episode.")
        print("For production use, compute from full training set.")
