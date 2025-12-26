#!/usr/bin/env python3
"""
Diagnostic Script: X-VLA Normalization and Domain Configuration

This script helps diagnose the normalization mismatch between X-VLA outputs
and Bridge dataset ground truth.

Usage:
    python diagnose_normalization.py --tfrecord <path_to_tfrecord>
    python diagnose_normalization.py --tfrecord <url> --domain-id 5
"""

import argparse
import numpy as np
import torch
from pathlib import Path

def load_test_data(tfrecord_path, max_steps=20):
    """Load Bridge dataset for testing."""
    from tfrecord_loader import BridgeTFRecordDataset
    dataset = BridgeTFRecordDataset(tfrecord_path, max_steps=max_steps)
    return dataset

def test_domain_id(domain_id, dataset, device="cpu"):
    """Test X-VLA with a specific domain_id."""
    from lerobot.policies.xvla.modeling_xvla import XVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors

    print(f"\n{'='*70}")
    print(f"Testing domain_id = {domain_id}")
    print('='*70)

    # Load model with CPU device override
    import os
    os.environ['CUDA_VISIBLE_DEVICES'] = '' if device == 'cpu' else '0'

    model = XVLAPolicy.from_pretrained('lerobot/xvla-base')
    if device == 'cpu':
        model = model.cpu()
    else:
        model = model.to(device)
    model.eval()

    # Create preprocessors with specific domain_id
    preprocess, postprocess = make_pre_post_processors(
        model.config,
        'lerobot/xvla-base',
        preprocessor_overrides={
            "xvla_add_domain_id": {"domain_id": domain_id},
            "device_processor": {"device": "cpu" if device == "cpu" else "cuda"}
        },
        postprocessor_overrides={
            "device_processor": {"device": "cpu" if device == "cpu" else "cuda"}
        }
    )

    # Run inference on first 5 steps
    pred_actions = []
    gt_actions = []

    for i in range(min(5, len(dataset))):
        sample = dataset[i]

        # Run inference
        with torch.no_grad():
            preprocessed = preprocess(sample)
            action = model.select_action(preprocessed)
            action = postprocess(action)

        # Extract action tensor
        if isinstance(action, dict) and 'action' in action:
            pred_actions.append(action['action'].squeeze().cpu().numpy())
        elif isinstance(action, torch.Tensor):
            pred_actions.append(action.squeeze().cpu().numpy())

        gt_actions.append(sample['action'].cpu().numpy())

    pred_actions = np.array(pred_actions)
    gt_actions = np.array(gt_actions)

    # Extract first 7 dimensions
    pred_7d = pred_actions[:, :7]

    # Compute statistics
    print(f"\nPredicted actions (first 5 steps):")
    print(f"  Shape: {pred_7d.shape}")
    print(f"  Mean: {pred_7d.mean(axis=0)}")
    print(f"  Std: {pred_7d.std(axis=0)}")
    print(f"  Min: {pred_7d.min(axis=0)}")
    print(f"  Max: {pred_7d.max(axis=0)}")

    print(f"\nGround truth actions:")
    print(f"  Shape: {gt_actions.shape}")
    print(f"  Mean: {gt_actions.mean(axis=0)}")
    print(f"  Std: {gt_actions.std(axis=0)}")
    print(f"  Min: {gt_actions.min(axis=0)}")
    print(f"  Max: {gt_actions.max(axis=0)}")

    # Compute errors
    position_errors = np.linalg.norm(pred_7d[:, :3] - gt_actions[:, :3], axis=1)
    rotation_errors = np.linalg.norm(pred_7d[:, 3:6] - gt_actions[:, 3:6], axis=1)
    total_errors = np.linalg.norm(pred_7d - gt_actions, axis=1)

    mean_pos_error = position_errors.mean()
    mean_rot_error = rotation_errors.mean()
    mean_total_error = total_errors.mean()

    print(f"\nErrors (without manual denormalization):")
    print(f"  Mean Position Error: {mean_pos_error:.4f}")
    print(f"  Mean Rotation Error: {mean_rot_error:.4f}")
    print(f"  Mean Total Error: {mean_total_error:.4f}")

    # Try manual denormalization using ground truth statistics
    gt_mean = gt_actions.mean(axis=0)
    gt_std = gt_actions.std(axis=0)

    # Check if predictions look normalized
    pred_mean = pred_7d.mean(axis=0)
    pred_std = pred_7d.std(axis=0)

    is_normalized = (np.abs(pred_mean) < 0.5).all() and (0.5 < pred_std.mean() < 2.0)

    if is_normalized:
        print(f"\n⚠️  Predictions appear NORMALIZED (mean≈0, std≈1)")
        print(f"    Trying manual denormalization with ground truth stats...")

        # Denormalize
        denormalized = pred_7d * gt_std + gt_mean

        # Recompute errors
        pos_errors_denorm = np.linalg.norm(denormalized[:, :3] - gt_actions[:, :3], axis=1)
        rot_errors_denorm = np.linalg.norm(denormalized[:, 3:6] - gt_actions[:, 3:6], axis=1)
        total_errors_denorm = np.linalg.norm(denormalized - gt_actions, axis=1)

        mean_pos_error_denorm = pos_errors_denorm.mean()
        mean_rot_error_denorm = rot_errors_denorm.mean()
        mean_total_error_denorm = total_errors_denorm.mean()

        print(f"\nErrors (after manual denormalization):")
        print(f"  Mean Position Error: {mean_pos_error_denorm:.4f}")
        print(f"  Mean Rotation Error: {mean_rot_error_denorm:.4f}")
        print(f"  Mean Total Error: {mean_total_error_denorm:.4f}")

        improvement = (mean_total_error - mean_total_error_denorm) / mean_total_error * 100
        print(f"\n  Improvement: {improvement:.1f}%")

        if improvement > 50:
            print(f"  ✓ Manual denormalization helped significantly!")
            print(f"    This confirms normalization mismatch.")

        return mean_total_error_denorm
    else:
        print(f"\n✓ Predictions do NOT appear normalized")
        print(f"  This suggests actions might already be in correct space")
        print(f"  (or using very different action representation)")

        return mean_total_error


def main():
    parser = argparse.ArgumentParser(description="Diagnose X-VLA normalization issues")
    parser.add_argument(
        "--tfrecord",
        default="https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/bridge_dataset-train.tfrecord-00000-of-01024",
        help="Path or URL to TFRecord file"
    )
    parser.add_argument(
        "--domain-id",
        type=int,
        nargs="+",
        default=[0],
        help="Domain ID(s) to test (default: 0). Use multiple values to test several: --domain-id 0 1 2 5"
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=20,
        help="Maximum steps to load from episode"
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use (cuda/cpu)"
    )

    args = parser.parse_args()

    print("=" * 70)
    print("X-VLA Normalization Diagnostic Tool")
    print("=" * 70)
    print(f"\nTFRecord: {args.tfrecord}")
    print(f"Testing domain_id(s): {args.domain_id}")
    print(f"Device: {args.device}")

    # Load test data
    print(f"\nLoading dataset...")
    dataset = load_test_data(args.tfrecord, args.max_steps)
    print(f"Loaded {len(dataset)} steps")

    # Test each domain_id
    results = {}
    for domain_id in args.domain_id:
        error = test_domain_id(domain_id, dataset, args.device)
        results[domain_id] = error

    # Summary
    if len(args.domain_id) > 1:
        print("\n" + "=" * 70)
        print("SUMMARY: Best Domain ID")
        print("=" * 70)

        sorted_results = sorted(results.items(), key=lambda x: x[1])

        print("\nDomain ID ranking (by error, lower is better):")
        for rank, (domain_id, error) in enumerate(sorted_results, 1):
            marker = "👑" if rank == 1 else "  "
            print(f"{marker} {rank}. domain_id={domain_id}: error={error:.4f}")

        best_domain = sorted_results[0][0]
        print(f"\n✓ Best domain_id for Bridge dataset appears to be: {best_domain}")
        print(f"\nTo use this in your code:")
        print(f"  preprocessor_overrides={{\"xvla_add_domain_id\": {{\"domain_id\": {best_domain}}}}}")


if __name__ == "__main__":
    main()
