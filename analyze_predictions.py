#!/usr/bin/env python3
"""
Analyze X-VLA predictions vs ground truth to understand the mismatch
"""

import numpy as np
import torch
from tfrecord_loader import BridgeTFRecordDataset
from lerobot.policies.xvla.modeling_xvla import XVLAPolicy
from lerobot.policies.factory import make_pre_post_processors

# Load dataset
tfrecord_path = "https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/bridge_dataset-train.tfrecord-00000-of-01024"
dataset = BridgeTFRecordDataset(tfrecord_path, max_steps=5)

# Load model
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
model = XVLAPolicy.from_pretrained('lerobot/xvla-base').cpu()
model.eval()

preprocess, postprocess = make_pre_post_processors(
    model.config,
    'lerobot/xvla-base',
    preprocessor_overrides={"device_processor": {"device": "cpu"}},
    postprocessor_overrides={"device_processor": {"device": "cpu"}}
)

# Run inference on first step
sample = dataset[0]
gt_action = sample['action'].cpu().numpy()

print("=" * 70)
print("X-VLA Prediction Analysis")
print("=" * 70)

# Inference
obs = {
    'observation.images.image': sample['observation.images.image'].unsqueeze(0),
    'task': sample['task'],
}

with torch.no_grad():
    preprocessed = preprocess(obs)
    action_output = model.select_action(preprocessed)
    action_postprocessed = postprocess(action_output)

# Extract action
if isinstance(action_postprocessed, dict) and 'action' in action_postprocessed:
    pred_action = action_postprocessed['action'].squeeze().cpu().numpy()
elif isinstance(action_postprocessed, torch.Tensor):
    pred_action = action_postprocessed.squeeze().cpu().numpy()

print(f"\nAction Output Shape: {pred_action.shape}")
print(f"Ground Truth Shape: {gt_action.shape}")

dim_names = ['dx', 'dy', 'dz', 'droll', 'dpitch', 'dyaw', 'gripper']

print(f"\n{'Dimension':<10} {'Predicted':<15} {'Ground Truth':<15} {'Diff':<15} {'Ratio':<10}")
print("-" * 70)

for i in range(min(7, len(pred_action))):
    pred_val = pred_action[i]
    gt_val = gt_action[i]
    diff = abs(pred_val - gt_val)
    ratio = pred_val / gt_val if gt_val != 0 else float('inf')

    print(f"{dim_names[i]:<10} {pred_val:<15.6f} {gt_val:<15.6f} {diff:<15.6f} {ratio:<10.2f}")

print(f"\n{'=' * 70}")
print("Statistical Analysis")
print('=' * 70)

pred_7d = pred_action[:7]
print(f"\nPredicted actions (7D):")
print(f"  Mean: {pred_7d.mean():.6f}")
print(f"  Std:  {pred_7d.std():.6f}")
print(f"  Min:  {pred_7d.min():.6f}")
print(f"  Max:  {pred_7d.max():.6f}")

print(f"\nGround truth actions:")
print(f"  Mean: {gt_action.mean():.6f}")
print(f"  Std:  {gt_action.std():.6f}")
print(f"  Min:  {gt_action.min():.6f}")
print(f"  Max:  {gt_action.max():.6f}")

# Check if they're in different scales
print(f"\nScale Analysis:")
print(f"  Predicted / GT mean ratio: {pred_7d.mean() / gt_action.mean():.2f}x")
print(f"  Predicted / GT std ratio: {pred_7d.std() / gt_action.std():.2f}x")

# Try different denormalization strategies
print(f"\n{'=' * 70}")
print("Testing Denormalization Strategies")
print('=' * 70)

# Strategy 1: Assume predictions are z-scores normalized
print(f"\nStrategy 1: Z-score denormalization (raw = pred * std + mean)")
denorm_1 = pred_7d * gt_action.std() + gt_action.mean()
error_1 = np.linalg.norm(denorm_1 - gt_action)
print(f"  Denormalized: {denorm_1}")
print(f"  Error: {error_1:.6f}")

# Strategy 2: Assume predictions are min-max normalized
print(f"\nStrategy 2: Min-max denormalization")
gt_min = gt_action.min()
gt_max = gt_action.max()
denorm_2 = pred_7d * (gt_max - gt_min) + gt_min
error_2 = np.linalg.norm(denorm_2 - gt_action)
print(f"  Denormalized: {denorm_2}")
print(f"  Error: {error_2:.6f}")

# Strategy 3: Check if predictions are already denormalized but shifted
print(f"\nStrategy 3: Direct comparison (no denormalization)")
error_3 = np.linalg.norm(pred_7d - gt_action)
print(f"  Error: {error_3:.6f}")

print(f"\n{'=' * 70}")
print(f"Best strategy: Strategy {np.argmin([error_1, error_2, error_3]) + 1}")
print(f"  Errors: {[error_1, error_2, error_3]}")
