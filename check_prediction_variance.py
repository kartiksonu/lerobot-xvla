#!/usr/bin/env python3
"""
Check if X-VLA predictions are stale (not changing across episode)
"""

import numpy as np
import torch
from tfrecord_loader import BridgeTFRecordDataset
from lerobot.policies.xvla.modeling_xvla import XVLAPolicy
from lerobot.policies.factory import make_pre_post_processors
import os

# Load dataset
tfrecord_path = "https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/bridge_dataset-train.tfrecord-00000-of-01024"
dataset = BridgeTFRecordDataset(tfrecord_path, max_steps=10)

# Load model on CPU
os.environ['CUDA_VISIBLE_DEVICES'] = ''
print("Loading model...")
model = XVLAPolicy.from_pretrained('lerobot/xvla-base')
model = model.cpu()
model.eval()

preprocess, postprocess = make_pre_post_processors(
    model.config,
    'lerobot/xvla-base',
    preprocessor_overrides={
        "device_processor": {"device": "cpu"},
        "xvla_add_domain_id": {"domain_id": 0}  # Bridge dataset
    },
    postprocessor_overrides={
        "device_processor": {"device": "cpu"}
    }
)

print(f"Running inference on {len(dataset.episode_data['images'])} steps...")
print("=" * 70)

# Run inference on all steps
pred_actions = []
for i, (image_tensor, task) in enumerate(zip(dataset.episode_data['images'],
                                              [dataset.episode_data['instruction']] * len(dataset.episode_data['images']))):
    obs = {
        'observation.images.image': image_tensor.unsqueeze(0),
        'task': [task],
    }

    with torch.no_grad():
        preprocessed = preprocess(obs)
        action = model.select_action(preprocessed)
        action = postprocess(action)

    if isinstance(action, dict) and 'action' in action:
        pred_actions.append(action['action'].squeeze().cpu().numpy())
    elif isinstance(action, torch.Tensor):
        pred_actions.append(action.squeeze().cpu().numpy())

pred_actions = np.array(pred_actions)
gt_actions = np.array([act.cpu().numpy() if isinstance(act, torch.Tensor) else act
                       for act in dataset.episode_data['actions']])

print(f"\nAnalyzing prediction variance...")
print("=" * 70)

# Check variance of predictions
pred_7d = pred_actions[:, :7]
pred_variance = np.var(pred_7d, axis=0)
pred_std = np.std(pred_7d, axis=0)

gt_variance = np.var(gt_actions, axis=0)
gt_std = np.std(gt_actions, axis=0)

dim_names = ['dx', 'dy', 'dz', 'droll', 'dpitch', 'dyaw', 'gripper']

print(f"\n{'Dimension':<10} {'Pred Std':<12} {'GT Std':<12} {'Ratio':<10} {'Status':<15}")
print("-" * 70)
for i in range(7):
    ratio = gt_std[i] / pred_std[i] if pred_std[i] > 1e-6 else float('inf')
    status = "STALE!" if pred_std[i] < 0.001 else "OK"
    print(f"{dim_names[i]:<10} {pred_std[i]:<12.6f} {gt_std[i]:<12.6f} {ratio:<10.2f} {status:<15}")

print("\n" + "=" * 70)
print("Checking if predictions are changing...")
print("=" * 70)

# Check if predictions are nearly constant
is_stale = pred_std.mean() < 0.01  # Very low variance

if is_stale:
    print("\n⚠️  PREDICTIONS ARE STALE!")
    print(f"   Mean prediction std: {pred_std.mean():.6f}")
    print(f"   Mean ground truth std: {gt_std.mean():.6f}")
    print(f"\n   The model is outputting nearly constant actions!")
    print(f"   This suggests the model is not responding to visual input.")
else:
    print("\n✓ Predictions are changing across episode")
    print(f"   Mean prediction std: {pred_std.mean():.6f}")

# Print first 5 predictions to see if they're similar
print("\n" + "=" * 70)
print("First 5 predicted actions (dx, dy, dz):")
print("=" * 70)
for i in range(min(5, len(pred_7d))):
    print(f"Step {i+1}: [{pred_7d[i, 0]:.6f}, {pred_7d[i, 1]:.6f}, {pred_7d[i, 2]:.6f}]")

print("\nGround truth actions (dx, dy, dz):")
for i in range(min(5, len(gt_actions))):
    print(f"Step {i+1}: [{gt_actions[i, 0]:.6f}, {gt_actions[i, 1]:.6f}, {gt_actions[i, 2]:.6f}]")

# Check chunk size behavior
print("\n" + "=" * 70)
print("Checking action chunk behavior...")
print("=" * 70)
print(f"X-VLA chunk size: {model.config.chunk_size}")
print(f"X-VLA outputs {model.config.chunk_size} future actions at once")
print(f"\nQuestion: Are we using only the first action from each chunk?")
print(f"Or are we re-running inference for each step? (We are re-running)")
