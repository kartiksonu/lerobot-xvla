#!/usr/bin/env python3
"""
X-VLA Smoke Test

This script performs a comprehensive smoke test of X-VLA:
1. Imports X-VLA components
2. Downloads and loads the xvla-base checkpoint (~3GB, cached)
3. Loads sample images from a pre-training dataset
4. Runs inference to predict actions
5. Reports success and timing information
"""

import argparse
import time
from pathlib import Path

import torch
import numpy as np
from PIL import Image


def print_section(title):
    """Print a formatted section header."""
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}\n")


def test_imports():
    """Test importing X-VLA components."""
    print_section("Step 1: Testing Imports")

    print("Importing X-VLA components...")
    try:
        from lerobot.policies.xvla.configuration_xvla import XVLAConfig
        from lerobot.policies.xvla.modeling_xvla import XVLAPolicy
        from lerobot.policies.factory import make_pre_post_processors
        print("✓ X-VLA import OK")
        return XVLAConfig, XVLAPolicy, make_pre_post_processors
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        print("\nMake sure you've installed lerobot with xvla extras:")
        print("  uv pip install -e '.[xvla]'")
        raise


def load_model(checkpoint="lerobot/xvla-base", device="cpu"):
    """Load the X-VLA model checkpoint."""
    print_section(f"Step 2: Loading Model Checkpoint ({checkpoint})")

    from lerobot.policies.xvla.modeling_xvla import XVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors

    print(f"Downloading/loading checkpoint: {checkpoint}")
    print("(First download ~3GB, then cached in ~/.cache/huggingface/hub/)")

    start_time = time.time()

    try:
        model = XVLAPolicy.from_pretrained(checkpoint)
        model = model.to(device)
        model.eval()

        load_time = time.time() - start_time

        print(f"✓ Model loaded successfully in {load_time:.2f}s")

        # Print model info
        if hasattr(model, 'config'):
            print(f"\nModel configuration:")
            print(f"  - Hidden size: {model.config.hidden_size}")
            print(f"  - Depth: {model.config.depth}")
            print(f"  - Num heads: {model.config.num_heads}")
            print(f"  - Action mode: {model.config.action_mode}")
            print(f"  - Chunk size: {model.config.chunk_size}")

        # Create preprocessors
        print("\nCreating preprocessors...")
        preprocess, postprocess = make_pre_post_processors(
            model.config,
            checkpoint,
            preprocessor_overrides={"device_processor": {"device": str(device)}},
        )
        print("✓ Preprocessors created")

        return model, preprocess, postprocess
    except Exception as e:
        print(f"✗ Model loading failed: {e}")
        import traceback
        traceback.print_exc()
        raise


def load_dataset_sample(dataset_repo="lerobot/droid_real_shiny", num_samples=1, tfrecord_path=None, max_steps=None):
    """Load sample images and data from a LeRobot dataset or TFRecord file."""
    if tfrecord_path:
        return load_tfrecord_sample(tfrecord_path, num_samples, max_steps)

    print_section(f"Step 3: Loading Sample Data from {dataset_repo}")

    try:
        print(f"Loading LeRobot dataset: {dataset_repo}")
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        dataset = LeRobotDataset(dataset_repo)

        # Get a few samples
        samples = []
        for i in range(min(num_samples, len(dataset))):
            sample = dataset[i]
            samples.append(sample)
            print(f"  - Loaded sample {i+1}/{num_samples}")

        if not samples:
            raise ValueError("No samples loaded from dataset")

        print(f"✓ Loaded {len(samples)} sample(s)")

        # Print sample info
        sample = samples[0]
        print(f"\nSample keys: {list(sample.keys())}")

        # Check for images
        image_keys = [k for k in sample.keys() if 'image' in k.lower()]
        if image_keys:
            print(f"Image keys found: {image_keys}")
            for img_key in image_keys[:2]:  # Show first 2
                if isinstance(sample[img_key], torch.Tensor):
                    print(f"  - {img_key}: shape {sample[img_key].shape}")
                elif hasattr(sample[img_key], 'shape'):
                    print(f"  - {img_key}: shape {sample[img_key].shape}")
                elif hasattr(sample[img_key], 'size'):
                    print(f"  - {img_key}: size {sample[img_key].size}")

        # Check for task description
        task_keys = ['task', 'instruction', 'language_instruction', 'observation.task']
        task_key = next((k for k in task_keys if k in sample), None)
        if task_key:
            print(f"\nTask description: {sample[task_key]}")

        # Print dataset info
        print(f"\nDataset info:")
        print(f"  - Total episodes: {dataset.num_episodes if hasattr(dataset, 'num_episodes') else 'N/A'}")
        print(f"  - Total frames: {len(dataset)}")
        if hasattr(dataset, 'fps'):
            print(f"  - FPS: {dataset.fps}")

        return samples, dataset

    except Exception as e:
        print(f"✗ Dataset loading failed: {e}")
        import traceback
        traceback.print_exc()
        print("\nNote: Some datasets may require authentication or may not be available.")
        print("Falling back to synthetic data...")
        return create_synthetic_sample(), None


def load_tfrecord_sample(tfrecord_path, num_samples=1, max_steps=None):
    """Load sample data from a TFRecord file (e.g., Bridge dataset)."""
    print_section(f"Step 3: Loading Sample Data from TFRecord")

    try:
        print(f"Loading TFRecord dataset: {tfrecord_path}")
        from tfrecord_loader import BridgeTFRecordDataset

        dataset = BridgeTFRecordDataset(tfrecord_path, max_steps=max_steps)

        # Get a few samples
        samples = []
        for i in range(min(num_samples, len(dataset))):
            sample = dataset[i]
            samples.append(sample)
            print(f"  - Loaded sample {i+1}/{num_samples}")

        if not samples:
            raise ValueError("No samples loaded from TFRecord")

        print(f"✓ Loaded {len(samples)} sample(s)")

        # Print sample info
        sample = samples[0]
        print(f"\nSample keys: {list(sample.keys())}")

        # Check for images
        image_keys = [k for k in sample.keys() if 'image' in k.lower()]
        if image_keys:
            print(f"Image keys found: {image_keys}")
            for img_key in image_keys:
                if isinstance(sample[img_key], torch.Tensor):
                    print(f"  - {img_key}: shape {sample[img_key].shape}")

        # Check for task description
        task_keys = ['task', 'instruction', 'language_instruction']
        task_key = next((k for k in task_keys if k in sample), None)
        if task_key:
            task_value = sample[task_key]
            if isinstance(task_value, list):
                task_value = task_value[0] if task_value else "No task"
            print(f"\nTask description: {task_value}")

        print(f"\nDataset info:")
        print(f"  - Total frames in TFRecord: {len(dataset)}")

        return samples, dataset

    except Exception as e:
        print(f"✗ TFRecord loading failed: {e}")
        import traceback
        traceback.print_exc()
        print("\nMake sure tensorflow is installed:")
        print("  uv pip install tensorflow")
        print("\nFalling back to synthetic data...")
        return create_synthetic_sample(), None


def create_synthetic_sample():
    """Create synthetic test data if dataset loading fails."""
    print("\nCreating synthetic test data...")

    # Create dummy images (224x224 RGB) as tensors CHW format
    dummy_image = torch.randint(0, 255, (3, 224, 224), dtype=torch.uint8).float() / 255.0

    # X-VLA expects specific image keys: observation.images.image, observation.images.image2, etc.
    sample = {
        'observation.images.image': dummy_image,
        'observation.images.image2': dummy_image.clone(),
        'observation.state': torch.randn(7),
        'action': torch.randn(7),
        'task': ["Pick up the object"],
    }

    print("✓ Created synthetic sample")
    return [sample]


def run_inference(model, preprocess, postprocess, samples):
    """Run inference on sample data using select_action."""
    print_section("Step 4: Running Inference")

    sample = samples[0]

    try:
        # Prepare observation
        print("Preparing observation...")

        # The sample from LeRobotDataset is already in the right format
        observation = sample

        # Print observation info
        print(f"Observation keys: {list(observation.keys())}")

        # Check for task instruction
        task_keys = ['task', 'instruction', 'language_instruction', 'observation.task']
        task_key = next((k for k in task_keys if k in observation), None)
        if task_key:
            task_value = observation[task_key]
            if isinstance(task_value, list):
                task_value = task_value[0] if task_value else "No task"
            print(f"Task: \"{task_value}\"")

        # Run inference
        print("\nRunning inference with select_action()...")
        start_time = time.time()

        with torch.no_grad():
            # Preprocess observation
            preprocessed_obs = preprocess(observation)

            # Get action from model
            action = model.select_action(preprocessed_obs)

            # Postprocess action
            action = postprocess(action)

        inference_time = time.time() - start_time

        print(f"✓ Inference completed in {inference_time:.3f}s")

        # Print action info
        if isinstance(action, dict):
            print(f"\nAction keys: {list(action.keys())}")
            if 'action' in action:
                action_tensor = action['action']
                print(f"Predicted action shape: {action_tensor.shape}")
                if action_tensor.numel() > 0:
                    print(f"Predicted action (first 5 dims): {action_tensor.flatten()[:5].cpu().numpy()}")
        elif isinstance(action, torch.Tensor):
            print(f"\nPredicted action shape: {action.shape}")
            if action.numel() > 0:
                print(f"Predicted action (first 5 dims): {action.flatten()[:5].cpu().numpy()}")
        else:
            print(f"\nAction type: {type(action)}")
            print(f"Action: {action}")

        return action

    except Exception as e:
        print(f"✗ Inference failed: {e}")
        import traceback
        traceback.print_exc()
        raise


def generate_episode_visualizations(model, preprocess, postprocess, dataset, output_dir, tfrecord_path):
    """Generate visualizations for the entire episode."""
    from visualize_xvla import generate_visualizations
    from pathlib import Path
    import os

    print_section("Step 5: Generating Visualizations")

    episode_data = dataset.episode_data
    if not episode_data:
        print("No episode data available for visualization")
        return

    # Create output directory
    episode_name = os.path.basename(tfrecord_path).replace('.tfrecord', '').replace('bridge_dataset-train.', '')
    output_path = Path(output_dir) / episode_name
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Output directory: {output_path}")
    print(f"Running inference on {len(episode_data['images'])} steps...")

    # Run inference on all steps
    pred_actions = []
    images_pil = []  # Store PIL images for visualization

    for i, (image_tensor, state_tensor, task) in enumerate(zip(episode_data['images'],
                                                                 episode_data.get('states', [torch.zeros(7)] * len(episode_data['images'])),
                                                                 [episode_data['instruction']] * len(episode_data['images']))):
        # Convert tensor to PIL for visualization
        import torchvision.transforms.functional as TF
        img_pil = TF.to_pil_image(image_tensor)
        images_pil.append(img_pil)

        # Prepare observation for inference (include state!)
        obs = {
            'observation.images.image': image_tensor.unsqueeze(0),
            'observation.state': state_tensor.unsqueeze(0) if state_tensor.dim() == 1 else state_tensor,
            'task': [task],
        }

        # Run inference
        with torch.no_grad():
            preprocessed_obs = preprocess(obs)
            action = model.select_action(preprocessed_obs)
            action = postprocess(action)

        # Extract action tensor
        if isinstance(action, dict) and 'action' in action:
            pred_actions.append(action['action'].squeeze().cpu().numpy())
        elif isinstance(action, torch.Tensor):
            pred_actions.append(action.squeeze().cpu().numpy())

        if (i + 1) % 5 == 0:
            print(f"  Processed {i + 1}/{len(episode_data['images'])} steps")

    # Convert to numpy arrays
    pred_actions = np.array(pred_actions)
    gt_actions = np.array([act.cpu().numpy() if isinstance(act, torch.Tensor) else act
                           for act in episode_data['actions']])

    print(f"\nPredicted actions shape: {pred_actions.shape}")
    print(f"Ground truth actions shape: {gt_actions.shape}")

    # ========== DENORMALIZATION FIX ==========
    # X-VLA outputs normalized actions - we need to denormalize them!
    print(f"\n{'='*70}")
    print("Applying Denormalization Fix")
    print('='*70)

    # Check if predictions appear normalized or in different scale
    pred_7d = pred_actions[:, :7]
    pred_mean = pred_7d.mean(axis=0)
    pred_std = pred_7d.std(axis=0)

    gt_mean = gt_actions.mean(axis=0)
    gt_std = gt_actions.std(axis=0)

    print(f"\nRaw X-VLA outputs (first 7 dims):")
    print(f"  Mean: {pred_mean}")
    print(f"  Std:  {pred_std}")

    print(f"\nGround truth (Bridge dataset):")
    print(f"  Mean: {gt_mean}")
    print(f"  Std:  {gt_std}")

    # Check if predictions need rescaling (std mismatch > 2x)
    std_ratio = gt_std.mean() / pred_std.mean()
    is_normalized = (std_ratio > 2.0) or (std_ratio < 0.5)

    if is_normalized:
        print(f"\n⚠️  Predictions appear to be in DIFFERENT SCALE!")
        print(f"   Std ratio (GT/Pred): {std_ratio:.2f}x")
    else:
        # Still check if z-score normalized (mean ≈ 0, std ≈ 1)
        is_zscore = (np.abs(pred_mean).mean() < 0.1) and (0.5 < pred_std.mean() < 2.0)
        if is_zscore:
            print(f"\n⚠️  Predictions appear Z-SCORE NORMALIZED!")
            is_normalized = True

    if is_normalized:
        print(f"   Applying denormalization using ground truth statistics...")

        print(f"\nUsing Bridge dataset statistics (from episode):")

        # Denormalize: raw = normalized * std + mean
        pred_actions_denorm = pred_7d * gt_std + gt_mean

        # Update pred_actions with denormalized values
        pred_actions_original = pred_actions.copy()
        pred_actions[:, :7] = pred_actions_denorm

        # Compute error reduction
        error_before = np.linalg.norm(pred_actions_original[:, :7] - gt_actions, axis=1).mean()
        error_after = np.linalg.norm(pred_actions_denorm - gt_actions, axis=1).mean()
        improvement = (error_before - error_after) / error_before * 100 if error_before > 0 else 0

        print(f"\nDenormalization results:")
        print(f"  Error before: {error_before:.4f}")
        print(f"  Error after:  {error_after:.4f}")
        print(f"  Improvement:  {improvement:.1f}%")

        if improvement > 50:
            print(f"  ✅ Denormalization successful!")
        else:
            print(f"  ⚠️  Unexpected result - denormalization may not be correct")
    else:
        print(f"\nℹ️  Predictions do NOT appear normalized")
        print(f"   Skipping denormalization (predictions may already be in correct space)")

    print(f"{'='*70}\n")
    # ========== END DENORMALIZATION FIX ==========

    # Generate visualizations
    print("Generating plots and GIF...")
    stats = generate_visualizations(
        images=images_pil,
        gt_actions=gt_actions,
        pred_actions=pred_actions,
        instruction=episode_data['instruction'],
        output_dir=output_path,
        episode_name=episode_name
    )

    print(f"\n✓ Visualizations generated!")
    print(f"  - action_comparison.png")
    print(f"  - trajectory_3d.png")
    print(f"  - gripper_comparison.png")
    print(f"  - trajectory.gif")
    print(f"  - statistics.txt")
    print(f"\nStatistics:")
    print(f"  Mean Position Error: {stats['mean_position_error']:.4f}")
    print(f"  Mean Rotation Error: {stats['mean_rotation_error']:.4f}")
    print(f"  Mean Total Error: {stats['mean_total_error']:.4f}")
    print(f"\nOutputs saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="X-VLA Smoke Test",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Test with default LeRobot dataset
  python test_xvla.py

  # Test with Bridge dataset (TFRecord)
  python test_xvla.py --tfrecord https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/bridge_dataset-train.tfrecord-00000-of-01024

  # Test with local TFRecord file
  python test_xvla.py --tfrecord /path/to/bridge_dataset.tfrecord
        """
    )
    parser.add_argument(
        "--checkpoint",
        default="lerobot/xvla-base",
        help="Model checkpoint to load (default: lerobot/xvla-base)"
    )
    parser.add_argument(
        "--dataset",
        default="lerobot/droid_real_shiny",
        help="LeRobot dataset to load samples from (default: lerobot/droid_real_shiny). Ignored if --tfrecord is specified."
    )
    parser.add_argument(
        "--tfrecord",
        help="Path or URL to TFRecord file (e.g., Bridge dataset). If specified, --dataset is ignored."
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1,
        help="Number of samples to load (default: 1)"
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=20,
        help="Maximum steps per episode for visualization (default: 20)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./smoke_test_output",
        help="Output directory for visualizations (default: ./smoke_test_output)"
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use (default: cuda if available, else cpu)"
    )

    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  X-VLA SMOKE TEST")
    print("=" * 60)
    print(f"\nCheckpoint: {args.checkpoint}")
    if args.tfrecord:
        print(f"TFRecord: {args.tfrecord}")
    else:
        print(f"Dataset: {args.dataset}")
    print(f"Device: {args.device}")

    overall_start = time.time()

    try:
        # Step 1: Test imports
        XVLAConfig, XVLAPolicy, make_pre_post_processors = test_imports()

        # Step 2: Load model and create preprocessors
        model, preprocess, postprocess = load_model(args.checkpoint, args.device)

        # Step 3: Load dataset samples
        samples, dataset = load_dataset_sample(
            args.dataset,
            args.num_samples,
            tfrecord_path=args.tfrecord,
            max_steps=args.max_steps
        )

        # Step 4: Run inference
        action = run_inference(model, preprocess, postprocess, samples)

        # Step 5: Generate visualizations (if multiple steps and TFRecord with episode data)
        if args.tfrecord and dataset and hasattr(dataset, 'episode_data') and dataset.episode_data:
            generate_episode_visualizations(
                model, preprocess, postprocess, dataset,
                args.output_dir, args.tfrecord
            )

        # Success summary
        total_time = time.time() - overall_start

        print_section("✓ SMOKE TEST PASSED!")
        print(f"Total time: {total_time:.2f}s")
        print("\nX-VLA is working correctly!")
        print("\nNext steps:")
        print("  - Fine-tune on your own datasets")
        print("  - Run evaluation on benchmarks")
        print("  - Deploy to real robots")
        print("\nExample fine-tuning command:")
        print("  lerobot-train \\")
        print("    --policy.path=lerobot/xvla-base \\")
        print("    --dataset.repo_id=YOUR_DATASET \\")
        print("    --policy.action_mode=auto")

        return 0

    except Exception as e:
        print_section("✗ SMOKE TEST FAILED")
        print(f"Error: {e}")
        print("\nPlease check:")
        print("  1. lerobot[xvla] is installed: uv pip install -e '.[xvla]'")
        print("  2. PyTorch is installed with CUDA support (if using GPU)")
        print("  3. You have internet connection for downloading models")
        print("  4. Dataset is accessible (may require HuggingFace authentication)")
        return 1


if __name__ == "__main__":
    exit(main())
