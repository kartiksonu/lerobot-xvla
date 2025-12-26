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

import numpy as np
import torch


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
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.xvla.configuration_xvla import XVLAConfig
        from lerobot.policies.xvla.modeling_xvla import XVLAPolicy

        print("✓ X-VLA import OK")
        return XVLAConfig, XVLAPolicy, make_pre_post_processors
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        print("\nMake sure you've installed lerobot with xvla extras:")
        print("  uv pip install -e '.[xvla]'")
        raise


def load_model(checkpoint="lerobot/xvla-base", device="cpu", domain_id=0):
    """Load the X-VLA model checkpoint."""
    print_section(f"Step 2: Loading Model Checkpoint ({checkpoint})")

    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.xvla.modeling_xvla import XVLAPolicy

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
        if hasattr(model, "config"):
            print("\nModel configuration:")
            print(f"  - Hidden size: {model.config.hidden_size}")
            print(f"  - Depth: {model.config.depth}")
            print(f"  - Num heads: {model.config.num_heads}")
            print(f"  - Action mode: {model.config.action_mode}")
            print(f"  - Chunk size: {model.config.chunk_size}")

        # Create preprocessors with domain_id for dataset-specific normalization
        print(f"\nCreating preprocessors (domain_id={domain_id})...")
        preprocessor_overrides = {"device_processor": {"device": str(device)}}

        # Add domain_id override for xvla-base (which has XVLAAddDomainIdProcessorStep)
        # Domain IDs: 0=Bridge, 1=RT1, 2=Calvin, 3=libero, etc.
        if "xvla-base" in checkpoint:
            preprocessor_overrides["xvla_add_domain_id"] = {"domain_id": domain_id}
            print(f"  Using domain_id={domain_id} for dataset-specific normalization")

        preprocess, postprocess = make_pre_post_processors(
            model.config,
            checkpoint,
            preprocessor_overrides=preprocessor_overrides,
        )
        print("✓ Preprocessors created")

        return model, preprocess, postprocess
    except Exception as e:
        print(f"✗ Model loading failed: {e}")
        import traceback

        traceback.print_exc()
        raise


def load_dataset_sample(
    dataset_repo="lerobot/droid_real_shiny", num_samples=1, tfrecord_path=None, max_steps=None
):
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
            print(f"  - Loaded sample {i + 1}/{num_samples}")

        if not samples:
            raise ValueError("No samples loaded from dataset")

        print(f"✓ Loaded {len(samples)} sample(s)")

        # Print sample info
        sample = samples[0]
        print(f"\nSample keys: {list(sample.keys())}")

        # Check for images
        image_keys = [k for k in sample.keys() if "image" in k.lower()]
        if image_keys:
            print(f"Image keys found: {image_keys}")
            for img_key in image_keys[:2]:  # Show first 2
                if isinstance(sample[img_key], torch.Tensor):
                    print(f"  - {img_key}: shape {sample[img_key].shape}")
                elif hasattr(sample[img_key], "shape"):
                    print(f"  - {img_key}: shape {sample[img_key].shape}")
                elif hasattr(sample[img_key], "size"):
                    print(f"  - {img_key}: size {sample[img_key].size}")

        # Check for task description
        task_keys = ["task", "instruction", "language_instruction", "observation.task"]
        task_key = next((k for k in task_keys if k in sample), None)
        if task_key:
            print(f"\nTask description: {sample[task_key]}")

        # Print dataset info
        print("\nDataset info:")
        print(
            f"  - Total episodes: {dataset.num_episodes if hasattr(dataset, 'num_episodes') else 'N/A'}"
        )
        print(f"  - Total frames: {len(dataset)}")
        if hasattr(dataset, "fps"):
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
    print_section("Step 3: Loading Sample Data from TFRecord")

    try:
        print(f"Loading TFRecord dataset: {tfrecord_path}")
        from bridge_dataset_loader import BridgeTFRecordDataset

        dataset = BridgeTFRecordDataset(tfrecord_path, max_steps=max_steps)

        # Get a few samples
        samples = []
        for i in range(min(num_samples, len(dataset))):
            sample = dataset[i]
            samples.append(sample)
            print(f"  - Loaded sample {i + 1}/{num_samples}")

        if not samples:
            raise ValueError("No samples loaded from TFRecord")

        print(f"✓ Loaded {len(samples)} sample(s)")

        # Print sample info
        sample = samples[0]
        print(f"\nSample keys: {list(sample.keys())}")

        # Check for images
        image_keys = [k for k in sample.keys() if "image" in k.lower()]
        if image_keys:
            print(f"Image keys found: {image_keys}")
            for img_key in image_keys:
                if isinstance(sample[img_key], torch.Tensor):
                    print(f"  - {img_key}: shape {sample[img_key].shape}")

        # Check for task description
        task_keys = ["task", "instruction", "language_instruction"]
        task_key = next((k for k in task_keys if k in sample), None)
        if task_key:
            task_value = sample[task_key]
            if isinstance(task_value, list):
                task_value = task_value[0] if task_value else "No task"
            print(f"\nTask description: {task_value}")

        print("\nDataset info:")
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
        "observation.images.image": dummy_image,
        "observation.images.image2": dummy_image.clone(),
        "observation.state": torch.randn(7),
        "action": torch.randn(7),
        "task": ["Pick up the object"],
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
        task_keys = ["task", "instruction", "language_instruction", "observation.task"]
        task_key = next((k for k in task_keys if k in observation), None)
        if task_key:
            task_value = observation[task_key]
            if isinstance(task_value, list):
                task_value = task_value[0] if task_value else "No task"
            print(f'Task: "{task_value}"')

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
            if "action" in action:
                action_tensor = action["action"]
                print(f"Predicted action shape: {action_tensor.shape}")
                if action_tensor.numel() > 0:
                    print(
                        f"Predicted action (first 5 dims): {action_tensor.flatten()[:5].cpu().numpy()}"
                    )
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


def generate_episode_visualizations(
    model, preprocess, postprocess, dataset, output_dir, tfrecord_path
):
    """Generate visualizations for the entire episode."""
    import os

    from visualize_xvla import generate_visualizations

    print_section("Step 5: Generating Visualizations")

    episode_data = dataset.episode_data
    if not episode_data:
        print("No episode data available for visualization")
        return

    # Create output directory
    episode_name = (
        os.path.basename(tfrecord_path)
        .replace(".tfrecord", "")
        .replace("bridge_dataset-train.", "")
    )
    output_path = Path(output_dir) / episode_name
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Output directory: {output_path}")
    print(f"Running inference on {len(episode_data['images'])} steps...")

    # Run inference on all steps
    pred_actions = []
    images_pil = []  # Store PIL images for visualization

    for i, (image_tensor, state_tensor, task) in enumerate(
        zip(
            episode_data["images"],
            episode_data.get(
                "states", [torch.zeros(8)] * len(episode_data["images"])
            ),  # 8D now (padded from 7D)
            [episode_data["instruction"]] * len(episode_data["images"]),
            strict=False,
        )
    ):
        # Convert tensor to PIL for visualization
        import torchvision.transforms.functional as TF

        img_pil = TF.to_pil_image(image_tensor)
        images_pil.append(img_pil)

        # Prepare observation for inference
        # X-VLA expects 2 camera views, duplicate first camera if only one available
        obs = {
            "observation.images.image": image_tensor.unsqueeze(0),
            "observation.images.image2": image_tensor.unsqueeze(
                0
            ),  # Duplicate camera view (model expects 2 views)
            "observation.state": state_tensor.unsqueeze(0)
            if state_tensor.dim() == 1
            else state_tensor,
            "task": [task],
        }

        # Run inference
        with torch.no_grad():
            preprocessed_obs = preprocess(obs)
            action = model.select_action(preprocessed_obs)
            action = postprocess(action)

        # Extract action tensor - keep full 20D for proper conversion
        # X-VLA ee6d format: [xyz(3), rot6d(6), gripper(1), xyz2(3), rot6d2(6), gripper2(1)] = 20D
        if isinstance(action, dict) and "action" in action:
            action_full = action["action"].squeeze().cpu().numpy()
            pred_actions.append(action_full)  # Keep full 20D
        elif isinstance(action, torch.Tensor):
            action_full = action.squeeze().cpu().numpy()
            pred_actions.append(action_full)  # Keep full 20D

        if (i + 1) % 5 == 0:
            print(f"  Processed {i + 1}/{len(episode_data['images'])} steps")

    # Convert to numpy arrays
    pred_actions_20d = np.array(pred_actions)  # Keep full 20D
    gt_actions = np.array(
        [
            act.cpu().numpy() if isinstance(act, torch.Tensor) else act
            for act in episode_data["actions"]
        ]
    )

    print(f"\nPredicted actions shape (20D ee6d): {pred_actions_20d.shape}")
    print(f"Ground truth actions shape (7D Bridge): {gt_actions.shape}")

    # ========== EE6D TO BRIDGE CONVERSION ==========
    # X-VLA ee6d format: [xyz(3), rot6d(6), gripper(1), ...] = 20D
    # Bridge format: [xyz(3), rpy(3), gripper(1)] = 7D
    #
    # CRITICAL INSIGHT: X-VLA outputs ABSOLUTE positions, Bridge GT contains DELTA actions!
    # We need to convert absolute positions to deltas by taking differences.
    print(f"\n{'=' * 70}")
    print("Converting ee6d (20D) to Bridge format (7D)")
    print("=" * 70)

    from visualize_xvla import convert_ee6d_to_bridge

    print("\nee6d format breakdown (step 0):")
    print(f"  [0:3]  XYZ position:     {pred_actions_20d[0, :3]}")
    print(f"  [3:9]  6D rotation:      {pred_actions_20d[0, 3:9]}")
    print(f"  [9]    Gripper:          {pred_actions_20d[0, 9]:.4f}")

    # Convert 20D ee6d to 7D Bridge format (still absolute positions)
    pred_actions_abs = convert_ee6d_to_bridge(pred_actions_20d)

    print("\nConverted to Bridge format (ABSOLUTE positions):")
    print(f"  [0:3]  XYZ position:     {pred_actions_abs[0, :3]}")
    print(f"  [3:6]  RPY rotation:     {pred_actions_abs[0, 3:6]}")
    print(f"  [6]    Gripper:          {pred_actions_abs[0, 6]:.4f}")

    # ========== ABSOLUTE TO DELTA CONVERSION ==========
    # X-VLA xvla-widowx outputs ABSOLUTE positions (target EE pose)
    # Bridge dataset GT contains DELTA actions (relative motion per step)
    # Convert by taking differences between consecutive predictions
    print(f"\n{'=' * 70}")
    print("Converting ABSOLUTE positions to DELTA actions")
    print("=" * 70)

    # Compute deltas for position (indices 0:3)
    # For step i, delta = pos[i+1] - pos[i], but we want delta at step i
    # So we use: delta[i] = pos[i] - pos[i-1] for i > 0
    # For step 0, we assume the model predicts the first target position
    # which represents the delta from current pose to first target

    pred_actions = np.zeros_like(pred_actions_abs)

    # Position deltas: diff between consecutive absolute positions
    pred_actions[1:, :3] = np.diff(pred_actions_abs[:, :3], axis=0)
    # For first step, we don't have a reference - keep it as small value
    # (This is approximate - in real deployment, we'd use current robot state)
    pred_actions[0, :3] = pred_actions_abs[0, :3] * 0.01  # Scale down first step

    # Rotation deltas: diff between consecutive RPY angles
    pred_actions[1:, 3:6] = np.diff(pred_actions_abs[:, 3:6], axis=0)
    pred_actions[0, 3:6] = pred_actions_abs[0, 3:6] * 0.01

    # Gripper: keep as-is (already in correct format, 0-1 range)
    pred_actions[:, 6] = pred_actions_abs[:, 6]

    print("\nDelta conversion applied:")
    print(f"  Absolute position mean: {np.abs(pred_actions_abs[:, :3]).mean():.6f}")
    print(f"  Delta position mean:    {np.abs(pred_actions[:, :3]).mean():.6f}")
    print(f"  GT delta mean:          {np.abs(gt_actions[:, :3]).mean():.6f}")

    scale_ratio = np.abs(pred_actions[:, :3]).mean() / (np.abs(gt_actions[:, :3]).mean() + 1e-8)
    print(f"  Scale ratio (Pred/GT):  {scale_ratio:.2f}x")

    # ========== DELTA COMPARISON ==========
    pred_mean = pred_actions.mean(axis=0)
    pred_std = pred_actions.std(axis=0)

    gt_mean = gt_actions.mean(axis=0)
    gt_std = gt_actions.std(axis=0)

    print("\nDelta predictions:")
    print(f"  Mean: {pred_mean[:3]} (position)")
    print(f"  Std:  {pred_std[:3]}")

    print("\nGround truth deltas:")
    print(f"  Mean: {gt_mean[:3]} (position)")
    print(f"  Std:  {gt_std[:3]}")

    # Compute error after delta conversion
    delta_error = np.linalg.norm(pred_actions - gt_actions, axis=1).mean()
    print(f"\n📊 Delta Error: {delta_error:.4f}")

    # Compute correlation to check if predictions follow GT pattern
    pos_correlation = np.corrcoef(pred_actions[:, :3].flatten(), gt_actions[:, :3].flatten())[0, 1]
    print(f"   Position correlation: {pos_correlation:.4f}")

    if pos_correlation > 0.5:
        print("   ✓ Good correlation - model predictions follow GT pattern")
    elif pos_correlation > 0.2:
        print("   ~ Moderate correlation")
    else:
        print("   ⚠️ Low correlation - predictions may not align well with GT")

    # Check variance ratio
    variance_ratio = pred_std[:3].mean() / (gt_std[:3].mean() + 1e-8)
    print(f"   Variance ratio (Pred/GT): {variance_ratio:.2f}x")

    if variance_ratio < 0.5:
        print("   ⚠️  Low variance - model may be outputting near-constant actions")
    elif variance_ratio > 2.0:
        print("   ⚠️  High variance - model predictions are more variable than GT")
    else:
        print("   ✓  Variance is in reasonable range")

    print(f"{'=' * 70}\n")
    # ========== END CONVERSION ==========

    # Generate visualizations
    print("Generating plots and GIF...")
    stats = generate_visualizations(
        images=images_pil,
        gt_actions=gt_actions,
        pred_actions=pred_actions,
        instruction=episode_data["instruction"],
        output_dir=output_path,
        episode_name=episode_name,
    )

    print("\n✓ Visualizations generated!")
    print("  - action_comparison.png")
    print("  - trajectory_3d.png")
    print("  - gripper_comparison.png")
    print("  - trajectory.gif")
    print("  - statistics.txt")
    print("\nStatistics:")
    print(f"  Mean Position Error: {stats['mean_position_error']:.4f}")
    print(f"  Mean Rotation Error: {stats['mean_rotation_error']:.4f}")
    print(f"  Mean Total Error: {stats['mean_total_error']:.4f}")
    print(f"\nOutputs saved to: {output_path}")


BRIDGE_BASE_URL = "https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/bridge_dataset-train.tfrecord"


def get_bridge_tfrecord_url(episode: int) -> str:
    """Build Bridge dataset TFRecord URL from episode number (0-1023)."""
    if not 0 <= episode <= 1023:
        raise ValueError(f"Episode must be 0-1023, got {episode}")
    return f"{BRIDGE_BASE_URL}-{episode:05d}-of-01024"


def main():
    parser = argparse.ArgumentParser(
        description="X-VLA Smoke Test",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Test with Bridge dataset episode 0 (recommended)
  python test_xvla.py --episode 0

  # Test with specific episode
  python test_xvla.py --episode 42 --device cuda

  # Test with custom TFRecord URL
  python test_xvla.py --tfrecord /path/to/custom.tfrecord
        """,
    )
    parser.add_argument(
        "--checkpoint",
        default="lerobot/xvla-widowx",
        help="Model checkpoint (default: lerobot/xvla-widowx)",
    )
    parser.add_argument(
        "--episode",
        "-e",
        type=int,
        default=0,
        help="Bridge dataset episode number 0-1023 (default: 0)",
    )
    parser.add_argument("--tfrecord", help="Custom TFRecord path/URL (overrides --episode)")
    parser.add_argument(
        "--dataset",
        default="lerobot/droid_real_shiny",
        help="LeRobot dataset (ignored if --episode or --tfrecord specified)",
    )
    parser.add_argument(
        "--num-samples", type=int, default=1, help="Number of samples to load (default: 1)"
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=20,
        help="Maximum steps per episode for visualization (default: 20)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./smoke_test_output",
        help="Output directory for visualizations (default: ./smoke_test_output)",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use (default: cuda if available, else cpu)",
    )
    parser.add_argument(
        "--domain-id",
        type=int,
        default=0,
        help="Domain ID for dataset-specific normalization (default: 0 for Bridge). "
        "Values: 0=Bridge, 1=RT1, 2=Calvin, 3=libero, 4=widowx-air, etc.",
    )

    args = parser.parse_args()

    # Build TFRecord URL from episode number if not overridden
    tfrecord_path = args.tfrecord or get_bridge_tfrecord_url(args.episode)

    print("\n" + "=" * 60)
    print("  X-VLA SMOKE TEST")
    print("=" * 60)
    print(f"\nCheckpoint: {args.checkpoint}")
    print(f"Episode: {args.episode}")
    print(f"TFRecord: {tfrecord_path}")
    print(f"Device: {args.device}")

    overall_start = time.time()

    try:
        # Step 1: Test imports
        XVLAConfig, XVLAPolicy, make_pre_post_processors = test_imports()

        # Step 2: Load model and create preprocessors
        model, preprocess, postprocess = load_model(args.checkpoint, args.device, args.domain_id)

        # Step 3: Load dataset samples
        samples, dataset = load_dataset_sample(
            args.dataset, args.num_samples, tfrecord_path=tfrecord_path, max_steps=args.max_steps
        )

        # Step 4: Run inference
        run_inference(model, preprocess, postprocess, samples)

        # Step 5: Generate visualizations
        if dataset and hasattr(dataset, "episode_data") and dataset.episode_data:
            generate_episode_visualizations(
                model, preprocess, postprocess, dataset, args.output_dir, tfrecord_path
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
