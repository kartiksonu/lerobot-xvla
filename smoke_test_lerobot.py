#!/usr/bin/env python3
"""
X-VLA Smoke Test on LeRobot SO101 Data

=============================================================================
PIPELINE OVERVIEW
=============================================================================

This script runs X-VLA inference on LeRobot SO101 data stored in TFRecord format.

Key challenge:
  - LeRobot SO101 data: 15 fps, tiny per-frame deltas (~0.003m)
  - X-VLA training data (Bridge): ~3 fps, larger deltas (~0.015m)

Solution: DOWNSAMPLE the data and RECOMPUTE action deltas as cumulative
changes between downsampled frames.

=============================================================================
THE 5 STEPS
=============================================================================

  STEP 1: LOAD DATA
          Read episode from SO101 TFRecord (images, states, actions, instruction)

  STEP 2: DOWNSAMPLE & COMPUTE CUMULATIVE DELTAS
          - Take every Nth frame (e.g., N=7 for 15fps -> 2.14fps)
          - Recompute action deltas: action[i] = state[i] - state[i-1]
          - This makes deltas ~5x larger, matching Bridge scale

  STEP 3: LOAD X-VLA MODEL
          Load X-VLA checkpoint with preprocessors

  STEP 4: RUN INFERENCE
          For each frame, predict action using X-VLA
          - Duplicate single camera for X-VLA's expected 2 views
          - Convert ee6d (20D) output to Bridge (7D) format
          - Convert absolute positions to delta actions

  STEP 5: GENERATE VISUALIZATIONS
          - Action comparison plots
          - 3D trajectory visualization
          - Animated GIF
          - Statistics file

=============================================================================
USAGE
=============================================================================

  # Basic run (Episode 0, recommended downsampling)
  python smoke_test_lerobot.py --episode 0 --skip-frames 7

  # Without downsampling (tiny deltas, not recommended)
  python smoke_test_lerobot.py --episode 0 --skip-frames 1

  # Custom TFRecord
  python smoke_test_lerobot.py --tfrecord data/custom.tfrecord --episode 5

  # All options
  python smoke_test_lerobot.py --help

=============================================================================
"""

import argparse
import io
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

# Suppress TF warnings
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'


# =============================================================================
# CONFIGURATION
# =============================================================================

SCRIPT_DIR = Path(__file__).parent
DEFAULT_TFRECORD = SCRIPT_DIR / "data/so101_offline_eval_top.tfrecord"
DEFAULT_CHECKPOINT = "lerobot/xvla-widowx"

# LeRobot original framerate
LEROBOT_FPS = 15

# Bridge dataset average XYZ delta magnitude (for scale comparison)
BRIDGE_XYZ_MAG = 0.0158


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class EpisodeData:
    """Container for a single episode's data."""
    images: list                   # List of torch tensors [C, H, W]
    actions: np.ndarray            # Action deltas [N, 7]: xyz_delta, rpy_delta, gripper
    states: np.ndarray             # Absolute states [N, 7]: xyz, rpy, gripper
    instruction: str               # Language instruction
    episode_id: str                # Episode identifier
    original_length: int           # Original number of frames (before downsampling)
    downsampled: bool              # Whether data was downsampled
    skip_frames: int               # Downsampling factor used
    effective_fps: float           # Effective framerate after downsampling
    pil_images: list = None        # List of PIL images for visualization


# =============================================================================
# STEP 1: LOAD SO101 TFRECORD DATA
# =============================================================================

def decode_image(image_bytes: bytes) -> Optional[Image.Image]:
    """Decode JPEG bytes to PIL Image."""
    try:
        return Image.open(io.BytesIO(image_bytes))
    except Exception as e:
        print(f"  [WARNING] Failed to decode image: {e}")
        return None


def load_episode_from_tfrecord(
    tfrecord_path: Path,
    episode_index: int = 0
) -> tuple[Optional[EpisodeData], int]:
    """
    STEP 1: Load raw episode data from SO101 TFRecord.

    SO101 TFRecord structure (per episode):
        - steps/observation/image_0: JPEG bytes (flattened)
        - steps/action: Flattened float array [N*7]
        - steps/observation/state: Flattened float array [N*7]
        - steps/language_instruction: Single instruction string
        - episode_metadata/episode_id: Episode identifier

    Args:
        tfrecord_path: Path to TFRecord file
        episode_index: Which episode to load (0-indexed)

    Returns:
        Tuple of (EpisodeData or None, total_episode_count)
    """
    print(f"\n{'='*70}")
    print("STEP 1: LOAD DATA")
    print(f"{'='*70}")
    print(f"  TFRecord: {tfrecord_path}")
    print(f"  Target episode index: {episode_index}")

    dataset = tf.data.TFRecordDataset(str(tfrecord_path))
    total_episodes = 0
    episode_data = None

    for idx, raw_record in enumerate(dataset):
        total_episodes += 1

        if idx != episode_index:
            continue

        # Parse the TFRecord example
        example = tf.train.Example()
        example.ParseFromString(raw_record.numpy())
        features = example.features.feature

        # --- Extract instruction ---
        instruction = "do something"
        if 'steps/language_instruction' in features:
            bytes_val = features['steps/language_instruction'].bytes_list.value
            if bytes_val:
                instruction = bytes_val[0].decode('utf-8')

        # --- Extract images ---
        # SO101 format: images stored as individual bytes in bytes_list
        images = []
        pil_images = []  # Keep PIL images for visualization
        if 'steps/observation/image_0' in features:
            img_bytes_list = features['steps/observation/image_0'].bytes_list.value
            for img_bytes in img_bytes_list:
                pil_img = decode_image(img_bytes)
                if pil_img is not None:
                    pil_images.append(pil_img)
                    # Convert to torch tensor [C, H, W] in [0, 1]
                    img_array = np.array(pil_img)
                    img_tensor = torch.from_numpy(img_array).float() / 255.0
                    if img_tensor.dim() == 3 and img_tensor.shape[2] == 3:
                        img_tensor = img_tensor.permute(2, 0, 1)  # HWC -> CHW
                    images.append(img_tensor)

        num_frames = len(images)
        if num_frames == 0:
            print(f"  [ERROR] No images found in episode {episode_index}")
            continue

        # --- Extract states (7D: xyz, rpy, gripper) ---
        states = np.zeros((num_frames, 7), dtype=np.float32)
        if 'steps/observation/state' in features:
            state_floats = list(features['steps/observation/state'].float_list.value)
            dim = len(state_floats) // num_frames
            states = np.array(state_floats, dtype=np.float32).reshape(num_frames, dim)
            if dim > 7:
                states = states[:, :7]

        # --- Extract actions (7D: xyz_delta, rpy_delta, gripper) ---
        actions = np.zeros((num_frames, 7), dtype=np.float32)
        if 'steps/action' in features:
            action_floats = list(features['steps/action'].float_list.value)
            dim = len(action_floats) // num_frames
            actions = np.array(action_floats, dtype=np.float32).reshape(num_frames, dim)
            if dim > 7:
                actions = actions[:, :7]

        # --- Extract episode ID ---
        episode_id = str(episode_index)
        if 'episode_metadata/episode_id' in features:
            feat = features['episode_metadata/episode_id']
            if feat.bytes_list.value:
                episode_id = feat.bytes_list.value[0].decode('utf-8')
            elif feat.int64_list.value:
                episode_id = str(feat.int64_list.value[0])

        episode_data = EpisodeData(
            images=images,
            actions=actions,
            states=states,
            instruction=instruction,
            episode_id=episode_id,
            original_length=num_frames,
            downsampled=False,
            skip_frames=1,
            effective_fps=LEROBOT_FPS,
            pil_images=pil_images
        )

        print(f"  Episode ID: {episode_id}")
        print(f"  Instruction: '{instruction}'")
        print(f"  Frames loaded: {num_frames}")
        print(f"  Action shape: {actions.shape}")
        print(f"  State shape: {states.shape}")
        print(f"  Image size: {pil_images[0].size if pil_images else 'N/A'}")
        break

    print(f"  Total episodes in file: {total_episodes}")

    if episode_data is None and episode_index >= total_episodes:
        print(f"  [ERROR] Episode index {episode_index} out of range (max: {total_episodes-1})")

    return episode_data, total_episodes


# =============================================================================
# STEP 2: DOWNSAMPLE & COMPUTE CUMULATIVE DELTAS
# =============================================================================

def downsample_episode(episode: EpisodeData, skip_frames: int) -> EpisodeData:
    """
    STEP 2: Downsample episode and recompute action deltas.

    WHY THIS IS NECESSARY:
    ----------------------
    LeRobot data is recorded at 15 fps, resulting in very small per-frame
    deltas (~0.003m per frame). X-VLA was trained on Bridge data at
    ~3 fps with larger deltas (~0.015m per frame).

    THE KEY INSIGHT:
    ----------------
    If we downsample from 15fps to ~2fps (skip_frames=7), we compute
    the ACTION as the difference between consecutive downsampled states.

    Original 15fps:
        S0 --0.003m--> S1 --0.003m--> ... --0.003m--> S7

    After downsampling (skip_frames=7):
        S0 -------------------- 0.021m --------------------> S7
                            action = S7 - S0

    Args:
        episode: Original episode data
        skip_frames: Take every Nth frame (1 = no downsampling)

    Returns:
        New EpisodeData with downsampled data and recomputed deltas
    """
    if skip_frames <= 1:
        print(f"\n{'='*70}")
        print("STEP 2: DOWNSAMPLE (SKIPPED - skip_frames=1)")
        print(f"{'='*70}")
        print("  No downsampling requested. Using original 15fps data.")
        print("  [WARNING] Action deltas will be ~5x smaller than Bridge scale!")
        return episode

    print(f"\n{'='*70}")
    print("STEP 2: DOWNSAMPLE & COMPUTE CUMULATIVE DELTAS")
    print(f"{'='*70}")
    print(f"  Original frames: {len(episode.images)}")
    print(f"  Skip factor: {skip_frames}")
    print(f"  Original fps: {LEROBOT_FPS} Hz")
    print(f"  Target fps: {LEROBOT_FPS / skip_frames:.2f} Hz")

    # --- Downsample images and states ---
    downsampled_images = episode.images[::skip_frames]
    downsampled_pil_images = episode.pil_images[::skip_frames]
    downsampled_states = episode.states[::skip_frames]

    num_frames = len(downsampled_images)
    print(f"  Downsampled frames: {num_frames}")

    # --- Recompute action deltas between consecutive downsampled states ---
    new_actions = np.zeros((num_frames, 7), dtype=np.float32)

    for i in range(1, num_frames):
        # Position delta: xyz[i] - xyz[i-1]
        new_actions[i, 0] = downsampled_states[i, 0] - downsampled_states[i-1, 0]  # X
        new_actions[i, 1] = downsampled_states[i, 1] - downsampled_states[i-1, 1]  # Y
        new_actions[i, 2] = downsampled_states[i, 2] - downsampled_states[i-1, 2]  # Z

        # Rotation delta with angle wrapping to [-pi, pi]
        for j in range(3, 6):
            delta = downsampled_states[i, j] - downsampled_states[i-1, j]
            new_actions[i, j] = (delta + np.pi) % (2 * np.pi) - np.pi

        # Gripper: use absolute value (not delta)
        new_actions[i, 6] = downsampled_states[i, 6]

    # First frame gripper
    new_actions[0, 6] = downsampled_states[0, 6]

    # --- Compute and display statistics ---
    xyz_magnitudes = np.linalg.norm(new_actions[1:, :3], axis=1)
    mean_xyz_mag = np.mean(xyz_magnitudes) if len(xyz_magnitudes) > 0 else 0

    ratio = mean_xyz_mag / BRIDGE_XYZ_MAG if BRIDGE_XYZ_MAG > 0 else 0

    print(f"\n  Action delta statistics (after recomputation):")
    print(f"    Mean XYZ magnitude: {mean_xyz_mag:.5f} m")
    print(f"    Bridge XYZ magnitude: {BRIDGE_XYZ_MAG:.5f} m")
    print(f"    Ratio to Bridge: {ratio:.0%}")

    if ratio < 0.7:
        print(f"    [WARNING] Deltas still smaller than Bridge. Consider larger skip_frames.")
    elif ratio > 1.5:
        print(f"    [WARNING] Deltas larger than Bridge. Consider smaller skip_frames.")
    else:
        print(f"    [OK] Deltas are in similar range to Bridge data.")

    return EpisodeData(
        images=downsampled_images,
        actions=new_actions,
        states=downsampled_states,
        instruction=episode.instruction,
        episode_id=episode.episode_id,
        original_length=episode.original_length,
        downsampled=True,
        skip_frames=skip_frames,
        effective_fps=LEROBOT_FPS / skip_frames,
        pil_images=downsampled_pil_images
    )


# =============================================================================
# STEP 3: LOAD X-VLA MODEL
# =============================================================================

def load_xvla_model(checkpoint: str, device: str, domain_id: int = 0):
    """
    STEP 3: Load X-VLA model and create preprocessors.

    Args:
        checkpoint: HuggingFace checkpoint name or path
        device: Device to use (cuda/cpu)
        domain_id: Domain ID for dataset-specific normalization

    Returns:
        Tuple of (model, preprocess_fn, postprocess_fn)
    """
    print(f"\n{'='*70}")
    print("STEP 3: LOAD X-VLA MODEL")
    print(f"{'='*70}")
    print(f"  Checkpoint: {checkpoint}")
    print(f"  Device: {device}")
    print(f"  Domain ID: {domain_id}")

    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.xvla.modeling_xvla import XVLAPolicy

    start_time = time.time()

    model = XVLAPolicy.from_pretrained(checkpoint)
    model = model.to(device)
    model.eval()

    load_time = time.time() - start_time
    print(f"  Model loaded in {load_time:.2f}s")

    # Print model info
    if hasattr(model, "config"):
        print(f"\n  Model configuration:")
        print(f"    Hidden size: {model.config.hidden_size}")
        print(f"    Action mode: {model.config.action_mode}")
        print(f"    Chunk size: {model.config.chunk_size}")

    # Create preprocessors
    preprocessor_overrides = {"device_processor": {"device": str(device)}}
    if "xvla-base" in checkpoint:
        preprocessor_overrides["xvla_add_domain_id"] = {"domain_id": domain_id}

    preprocess, postprocess = make_pre_post_processors(
        model.config,
        checkpoint,
        preprocessor_overrides=preprocessor_overrides,
    )
    print("  Preprocessors created")

    return model, preprocess, postprocess


# =============================================================================
# STEP 4: RUN INFERENCE
# =============================================================================

def rotation_6d_to_matrix(rot6d):
    """Convert 6D rotation representation to rotation matrix."""
    a1 = rot6d[..., :3]
    a2 = rot6d[..., 3:6]

    b1 = a1 / (np.linalg.norm(a1, axis=-1, keepdims=True) + 1e-8)
    b2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = b2 / (np.linalg.norm(b2, axis=-1, keepdims=True) + 1e-8)
    b3 = np.cross(b1, b2)

    return np.stack([b1, b2, b3], axis=-1)


def rotation_matrix_to_euler(rot_matrix, seq="xyz"):
    """Convert rotation matrix to Euler angles (RPY)."""
    original_shape = rot_matrix.shape[:-2]
    rot_matrix_flat = rot_matrix.reshape(-1, 3, 3)

    euler_angles = []
    for R in rot_matrix_flat:
        try:
            r = Rotation.from_matrix(R)
            angles = r.as_euler(seq, degrees=False)
        except Exception:
            angles = np.zeros(3)
        euler_angles.append(angles)

    return np.array(euler_angles).reshape(*original_shape, 3)


def convert_ee6d_to_bridge(pred_actions_20d):
    """
    Convert X-VLA ee6d format (20D) to Bridge format (7D).

    X-VLA ee6d: [xyz(3), rot6d(6), gripper(1), xyz2(3), rot6d2(6), gripper2(1)] = 20D
    Bridge: [xyz(3), rpy(3), gripper(1)] = 7D
    """
    num_steps = pred_actions_20d.shape[0]
    bridge_actions = np.zeros((num_steps, 7))

    # XYZ position
    bridge_actions[:, :3] = pred_actions_20d[:, :3]

    # Convert 6D rotation to RPY
    rot6d = pred_actions_20d[:, 3:9]
    rot_matrices = rotation_6d_to_matrix(rot6d)
    rpy = rotation_matrix_to_euler(rot_matrices, seq="xyz")
    bridge_actions[:, 3:6] = rpy

    # Gripper
    bridge_actions[:, 6] = pred_actions_20d[:, 9]

    return bridge_actions


def convert_absolute_to_delta(pred_actions_abs):
    """
    Convert absolute positions to delta actions.

    X-VLA outputs ABSOLUTE positions (target EE pose).
    We need DELTA actions (relative motion per step).
    """
    pred_deltas = np.zeros_like(pred_actions_abs)

    # Position deltas
    pred_deltas[1:, :3] = np.diff(pred_actions_abs[:, :3], axis=0)
    pred_deltas[0, :3] = pred_actions_abs[0, :3] * 0.01  # Scale down first step

    # Rotation deltas
    pred_deltas[1:, 3:6] = np.diff(pred_actions_abs[:, 3:6], axis=0)
    pred_deltas[0, 3:6] = pred_actions_abs[0, 3:6] * 0.01

    # Gripper: keep as-is (absolute value)
    pred_deltas[:, 6] = pred_actions_abs[:, 6]

    return pred_deltas


def run_inference(model, preprocess, postprocess, episode: EpisodeData, device: str, num_queries: int = 1):
    """
    STEP 4: Run X-VLA inference on episode with multi-query support.

    For each frame:
      1. Prepare observation (duplicate single camera for X-VLA's 2-view input)
      2. Run model forward pass N times (num_queries) to capture variance
      3. Get FULL action chunk (30 actions) instead of just first action
      4. Convert ee6d (20D) output to Bridge (7D) format
      5. Convert absolute positions to delta actions

    MULTI-QUERY MODE:
    -----------------
    X-VLA uses flow matching which starts from random noise (torch.randn).
    By running inference multiple times, we get different action samples
    due to different initial noise vectors. This reveals the model's
    uncertainty/variance in its predictions.

    ACTION CHUNKS:
    --------------
    X-VLA outputs 30 actions per inference (chunk_size=30), predicting
    a full trajectory horizon. We now capture all 30 actions instead of
    just the first one.

    Args:
        model: X-VLA model
        preprocess: Preprocessing function
        postprocess: Postprocessing function
        episode: Episode data
        device: Torch device
        num_queries: Number of times to query model per frame (default: 1)

    Returns:
        Tuple of (pred_actions_delta, pred_actions_absolute, all_queries, all_chunks)
        - pred_actions_delta: Mean delta actions [N, 7] (first action of each chunk)
        - pred_actions_absolute: Mean absolute actions [N, 7]
        - all_queries: All first actions [N, num_queries, 7] (delta)
        - all_chunks: Full action chunks [N, num_queries, chunk_size, 7] (absolute)
    """
    print(f"\n{'='*70}")
    print("STEP 4: RUN INFERENCE")
    print(f"{'='*70}")
    print(f"  Instruction: '{episode.instruction}'")
    print(f"  Frames to process: {len(episode.images)}")
    print(f"  Queries per frame: {num_queries}")

    # Get chunk size from model config
    chunk_size = model.config.chunk_size
    print(f"  Action chunk size: {chunk_size}")

    if num_queries > 1:
        print(f"  Total chunk predictions: {len(episode.images)} × {num_queries} = {len(episode.images) * num_queries}")

    # Store all chunks for each frame: [num_frames, num_queries, chunk_size, 20]
    all_chunks_20d = []

    for i, image_tensor in enumerate(episode.images):
        # Prepare observation
        # X-VLA expects 2 camera views - duplicate single camera
        state_tensor = torch.from_numpy(episode.states[i]).float()
        # Pad state from 7D to 8D if needed
        if state_tensor.shape[0] == 7:
            state_tensor = torch.cat([state_tensor, torch.zeros(1)], dim=0)

        obs = {
            "observation.images.image": image_tensor.unsqueeze(0),
            "observation.images.image2": image_tensor.unsqueeze(0),  # Duplicate
            "observation.state": state_tensor.unsqueeze(0),
            "task": [episode.instruction],
        }

        # Preprocess once per frame
        with torch.no_grad():
            preprocessed_obs = preprocess(obs)

        # Query model multiple times
        # NOTE: torch.manual_seed() is intentionally NOT called here
        # This allows X-VLA's flow matching to use different random noise
        # for each query, producing varied action samples
        frame_chunks = []
        for q in range(num_queries):
            # Reset model's action queue to force fresh generation
            model.reset()

            with torch.no_grad():
                # Use predict_action_chunk to get ALL 30 actions in the chunk
                action_chunk = model.predict_action_chunk(preprocessed_obs)
                # action_chunk shape: [batch=1, chunk_size, action_dim=20]

                # Postprocess each action in the chunk
                # Note: postprocess expects single actions, so we process each
                chunk_np = action_chunk.squeeze(0).cpu().numpy()  # [chunk_size, 20]

            frame_chunks.append(chunk_np)

        all_chunks_20d.append(frame_chunks)

        if (i + 1) % 5 == 0 or i == len(episode.images) - 1:
            print(f"  Processed {i+1}/{len(episode.images)} frames...")

    # Convert to numpy: [num_frames, num_queries, chunk_size, 20]
    all_chunks_20d = np.array(all_chunks_20d)
    print(f"  Raw predictions shape: {all_chunks_20d.shape}")
    print(f"    = [frames, queries, chunk_size, action_dim]")

    # Convert each chunk from ee6d (20D) to Bridge (7D)
    print("\n  Converting ee6d (20D) -> Bridge (7D)...")
    num_frames = all_chunks_20d.shape[0]
    all_chunks_7d_abs = np.zeros((num_frames, num_queries, chunk_size, 7))

    for f in range(num_frames):
        for q in range(num_queries):
            # Convert each action in the chunk
            all_chunks_7d_abs[f, q, :, :] = convert_ee6d_to_bridge(all_chunks_20d[f, q, :, :])

    # Extract first actions for backward compatibility
    # all_queries_7d_abs: [N, num_queries, 7]
    all_queries_7d_abs = all_chunks_7d_abs[:, :, 0, :]

    # Convert absolute to delta for first actions
    print("  Converting absolute -> delta (first actions)...")
    all_queries_7d_delta = np.zeros_like(all_queries_7d_abs)
    for q in range(num_queries):
        all_queries_7d_delta[:, q, :] = convert_absolute_to_delta(all_queries_7d_abs[:, q, :])

    # Compute mean across queries (first action only)
    pred_actions_abs = np.mean(all_queries_7d_abs, axis=1)  # [N, 7]
    pred_actions_delta = np.mean(all_queries_7d_delta, axis=1)  # [N, 7]

    # Print statistics
    print(f"\n  Prediction statistics:")
    print(f"    Absolute position mean: {np.abs(pred_actions_abs[:, :3]).mean():.6f}")
    print(f"    Delta position mean: {np.abs(pred_actions_delta[:, :3]).mean():.6f}")
    print(f"    GT delta mean: {np.abs(episode.actions[:, :3]).mean():.6f}")

    if num_queries > 1:
        # Show variance across queries
        std_across_queries = np.std(all_queries_7d_delta[:, :, :3], axis=1).mean()
        print(f"    Std across {num_queries} queries (XYZ): {std_across_queries:.6f}")

    # Also compute chunk statistics
    print(f"\n  Chunk statistics:")
    print(f"    Mean chunk horizon XYZ range: {np.abs(all_chunks_7d_abs[:, :, :, :3]).max(axis=2).mean():.6f}")

    return pred_actions_delta, pred_actions_abs, all_queries_7d_delta, all_chunks_7d_abs


# =============================================================================
# SAVE INFERENCE DATA
# =============================================================================

def save_inference_data(
    output_dir: Path,
    episode: EpisodeData,
    pred_actions_delta: np.ndarray,
    pred_actions_abs: np.ndarray,
    all_queries: np.ndarray,
    all_chunks: np.ndarray,
    args
) -> Path:
    """
    Save all inference data to a compressed .npz file for later analysis.

    This allows regenerating plots without re-running expensive inference.

    Saved data:
    -----------
    Metadata:
        - episode_id, instruction, num_frames, chunk_size, num_queries
        - skip_frames, effective_fps, checkpoint

    Ground Truth:
        - gt_actions: [N, 7] - Ground truth action deltas
        - gt_states: [N, 7] - Ground truth absolute states
        - images: [N, H, W, 3] - RGB images as uint8

    Predictions:
        - pred_actions_delta: [N, 7] - Mean predicted deltas (first action)
        - pred_actions_abs: [N, 7] - Mean predicted absolute (first action)
        - all_queries: [N, num_queries, 7] - All first actions (delta)
        - all_chunks: [N, num_queries, chunk_size, 7] - Full action chunks (absolute)

    Args:
        output_dir: Directory to save the file
        episode: Episode data
        pred_actions_delta: Mean delta predictions
        pred_actions_abs: Mean absolute predictions
        all_queries: All query first actions
        all_chunks: Full action chunks
        args: Command line arguments (for metadata)

    Returns:
        Path to saved file
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    save_path = output_dir / "inference_data.npz"

    print(f"\n  Saving inference data to {save_path}...")

    # Convert PIL images to numpy array
    images_np = np.array([np.array(img) for img in episode.pil_images], dtype=np.uint8)

    # Prepare metadata as strings (npz doesn't handle complex objects well)
    metadata = {
        'episode_id': str(episode.episode_id),
        'instruction': episode.instruction,
        'num_frames': len(episode.images),
        'original_length': episode.original_length,
        'skip_frames': episode.skip_frames,
        'effective_fps': episode.effective_fps,
        'downsampled': episode.downsampled,
        'checkpoint': getattr(args, 'checkpoint', 'lerobot/xvla-widowx'),
        'num_queries': args.num_queries,
        'chunk_size': all_chunks.shape[2] if all_chunks is not None else 0,
    }

    # Save everything
    np.savez_compressed(
        save_path,
        # Metadata (as individual keys for easy access)
        episode_id=metadata['episode_id'],
        instruction=metadata['instruction'],
        num_frames=metadata['num_frames'],
        original_length=metadata['original_length'],
        skip_frames=metadata['skip_frames'],
        effective_fps=metadata['effective_fps'],
        downsampled=metadata['downsampled'],
        checkpoint=metadata['checkpoint'],
        num_queries=metadata['num_queries'],
        chunk_size=metadata['chunk_size'],

        # Ground truth
        gt_actions=episode.actions,
        gt_states=episode.states,
        images=images_np,

        # Predictions
        pred_actions_delta=pred_actions_delta,
        pred_actions_abs=pred_actions_abs,
        all_queries=all_queries,
        all_chunks=all_chunks,
    )

    # Print file size
    file_size_mb = save_path.stat().st_size / (1024 * 1024)
    print(f"  Saved {file_size_mb:.2f} MB to {save_path}")
    print(f"    - gt_actions: {episode.actions.shape}")
    print(f"    - gt_states: {episode.states.shape}")
    print(f"    - images: {images_np.shape}")
    print(f"    - pred_actions_delta: {pred_actions_delta.shape}")
    print(f"    - pred_actions_abs: {pred_actions_abs.shape}")
    print(f"    - all_queries: {all_queries.shape}")
    print(f"    - all_chunks: {all_chunks.shape}")

    return save_path


def load_inference_data(npz_path: Path) -> dict:
    """
    Load previously saved inference data.

    Args:
        npz_path: Path to .npz file

    Returns:
        Dictionary with all saved data
    """
    data = np.load(npz_path, allow_pickle=True)

    return {
        # Metadata
        'episode_id': str(data['episode_id']),
        'instruction': str(data['instruction']),
        'num_frames': int(data['num_frames']),
        'original_length': int(data['original_length']),
        'skip_frames': int(data['skip_frames']),
        'effective_fps': float(data['effective_fps']),
        'downsampled': bool(data['downsampled']),
        'checkpoint': str(data['checkpoint']),
        'num_queries': int(data['num_queries']),
        'chunk_size': int(data['chunk_size']),

        # Ground truth
        'gt_actions': data['gt_actions'],
        'gt_states': data['gt_states'],
        'images': data['images'],

        # Predictions
        'pred_actions_delta': data['pred_actions_delta'],
        'pred_actions_abs': data['pred_actions_abs'],
        'all_queries': data['all_queries'],
        'all_chunks': data['all_chunks'],
    }


# =============================================================================
# STEP 5: GENERATE VISUALIZATIONS
# =============================================================================

def generate_visualizations(
    episode: EpisodeData,
    pred_actions: np.ndarray,
    output_dir: Path,
    all_queries: np.ndarray = None,
    all_chunks: np.ndarray = None
) -> dict:
    """
    STEP 5: Generate comparison plots and animations.

    Args:
        episode: Episode data with GT actions/states
        pred_actions: Model predictions [N, 7]
        output_dir: Directory to save outputs
        all_queries: All first actions [N, num_queries, 7] (optional)
        all_chunks: Full action chunks [N, num_queries, chunk_size, 7] (optional)

    Returns:
        Dictionary of computed statistics
    """
    print(f"\n{'='*70}")
    print("STEP 5: GENERATE VISUALIZATIONS")
    print(f"{'='*70}")
    print(f"  Output directory: {output_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    gt_actions = episode.actions
    gt_states = episode.states
    images = episode.pil_images
    instruction = episode.instruction
    num_steps = len(images)

    episode_name = f"episode_{episode.episode_id}"
    if episode.downsampled:
        episode_name += f"_skip{episode.skip_frames}"

    # Compute positions (integrate deltas)
    gt_positions = np.cumsum(gt_actions[:, :3], axis=0)
    pred_positions = np.cumsum(pred_actions[:, :3], axis=0)
    # Align start positions
    pred_positions = pred_positions - pred_positions[0] + gt_positions[0]

    # --- 1. ACTION COMPARISON PLOT ---
    print("  Generating action_comparison.png...")
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    title = f"Action Comparison: '{instruction}'\n"
    title += f"Episode: {episode_name} | {num_steps} steps @ {episode.effective_fps:.1f} Hz"
    fig.suptitle(title, fontsize=11)

    for i, (label, color) in enumerate(zip(['X', 'Y', 'Z'], ['r', 'g', 'b'])):
        axes[0, i].plot(gt_actions[:, i], f'{color}-', label='Ground Truth', linewidth=2)
        axes[0, i].plot(pred_actions[:, i], f'{color}--', label='Predicted', linewidth=2)
        axes[0, i].set_xlabel('Step')
        axes[0, i].set_ylabel(f'{label} Delta (m)')
        axes[0, i].set_title(f'Position {label}')
        axes[0, i].legend()
        axes[0, i].grid(True, alpha=0.3)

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

    # --- 2. 3D TRAJECTORY PLOT ---
    print("  Generating trajectory_3d.png...")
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
    ax1.set_title(f'3D Trajectory\n"{instruction}"')
    ax1.legend(fontsize=8)

    # Top-down view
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

    # --- 3. GRIPPER COMPARISON ---
    print("  Generating gripper_comparison.png...")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(gt_actions[:, 6], 'b-', label='Ground Truth', linewidth=2, marker='o', markersize=3)
    ax.plot(pred_actions[:, 6], 'r--', label='Predicted', linewidth=2, marker='^', markersize=3)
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

    # --- 4. MULTI-QUERY ACTION DISTRIBUTION (if num_queries > 1) ---
    num_queries = all_queries.shape[1] if all_queries is not None else 1

    # Compute alpha/linewidth for multi-query visualization (used in multiple places)
    if num_queries <= 10:
        plot_alpha = 0.5
        linewidth = 1.5
    elif num_queries <= 30:
        plot_alpha = 0.25
        linewidth = 1.2
    elif num_queries <= 50:
        plot_alpha = 0.15
        linewidth = 1.0
    elif num_queries <= 100:
        plot_alpha = 0.10
        linewidth = 0.8
    else:
        plot_alpha = max(0.05, 5.0 / num_queries)
        linewidth = 0.6

    if all_queries is not None and num_queries > 1:
        print(f"  Generating action_distribution.png ({num_queries} queries)...")
        print(f"    Using alpha={plot_alpha:.3f} for density visualization")

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        title = f"Action Distribution: '{instruction}'\n"
        title += f"{num_queries} queries per frame | alpha={plot_alpha:.2f}"
        fig.suptitle(title, fontsize=11)

        # Position components (X, Y, Z)
        for dim_idx, (label, color) in enumerate(zip(['X', 'Y', 'Z'], ['r', 'g', 'b'])):
            ax = axes[0, dim_idx]

            # Plot all query samples with alpha
            for q in range(num_queries):
                ax.plot(all_queries[:, q, dim_idx], color=color, alpha=plot_alpha,
                        linewidth=linewidth)

            # Overlay GT (thick black)
            ax.plot(gt_actions[:, dim_idx], 'k-', linewidth=2.5, label='GT')
            # Overlay mean prediction (dashed)
            ax.plot(pred_actions[:, dim_idx], color=color, linestyle='--',
                    linewidth=2, label='Pred (mean)')

            ax.set_xlabel('Step')
            ax.set_ylabel(f'{label} Delta (m)')
            ax.set_title(f'Position {label}')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        # Rotation components (Roll, Pitch, Yaw)
        for dim_idx, (label, color) in enumerate(zip(['Roll', 'Pitch', 'Yaw'], ['r', 'g', 'b'])):
            ax = axes[1, dim_idx]

            # Plot all query samples with alpha
            for q in range(num_queries):
                ax.plot(all_queries[:, q, dim_idx + 3], color=color, alpha=plot_alpha,
                        linewidth=linewidth)

            # Overlay GT (thick black)
            ax.plot(gt_actions[:, dim_idx + 3], 'k-', linewidth=2.5, label='GT')
            # Overlay mean prediction (dashed)
            ax.plot(pred_actions[:, dim_idx + 3], color=color, linestyle='--',
                    linewidth=2, label='Pred (mean)')

            ax.set_xlabel('Step')
            ax.set_ylabel(f'{label} Delta (rad)')
            ax.set_title(f'Rotation {label}')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_dir / 'action_distribution.png', dpi=150)
        plt.close()

        # --- TRAJECTORY CLOUD ---
        print("  Generating trajectory_cloud.png...")

        # Compute trajectory for each query
        all_trajectories = []
        for q in range(num_queries):
            query_positions = np.cumsum(all_queries[:, q, :3], axis=0)
            query_positions = query_positions - query_positions[0] + gt_positions[0]
            all_trajectories.append(query_positions)
        all_trajectories = np.array(all_trajectories)  # [num_queries, N, 3]

        fig = plt.figure(figsize=(14, 6))

        # Left: 3D trajectory cloud
        ax1 = fig.add_subplot(121, projection='3d')

        for q in range(num_queries):
            ax1.plot(all_trajectories[q, :, 0], all_trajectories[q, :, 1],
                     all_trajectories[q, :, 2], 'r-', alpha=plot_alpha, linewidth=linewidth)

        ax1.plot(gt_positions[:, 0], gt_positions[:, 1], gt_positions[:, 2],
                 'b-', linewidth=3, label='GT')
        ax1.plot(pred_positions[:, 0], pred_positions[:, 1], pred_positions[:, 2],
                 'r--', linewidth=2, label='Pred (mean)')
        ax1.scatter(*gt_positions[0], c='green', s=200, marker='*', label='Start')
        ax1.scatter(*gt_positions[-1], c='blue', s=100, marker='o', label='GT End')

        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_zlabel('Z (m)')
        ax1.set_title(f'Trajectory Cloud ({num_queries} samples)\n"{instruction}"')
        ax1.legend(fontsize=8)

        # Right: Top-down view
        ax2 = fig.add_subplot(122)

        for q in range(num_queries):
            ax2.plot(all_trajectories[q, :, 0], all_trajectories[q, :, 1],
                     'r-', alpha=plot_alpha, linewidth=linewidth)

        ax2.plot(gt_positions[:, 0], gt_positions[:, 1], 'b-', linewidth=3, label='GT')
        ax2.plot(pred_positions[:, 0], pred_positions[:, 1], 'r--', linewidth=2, label='Pred (mean)')
        ax2.scatter(gt_positions[0, 0], gt_positions[0, 1], c='green', s=200, marker='*')
        ax2.scatter(gt_positions[-1, 0], gt_positions[-1, 1], c='blue', s=100, marker='o')

        ax2.set_xlabel('X (m)')
        ax2.set_ylabel('Y (m)')
        ax2.set_title(f'Top-Down View ({num_queries} samples)')
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)
        ax2.set_aspect('equal')

        plt.tight_layout()
        plt.savefig(output_dir / 'trajectory_cloud.png', dpi=150)
        plt.close()

    # --- ACTION CHUNK HORIZON VISUALIZATION ---
    if all_chunks is not None:
        chunk_size = all_chunks.shape[2]
        print(f"  Generating action_chunk_horizon.png (chunk_size={chunk_size})...")

        # all_chunks shape: [num_frames, num_queries, chunk_size, 7]
        # For visualization, select a few key frames to show their predicted horizons

        # Select frames at 0%, 25%, 50%, 75% of episode
        key_frame_indices = [
            0,
            num_steps // 4,
            num_steps // 2,
            3 * num_steps // 4,
            min(num_steps - 1, num_steps - 1)
        ]
        key_frame_indices = sorted(set(key_frame_indices))  # Remove duplicates

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(f"Action Chunk Horizon (chunk_size={chunk_size})\n'{instruction}'", fontsize=12)

        # Use mean across queries for cleaner visualization
        mean_chunks = np.mean(all_chunks, axis=1)  # [num_frames, chunk_size, 7]

        # Plot XYZ position predictions for selected frames
        colors = plt.cm.viridis(np.linspace(0, 1, len(key_frame_indices)))

        for dim_idx, (label, ax) in enumerate(zip(['X', 'Y', 'Z'], axes[0])):
            for frame_color_idx, frame_idx in enumerate(key_frame_indices):
                # Get the chunk for this frame (mean across queries)
                chunk = mean_chunks[frame_idx, :, dim_idx]  # [chunk_size]
                horizon_steps = np.arange(chunk_size)

                ax.plot(horizon_steps, chunk, color=colors[frame_color_idx],
                        linewidth=2, label=f'Frame {frame_idx}', alpha=0.8)

                # Mark the first action (what we use for step-by-step)
                ax.scatter(0, chunk[0], color=colors[frame_color_idx], s=50, zorder=5)

            ax.set_xlabel('Horizon Step (within chunk)')
            ax.set_ylabel(f'{label} (absolute)')
            ax.set_title(f'Position {label} - Predicted Horizon')
            ax.legend(fontsize=7, loc='upper right')
            ax.grid(True, alpha=0.3)

        # Plot Roll, Pitch, Yaw
        for dim_idx, (label, ax) in enumerate(zip(['Roll', 'Pitch', 'Yaw'], axes[1])):
            for frame_color_idx, frame_idx in enumerate(key_frame_indices):
                chunk = mean_chunks[frame_idx, :, dim_idx + 3]  # [chunk_size]
                horizon_steps = np.arange(chunk_size)

                ax.plot(horizon_steps, chunk, color=colors[frame_color_idx],
                        linewidth=2, label=f'Frame {frame_idx}', alpha=0.8)
                ax.scatter(0, chunk[0], color=colors[frame_color_idx], s=50, zorder=5)

            ax.set_xlabel('Horizon Step (within chunk)')
            ax.set_ylabel(f'{label} (rad)')
            ax.set_title(f'Rotation {label} - Predicted Horizon')
            ax.legend(fontsize=7, loc='upper right')
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_dir / 'action_chunk_horizon.png', dpi=150)
        plt.close()

        # --- 3D TRAJECTORY HORIZON PLOT ---
        print("  Generating trajectory_horizon.png...")

        fig = plt.figure(figsize=(16, 8))

        # Left: 3D view showing predicted trajectories from different starting frames
        ax1 = fig.add_subplot(121, projection='3d')

        for frame_color_idx, frame_idx in enumerate(key_frame_indices):
            # Get XYZ chunk and integrate to get trajectory
            chunk_xyz = mean_chunks[frame_idx, :, :3]  # [chunk_size, 3]

            # The chunk contains ABSOLUTE positions, so we can plot directly
            ax1.plot(chunk_xyz[:, 0], chunk_xyz[:, 1], chunk_xyz[:, 2],
                     color=colors[frame_color_idx], linewidth=2,
                     label=f'Frame {frame_idx}', alpha=0.8)
            ax1.scatter(chunk_xyz[0, 0], chunk_xyz[0, 1], chunk_xyz[0, 2],
                        color=colors[frame_color_idx], s=80, marker='o')

        # Also plot GT trajectory for reference
        ax1.plot(gt_positions[:, 0], gt_positions[:, 1], gt_positions[:, 2],
                 'k--', linewidth=1.5, alpha=0.5, label='GT (integrated deltas)')

        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_zlabel('Z (m)')
        ax1.set_title(f'Predicted Trajectory Horizons\n(chunk_size={chunk_size})')
        ax1.legend(fontsize=7)

        # Right: Top-down view
        ax2 = fig.add_subplot(122)

        for frame_color_idx, frame_idx in enumerate(key_frame_indices):
            chunk_xyz = mean_chunks[frame_idx, :, :3]
            ax2.plot(chunk_xyz[:, 0], chunk_xyz[:, 1],
                     color=colors[frame_color_idx], linewidth=2,
                     label=f'Frame {frame_idx}', alpha=0.8)
            ax2.scatter(chunk_xyz[0, 0], chunk_xyz[0, 1],
                        color=colors[frame_color_idx], s=80, marker='o')

        ax2.plot(gt_positions[:, 0], gt_positions[:, 1],
                 'k--', linewidth=1.5, alpha=0.5, label='GT')

        ax2.set_xlabel('X (m)')
        ax2.set_ylabel('Y (m)')
        ax2.set_title('Top-Down View - Predicted Horizons')
        ax2.legend(fontsize=7)
        ax2.grid(True, alpha=0.3)
        ax2.set_aspect('equal')

        plt.tight_layout()
        plt.savefig(output_dir / 'trajectory_horizon.png', dpi=150)
        plt.close()

    # --- 5. ANIMATED GIF ---
    print("  Generating trajectory.gif...")
    fig = plt.figure(figsize=(14, 6))
    ax_3d = fig.add_subplot(121, projection='3d')
    ax_img = fig.add_subplot(122)

    # Compute all query trajectories for animation (if multi-query)
    all_query_trajectories = None
    if all_queries is not None and num_queries > 1:
        all_query_trajectories = []
        for q in range(num_queries):
            query_positions = np.cumsum(all_queries[:, q, :3], axis=0)
            query_positions = query_positions - query_positions[0] + gt_positions[0]
            all_query_trajectories.append(query_positions)
        all_query_trajectories = np.array(all_query_trajectories)  # [num_queries, N, 3]

        # Include all trajectories in bounds calculation
        all_pos = np.vstack([gt_positions, pred_positions] +
                           [all_query_trajectories[q] for q in range(num_queries)])
    else:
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

        if frame > 0:
            # Draw trajectory cloud (all query trajectories)
            if all_query_trajectories is not None:
                for q in range(num_queries):
                    ax_3d.plot(all_query_trajectories[q, :frame+1, 0],
                               all_query_trajectories[q, :frame+1, 1],
                               all_query_trajectories[q, :frame+1, 2],
                               'r-', alpha=plot_alpha, linewidth=linewidth)

            # GT trajectory (thick blue)
            ax_3d.plot(gt_positions[:frame+1, 0], gt_positions[:frame+1, 1],
                       gt_positions[:frame+1, 2], 'b-', linewidth=2.5, label='GT')
            # Mean prediction (red dashed)
            ax_3d.plot(pred_positions[:frame+1, 0], pred_positions[:frame+1, 1],
                       pred_positions[:frame+1, 2], 'r--', linewidth=2, label='Pred (mean)')

        ax_3d.scatter(*gt_positions[frame], c='blue', s=100, marker='o', edgecolors='black')
        ax_3d.scatter(*pred_positions[frame], c='red', s=100, marker='^', edgecolors='black')
        ax_3d.scatter(*gt_positions[0], c='green', s=150, marker='*', label='Start')

        ax_3d.set_xlabel('X (m)')
        ax_3d.set_ylabel('Y (m)')
        ax_3d.set_zlabel('Z (m)')

        if all_query_trajectories is not None:
            ax_3d.set_title(f'Trajectory Cloud ({num_queries} queries)\nStep {frame+1}/{num_steps}')
        else:
            ax_3d.set_title(f'Trajectory\nStep {frame+1}/{num_steps}')
        ax_3d.legend(loc='upper left', fontsize=8)
        ax_3d.view_init(elev=20, azim=45 + frame * 3)

        ax_img.imshow(images[frame])
        ax_img.set_title(f"Camera View - Step {frame+1}\n'{instruction}'")
        ax_img.axis('off')

        gt_grip = "open" if gt_actions[frame, 6] > 0.5 else "close"
        pred_grip = "open" if pred_actions[frame, 6] > 0.5 else "close"
        info = f"GT: [{gt_actions[frame, 0]:.4f}, {gt_actions[frame, 1]:.4f}, {gt_actions[frame, 2]:.4f}] {gt_grip}\n"
        info += f"Pred: [{pred_actions[frame, 0]:.4f}, {pred_actions[frame, 1]:.4f}, {pred_actions[frame, 2]:.4f}] {pred_grip}"
        ax_img.text(0.5, -0.1, info, transform=ax_img.transAxes, fontsize=9,
                    ha='center', va='top', family='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        plt.tight_layout()
        return []

    anim = animation.FuncAnimation(fig, update, frames=num_steps, interval=500, blit=False)
    anim.save(output_dir / 'trajectory.gif', writer='pillow', fps=2)
    plt.close()

    # --- 5. COMPUTE STATISTICS ---
    print("  Computing statistics...")
    position_errors = [np.linalg.norm(pred_actions[i, :3] - gt_actions[i, :3])
                       for i in range(num_steps)]
    rotation_errors = [np.linalg.norm(pred_actions[i, 3:6] - gt_actions[i, 3:6])
                       for i in range(num_steps)]
    total_errors = [np.linalg.norm(pred_actions[i, :6] - gt_actions[i, :6])
                    for i in range(num_steps)]

    # Correlation
    gt_flat = gt_actions[:, :3].flatten()
    pred_flat = pred_actions[:, :3].flatten()
    correlation = np.corrcoef(gt_flat, pred_flat)[0, 1] if len(gt_flat) > 1 else 0

    stats = {
        'episode_name': episode_name,
        'instruction': instruction,
        'num_steps': num_steps,
        'effective_fps': episode.effective_fps,
        'skip_frames': episode.skip_frames,
        'mean_position_error': np.mean(position_errors),
        'mean_rotation_error': np.mean(rotation_errors),
        'mean_total_error': np.mean(total_errors),
        'position_correlation': correlation,
    }

    # Write statistics file
    with open(output_dir / 'statistics.txt', 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("X-VLA INFERENCE ON LEROBOT SO101 DATA\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Episode: {episode_name}\n")
        f.write(f"Instruction: {instruction}\n")
        f.write(f"Steps: {num_steps}\n")
        f.write(f"Effective FPS: {episode.effective_fps:.2f} Hz\n")
        f.write(f"Downsampling: skip_frames={episode.skip_frames}\n\n")
        f.write("-" * 70 + "\n")
        f.write("ERRORS\n")
        f.write("-" * 70 + "\n")
        f.write(f"Mean Position Error: {stats['mean_position_error']:.4f}\n")
        f.write(f"Mean Rotation Error: {stats['mean_rotation_error']:.4f}\n")
        f.write(f"Mean Total Error: {stats['mean_total_error']:.4f}\n")
        f.write(f"Position Correlation: {stats['position_correlation']:.4f}\n\n")
        f.write("-" * 70 + "\n")
        f.write("PER-STEP ERRORS\n")
        f.write("-" * 70 + "\n")
        for i in range(num_steps):
            f.write(f"Step {i+1:3d}: pos={position_errors[i]:.4f}, "
                    f"rot={rotation_errors[i]:.4f}, total={total_errors[i]:.4f}\n")

    print(f"  Statistics saved")
    print(f"  All outputs saved to: {output_dir}")

    return stats


# =============================================================================
# REGENERATE PLOTS FROM SAVED DATA
# =============================================================================

def regenerate_plots_from_saved(npz_path: str, output_dir: str = None) -> int:
    """
    Regenerate all plots from previously saved inference data.

    This allows rapid iteration on visualizations without re-running
    expensive model inference.

    Args:
        npz_path: Path to inference_data.npz file
        output_dir: Output directory (default: same as npz file)

    Returns:
        Exit code (0 = success)
    """
    npz_path = Path(npz_path)

    if not npz_path.exists():
        print(f"[ERROR] File not found: {npz_path}")
        return 1

    print("\n" + "=" * 70)
    print("REGENERATE PLOTS FROM SAVED DATA")
    print("=" * 70)
    print(f"\n  Loading: {npz_path}")

    # Load saved data
    data = load_inference_data(npz_path)

    print(f"  Episode: {data['episode_id']}")
    print(f"  Instruction: '{data['instruction']}'")
    print(f"  Frames: {data['num_frames']}")
    print(f"  Queries: {data['num_queries']}")
    print(f"  Chunk size: {data['chunk_size']}")
    print(f"  Checkpoint: {data['checkpoint']}")

    # Determine output directory
    if output_dir is None:
        output_dir = npz_path.parent
    else:
        output_dir = Path(output_dir)

    print(f"  Output: {output_dir}")

    # Reconstruct EpisodeData object
    from PIL import Image
    pil_images = [Image.fromarray(img) for img in data['images']]

    # Create image tensors (same as in load_episode_from_tfrecord)
    image_tensors = []
    for img in pil_images:
        img_resized = img.resize((224, 224), Image.Resampling.LANCZOS)
        img_np = np.array(img_resized, dtype=np.float32)
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1)  # HWC -> CHW
        image_tensors.append(img_tensor)

    episode = EpisodeData(
        images=image_tensors,
        pil_images=pil_images,
        actions=data['gt_actions'],
        states=data['gt_states'],
        instruction=data['instruction'],
        episode_id=data['episode_id'],
        original_length=data['original_length'],
        downsampled=data['downsampled'],
        skip_frames=data['skip_frames'],
        effective_fps=data['effective_fps']
    )

    # Generate visualizations
    start_time = time.time()

    stats = generate_visualizations(
        episode,
        data['pred_actions_delta'],
        output_dir,
        all_queries=data['all_queries'] if data['num_queries'] > 1 else None,
        all_chunks=data['all_chunks']
    )

    elapsed = time.time() - start_time

    print(f"\n{'='*70}")
    print("DONE")
    print(f"{'='*70}")
    print(f"  Regenerated plots in {elapsed:.2f}s")
    print(f"  Outputs: {output_dir}")

    return 0


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="X-VLA Inference on LeRobot SO101 Data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with recommended downsampling
  python smoke_test_lerobot.py --episode 0 --skip-frames 7

  # Multi-query for variance analysis (5 queries)
  python smoke_test_lerobot.py --episode 0 --skip-frames 7 --num-queries 5

  # Probability distribution visualization (50-100 queries)
  python smoke_test_lerobot.py --episode 0 --skip-frames 7 --num-queries 50

  # Custom TFRecord
  python smoke_test_lerobot.py --tfrecord data/custom.tfrecord --episode 0
        """
    )
    parser.add_argument("--tfrecord", type=str, default=str(DEFAULT_TFRECORD),
                        help=f"Path to TFRecord file (default: {DEFAULT_TFRECORD})")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT,
                        help=f"X-VLA checkpoint (default: {DEFAULT_CHECKPOINT})")
    parser.add_argument("--episode", "-e", type=int, default=0,
                        help="Episode index (default: 0)")
    parser.add_argument("--skip-frames", type=int, default=7,
                        help="Downsample factor (default: 7 for ~2Hz)")
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device (default: cuda if available)")
    parser.add_argument("--domain-id", type=int, default=0,
                        help="Domain ID for normalization (default: 0 for Bridge)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory (default: auto-generated)")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Max steps to process (default: all)")
    parser.add_argument("--num-queries", "-q", type=int, default=1,
                        help="Queries per frame for variance analysis (default: 1). "
                             "Use 5-10 for basic variance, 50-100 for probability distribution.")
    parser.add_argument("--from-saved", type=str, default=None,
                        help="Path to inference_data.npz to regenerate plots without re-running inference")

    args = parser.parse_args()

    # Handle --from-saved mode (regenerate plots from saved data)
    if args.from_saved:
        return regenerate_plots_from_saved(args.from_saved, args.output_dir)

    # Determine output directory
    if args.output_dir is None:
        suffix = f"_skip{args.skip_frames}" if args.skip_frames > 1 else ""
        if args.num_queries > 1:
            suffix += f"_q{args.num_queries}"
        output_dir = SCRIPT_DIR / "smoke_test_output_lerobot" / f"episode_{args.episode}{suffix}"
    else:
        output_dir = Path(args.output_dir)

    print("\n" + "=" * 70)
    print("X-VLA INFERENCE ON LEROBOT SO101 DATA")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  TFRecord: {args.tfrecord}")
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"  Episode: {args.episode}")
    print(f"  Skip frames: {args.skip_frames} ({LEROBOT_FPS/args.skip_frames:.2f} Hz)")
    print(f"  Queries per frame: {args.num_queries}")
    print(f"  Device: {args.device}")
    print(f"  Output: {output_dir}")

    overall_start = time.time()

    # Step 1: Load data
    episode_data, total_episodes = load_episode_from_tfrecord(
        Path(args.tfrecord), args.episode
    )
    if episode_data is None:
        print("\n[ERROR] Failed to load episode. Exiting.")
        return 1

    # Limit steps if requested
    if args.max_steps and len(episode_data.images) > args.max_steps:
        episode_data.images = episode_data.images[:args.max_steps]
        episode_data.pil_images = episode_data.pil_images[:args.max_steps]
        episode_data.actions = episode_data.actions[:args.max_steps]
        episode_data.states = episode_data.states[:args.max_steps]
        print(f"  Limited to {args.max_steps} steps")

    # Step 2: Downsample
    episode_data = downsample_episode(episode_data, args.skip_frames)

    # Step 3: Load model
    model, preprocess, postprocess = load_xvla_model(
        args.checkpoint, args.device, args.domain_id
    )

    # Step 4: Run inference
    pred_actions, pred_actions_abs, all_queries, all_chunks = run_inference(
        model, preprocess, postprocess, episode_data, args.device,
        num_queries=args.num_queries
    )

    # Step 4.5: Save inference data for later plot regeneration
    save_inference_data(
        output_dir=output_dir,
        episode=episode_data,
        pred_actions_delta=pred_actions,
        pred_actions_abs=pred_actions_abs,
        all_queries=all_queries,
        all_chunks=all_chunks,
        args=args
    )

    # Step 5: Generate visualizations
    stats = generate_visualizations(
        episode_data, pred_actions, output_dir,
        all_queries=all_queries if args.num_queries > 1 else None,
        all_chunks=all_chunks
    )

    # Summary
    total_time = time.time() - overall_start

    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    print(f"\n  Episode: {episode_data.episode_id}")
    print(f"  Instruction: '{episode_data.instruction}'")
    print(f"  Frames: {len(episode_data.images)} @ {episode_data.effective_fps:.2f} Hz")
    if args.num_queries > 1:
        print(f"  Queries: {args.num_queries} per frame")
    print(f"\n  Errors:")
    print(f"    Position: {stats['mean_position_error']:.4f}")
    print(f"    Rotation: {stats['mean_rotation_error']:.4f}")
    print(f"    Total: {stats['mean_total_error']:.4f}")
    print(f"    Correlation: {stats['position_correlation']:.4f}")
    print(f"\n  Total time: {total_time:.2f}s")
    print(f"  Outputs: {output_dir}")
    print(f"\n{'='*70}")
    print("DONE")
    print(f"{'='*70}\n")

    return 0


if __name__ == "__main__":
    exit(main())
