#!/usr/bin/env python3
"""
TFRecord Dataset Loader for Bridge Dataset

This module provides utilities to load Bridge dataset from TFRecord format
and convert it to a format compatible with LeRobot X-VLA models.
"""

from pathlib import Path

import tensorflow as tf
import torch


class BridgeTFRecordDataset:
    """
    Loader for Bridge dataset in TFRecord format.

    The Bridge dataset contains robot manipulation trajectories with:
    - Multiple camera views (images)
    - Robot state (joint positions, etc.)
    - Actions (delta end-effector poses)
    - Language instructions
    """

    def __init__(self, tfrecord_path: str | Path, max_steps: int = None):
        """
        Initialize the Bridge dataset loader.

        Args:
            tfrecord_path: Path to the TFRecord file or URL
            max_steps: Maximum number of steps to load per episode (None = all)
        """
        self.tfrecord_path = str(tfrecord_path)
        self.max_steps = max_steps
        self.samples = []
        self.episode_data = None  # Store full episode for visualization
        self._load_tfrecord()

    def _parse_bridge_example(self, serialized_example):
        """
        Parse a single Bridge dataset example from TFRecord.

        Bridge dataset feature description based on the original format:
        https://rail.eecs.berkeley.edu/datasets/bridge_release/
        """
        # Define the feature description for Bridge dataset
        feature_description = {
            # Images - typically 'image_0' is the main camera view
            "image_0": tf.io.FixedLenFeature([], tf.string),
            # Optional additional camera views
            # 'image_1': tf.io.FixedLenFeature([], tf.string),
            # Robot state (joint positions, gripper state, etc.)
            "state": tf.io.FixedLenFeature([7], tf.float32),  # Adjust size as needed
            # Actions (typically delta end-effector pose + gripper)
            "action": tf.io.FixedLenFeature([7], tf.float32),  # Adjust size as needed
            # Language instruction
            "language_instruction": tf.io.FixedLenFeature([], tf.string),
        }

        try:
            parsed = tf.io.parse_single_example(serialized_example, feature_description)
            return parsed
        except Exception as e:
            print(f"Warning: Failed to parse example: {e}")
            return None

    def _decode_image(self, image_bytes):
        """Decode image from bytes to numpy array."""
        try:
            # Decode JPEG/PNG image
            image = tf.io.decode_image(image_bytes, channels=3)
            return image.numpy()
        except Exception as e:
            print(f"Warning: Failed to decode image: {e}")
            return None

    def _load_tfrecord(self):
        """Load and parse episode from the TFRecord file."""
        print(f"Loading TFRecord from: {self.tfrecord_path}")

        # Handle both local files and URLs
        if self.tfrecord_path.startswith("http://") or self.tfrecord_path.startswith("https://"):
            print("Downloading TFRecord file...")
            # For HTTP URLs, we need to download first
            import tempfile
            import urllib.request

            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".tfrecord")
            urllib.request.urlretrieve(self.tfrecord_path, temp_file.name)
            tfrecord_path = temp_file.name
        else:
            tfrecord_path = self.tfrecord_path

        # Read TFRecord dataset - load as episode with multiple steps
        dataset = tf.data.TFRecordDataset(tfrecord_path)

        for serialized_example in dataset.take(1):
            # Parse as episode with sequential steps
            episode_data = self._parse_bridge_episode(serialized_example)

            if episode_data is None:
                continue

            # Store full episode
            self.episode_data = episode_data

            # Convert each step to individual samples
            num_steps = len(episode_data["images"])
            max_steps = self.max_steps if self.max_steps is not None else num_steps

            for i in range(min(max_steps, num_steps)):
                sample = {
                    "observation.images.image": episode_data["images"][i],
                    "observation.state": episode_data["states"][i]
                    if "states" in episode_data
                    else torch.randn(7),
                    "action": episode_data["actions"][i],
                    "task": [episode_data["instruction"]],
                }
                self.samples.append(sample)

            print(f"✓ Loaded {len(self.samples)} steps from episode")
            break  # Only load first episode

    def _parse_bridge_episode(self, serialized_example):
        """Parse a Bridge episode with sequential steps."""
        feature_description = {
            "steps/observation/image_0": tf.io.FixedLenSequenceFeature(
                [], tf.string, allow_missing=True
            ),
            "steps/observation/state": tf.io.FixedLenSequenceFeature(
                [7], tf.float32, allow_missing=True
            ),
            "steps/action": tf.io.FixedLenSequenceFeature([7], tf.float32, allow_missing=True),
            "steps/language_instruction": tf.io.FixedLenSequenceFeature(
                [], tf.string, allow_missing=True
            ),
        }

        try:
            example = tf.io.parse_single_example(serialized_example, feature_description)

            images_raw = example["steps/observation/image_0"]
            states_raw = example["steps/observation/state"]
            actions_raw = example["steps/action"]
            instructions = example["steps/language_instruction"]

            instruction = (
                instructions[0].numpy().decode("utf-8")
                if len(instructions) > 0
                else "manipulate object"
            )

            # Decode all images
            images = []
            for img_bytes in images_raw:
                img = tf.io.decode_image(img_bytes, channels=3).numpy()
                img_tensor = torch.from_numpy(img).float() / 255.0
                if img_tensor.dim() == 3 and img_tensor.shape[2] == 3:
                    img_tensor = img_tensor.permute(2, 0, 1)  # HWC -> CHW
                images.append(img_tensor)

            # Convert states to tensors and pad from 7D to 8D (X-VLA expects 8D)
            states = []
            for state in states_raw:
                state_7d = torch.from_numpy(state.numpy()).float()
                # Pad to 8D by adding zero (X-VLA config expects observation.state: shape=(8,))
                state_8d = torch.cat([state_7d, torch.zeros(1)], dim=0)
                states.append(state_8d)

            # Convert actions to tensors
            actions = [torch.from_numpy(act.numpy()).float() for act in actions_raw]

            return {
                "images": images,
                "states": states,
                "actions": actions,
                "instruction": instruction,
            }

        except Exception as e:
            print(f"Warning: Failed to parse episode: {e}")
            return None

    def _convert_to_lerobot_format(self, parsed_example: dict) -> dict | None:
        """
        Convert Bridge dataset format to LeRobot format.

        LeRobot expects:
        - observation.images.{camera_name}: torch.Tensor [C, H, W] in [0, 1]
        - observation.state: torch.Tensor [state_dim]
        - action: torch.Tensor [action_dim]
        - task or language_instruction: str or List[str]
        """
        try:
            sample = {}

            # Decode and convert images
            image_0_bytes = parsed_example["image_0"].numpy()
            image_0 = self._decode_image(image_0_bytes)

            if image_0 is None:
                return None

            # Convert image to torch tensor [C, H, W] in [0, 1]
            image_tensor = torch.from_numpy(image_0).float() / 255.0
            if image_tensor.dim() == 3 and image_tensor.shape[2] == 3:
                image_tensor = image_tensor.permute(2, 0, 1)  # HWC -> CHW

            sample["observation.images.image"] = image_tensor

            # Add state
            state = parsed_example["state"].numpy()
            sample["observation.state"] = torch.from_numpy(state).float()

            # Add action
            action = parsed_example["action"].numpy()
            sample["action"] = torch.from_numpy(action).float()

            # Add language instruction
            instruction = parsed_example["language_instruction"].numpy().decode("utf-8")
            sample["task"] = [instruction]

            return sample

        except Exception as e:
            print(f"Warning: Failed to convert example: {e}")
            return None

    def __len__(self):
        """Return the number of samples in the dataset."""
        return len(self.samples)

    def __getitem__(self, idx):
        """Get a sample by index."""
        return self.samples[idx]


def download_bridge_sample(save_path: str | None = None) -> str:
    """
    Download a sample Bridge TFRecord file.

    Args:
        save_path: Optional path to save the file. If None, uses temp directory.

    Returns:
        Path to the downloaded file
    """
    url = "https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/bridge_dataset-train.tfrecord-00000-of-01024"

    if save_path is None:
        import tempfile

        save_path = tempfile.mktemp(suffix=".tfrecord")

    print("Downloading Bridge dataset sample from:")
    print(f"  {url}")
    print(f"Saving to: {save_path}")

    import urllib.request

    urllib.request.urlretrieve(url, save_path)

    print("✓ Download complete")
    return save_path


if __name__ == "__main__":
    # Example usage
    import sys

    if len(sys.argv) > 1:
        tfrecord_path = sys.argv[1]
    else:
        print("Downloading sample Bridge dataset...")
        tfrecord_path = download_bridge_sample()

    # Load dataset
    dataset = BridgeTFRecordDataset(tfrecord_path)

    # Print info about first sample
    if len(dataset) > 0:
        sample = dataset[0]
        print("\nFirst sample:")
        print(f"  Keys: {list(sample.keys())}")

        for key, value in sample.items():
            if isinstance(value, torch.Tensor):
                print(f"  {key}: shape {value.shape}, dtype {value.dtype}")
            else:
                print(f"  {key}: {value}")
    else:
        print("No samples loaded!")
