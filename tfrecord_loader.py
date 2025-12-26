#!/usr/bin/env python3
"""
TFRecord Dataset Loader for Bridge Dataset

This module provides utilities to load Bridge dataset from TFRecord format
and convert it to a format compatible with LeRobot X-VLA models.
"""

import tensorflow as tf
import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Union
from PIL import Image


class BridgeTFRecordDataset:
    """
    Loader for Bridge dataset in TFRecord format.

    The Bridge dataset contains robot manipulation trajectories with:
    - Multiple camera views (images)
    - Robot state (joint positions, etc.)
    - Actions (delta end-effector poses)
    - Language instructions
    """

    def __init__(self, tfrecord_path: Union[str, Path]):
        """
        Initialize the Bridge dataset loader.

        Args:
            tfrecord_path: Path to the TFRecord file or URL
        """
        self.tfrecord_path = str(tfrecord_path)
        self.samples = []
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
            'image_0': tf.io.FixedLenFeature([], tf.string),

            # Optional additional camera views
            # 'image_1': tf.io.FixedLenFeature([], tf.string),

            # Robot state (joint positions, gripper state, etc.)
            'state': tf.io.FixedLenFeature([7], tf.float32),  # Adjust size as needed

            # Actions (typically delta end-effector pose + gripper)
            'action': tf.io.FixedLenFeature([7], tf.float32),  # Adjust size as needed

            # Language instruction
            'language_instruction': tf.io.FixedLenFeature([], tf.string),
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
        """Load and parse all examples from the TFRecord file."""
        print(f"Loading TFRecord from: {self.tfrecord_path}")

        # Handle both local files and URLs
        if self.tfrecord_path.startswith('http://') or self.tfrecord_path.startswith('https://'):
            print("Downloading TFRecord file...")
            # For HTTP URLs, we need to download first
            import urllib.request
            import tempfile

            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.tfrecord')
            urllib.request.urlretrieve(self.tfrecord_path, temp_file.name)
            tfrecord_path = temp_file.name
        else:
            tfrecord_path = self.tfrecord_path

        # Read TFRecord dataset
        dataset = tf.data.TFRecordDataset(tfrecord_path)

        for i, serialized_example in enumerate(dataset):
            parsed = self._parse_bridge_example(serialized_example)

            if parsed is None:
                continue

            # Decode and convert to LeRobot format
            sample = self._convert_to_lerobot_format(parsed)
            if sample is not None:
                self.samples.append(sample)

            # Print progress
            if (i + 1) % 100 == 0:
                print(f"Loaded {i + 1} samples...")

        print(f"✓ Loaded {len(self.samples)} samples from TFRecord")

    def _convert_to_lerobot_format(self, parsed_example: Dict) -> Optional[Dict]:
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
            image_0_bytes = parsed_example['image_0'].numpy()
            image_0 = self._decode_image(image_0_bytes)

            if image_0 is None:
                return None

            # Convert image to torch tensor [C, H, W] in [0, 1]
            image_tensor = torch.from_numpy(image_0).float() / 255.0
            if image_tensor.dim() == 3 and image_tensor.shape[2] == 3:
                image_tensor = image_tensor.permute(2, 0, 1)  # HWC -> CHW

            sample['observation.images.primary'] = image_tensor

            # Add state
            state = parsed_example['state'].numpy()
            sample['observation.state'] = torch.from_numpy(state).float()

            # Add action
            action = parsed_example['action'].numpy()
            sample['action'] = torch.from_numpy(action).float()

            # Add language instruction
            instruction = parsed_example['language_instruction'].numpy().decode('utf-8')
            sample['task'] = [instruction]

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


def download_bridge_sample(save_path: Optional[str] = None) -> str:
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
        save_path = tempfile.mktemp(suffix='.tfrecord')

    print(f"Downloading Bridge dataset sample from:")
    print(f"  {url}")
    print(f"Saving to: {save_path}")

    import urllib.request
    urllib.request.urlretrieve(url, save_path)

    print(f"✓ Download complete")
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
        print(f"\nFirst sample:")
        print(f"  Keys: {list(sample.keys())}")

        for key, value in sample.items():
            if isinstance(value, torch.Tensor):
                print(f"  {key}: shape {value.shape}, dtype {value.dtype}")
            else:
                print(f"  {key}: {value}")
    else:
        print("No samples loaded!")
