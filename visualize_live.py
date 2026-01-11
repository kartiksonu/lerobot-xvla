#!/usr/bin/env python3
"""
Live visualization of X-VLA action chunk predictions.

Robot is in RELAX mode (torque off) - you move it manually.
Cameras stream live, model predicts action chunks (30 future positions).

Visualization shows:
- Top camera feed
- Wrist camera feed
- 3D view with:
  - Coordinate axes at robot base
  - Full robot arm (all joints connected)
  - Current EE position (green sphere)
  - Predicted action chunk trajectory (30 labeled positions)

Usage:
    python visualize_live.py
    python visualize_live.py --record --repo-id thor/xvla-live-demo

Controls:
    Ctrl+C to exit
"""

import argparse
import os
import signal
import subprocess
import time
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import rerun as rr
import rerun.blueprint as rrb
from scipy.spatial.transform import Rotation

# Add lerobot to path
sys.path.insert(0, "/home/thor/lerobot")

from lerobot.robots import make_robot_from_config
from lerobot.robots.so101_follower import SO101FollowerConfig
from lerobot.cameras.opencv import OpenCVCamera
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.policies.xvla.modeling_xvla import XVLAPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# Configuration
ROBOT_PORT = "/dev/ttyACM0"
CHECKPOINT = "lerobot/xvla-widowx"
INSTRUCTION = "pick up the blue block"
URDF_PATH = Path("/home/thor/lerobot/urdfs/so101_new_calib.urdf")

# Camera device indices
TOP_CAMERA_INDEX = 0      # Logitech C920
WRIST_CAMERA_INDEX = 2    # USB2.0_CAM1 (wrist)

# Joint names for FK
JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]

# Frame names for robot visualization (in order from base to EE)
ROBOT_FRAMES = [
    "base_link",
    "shoulder_link",
    "upper_arm_link",
    "lower_arm_link",
    "wrist_link",
    "gripper_link",
    "gripper_frame_link",
]


def convert_ee6d_to_7d(ee6d_actions: np.ndarray) -> np.ndarray:
    """Convert X-VLA 20D ee6d output to 7D Bridge format."""
    if ee6d_actions.ndim == 1:
        ee6d_actions = ee6d_actions[np.newaxis, :]

    batch_size = ee6d_actions.shape[0]
    bridge_actions = np.zeros((batch_size, 7), dtype=np.float32)

    for i in range(batch_size):
        bridge_actions[i, 0:3] = ee6d_actions[i, 0:3]

        rot_6d = ee6d_actions[i, 3:9]
        col1 = rot_6d[0:3]
        col2 = rot_6d[3:6]

        col1 = col1 / (np.linalg.norm(col1) + 1e-8)
        col2 = col2 - np.dot(col1, col2) * col1
        col2 = col2 / (np.linalg.norm(col2) + 1e-8)
        col3 = np.cross(col1, col2)

        rot_matrix = np.stack([col1, col2, col3], axis=1)

        if np.linalg.det(rot_matrix) < 0:
            rot_matrix[:, 2] *= -1

        try:
            r = Rotation.from_matrix(rot_matrix)
            euler = r.as_euler('xyz')
        except:
            euler = np.zeros(3)

        bridge_actions[i, 3:6] = euler

        gripper_open_prob = ee6d_actions[i, 18]
        gripper_close_prob = ee6d_actions[i, 19]
        bridge_actions[i, 6] = 1.0 if gripper_open_prob > gripper_close_prob else 0.0

    return bridge_actions.squeeze() if batch_size == 1 else bridge_actions


class LiveVisualizer:
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.instruction = args.instruction
        self.viewer_pid = None

        # Recording settings
        self.recording = args.record
        self.repo_id = args.repo_id
        self.dataset = None
        self.frame_count = 0

        # Initialize Rerun with spawn
        rr.init("xvla_live_viz", spawn=True)

        # Try to get the spawned viewer PID
        try:
            import psutil
            for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
                if 'rerun' in proc.info['name'].lower():
                    self.viewer_pid = proc.info['pid']
                    break
        except:
            pass

        # Set up blueprint for layout
        blueprint = rrb.Horizontal(
            rrb.Vertical(
                rrb.Spatial2DView(name="Top Camera", origin="/cameras/top"),
                rrb.Spatial2DView(name="Wrist Camera", origin="/cameras/wrist"),
            ),
            rrb.Spatial3DView(name="3D View", origin="/world"),
            column_shares=[1, 2],
        )
        rr.send_blueprint(blueprint)

        self.robot = None
        self.top_camera = None
        self.wrist_camera = None
        self.policy = None
        self.preprocess = None
        self.postprocess = None
        self.placo_robot = None

    def setup_robot(self):
        """Connect to robot and set to relax mode."""
        print("Connecting to robot...", flush=True)

        robot_config = SO101FollowerConfig(
            port=ROBOT_PORT,
            id="thor_follower_arm",
            cameras={},
        )

        self.robot = make_robot_from_config(robot_config)
        self.robot.connect()

        # Disable torque - robot goes limp
        print("Setting robot to RELAX mode (torque off)...", flush=True)
        for motor_name in self.robot.bus.motors.keys():
            self.robot.bus.write("Torque_Enable", motor_name, 0)

        print("Robot is limp - you can move it manually", flush=True)

    def setup_kinematics(self):
        """Initialize forward kinematics using placo."""
        print(f"Loading kinematics from {URDF_PATH}...", flush=True)

        if not URDF_PATH.exists():
            raise FileNotFoundError(f"URDF not found: {URDF_PATH}")

        import placo
        self.placo_robot = placo.RobotWrapper(str(URDF_PATH))
        print("Kinematics ready", flush=True)

    def setup_cameras(self):
        """Initialize cameras."""
        print("Setting up cameras...", flush=True)

        top_config = OpenCVCameraConfig(
            index_or_path=TOP_CAMERA_INDEX,
            width=640,
            height=480,
            fps=30,
        )
        self.top_camera = OpenCVCamera(top_config)
        self.top_camera.connect()

        wrist_config = OpenCVCameraConfig(
            index_or_path=WRIST_CAMERA_INDEX,
            width=640,
            height=480,
            fps=30,
        )
        self.wrist_camera = OpenCVCamera(wrist_config)
        self.wrist_camera.connect()

        print("Cameras connected", flush=True)

    def setup_model(self):
        """Load X-VLA model."""
        print(f"Loading X-VLA model from {CHECKPOINT}...", flush=True)

        self.policy = XVLAPolicy.from_pretrained(CHECKPOINT)
        self.policy = self.policy.to(self.device)
        self.policy.eval()

        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config,
            CHECKPOINT,
            preprocessor_overrides={"device_processor": {"device": str(self.device)}},
        )

        print(f"Model loaded (chunk_size={self.policy.config.chunk_size})", flush=True)

    def setup_recording(self):
        """Setup LeRobot dataset for recording."""
        if not self.recording:
            return

        print(f"Setting up recording to {self.repo_id}...", flush=True)

        # Define features for the dataset
        # Observations: images (top, wrist), state (joint positions)
        # Actions: X-VLA predictions (7D: xyz, rpy, gripper)
        features = {
            # Images
            "observation.images.top": {
                "dtype": "image",
                "shape": (480, 640, 3),
                "names": ["height", "width", "channels"],
            },
            "observation.images.wrist": {
                "dtype": "image",
                "shape": (480, 640, 3),
                "names": ["height", "width", "channels"],
            },
            # Joint state (6 joints)
            "observation.state": {
                "dtype": "float32",
                "shape": (6,),
                "names": ["shoulder_pan", "shoulder_lift", "elbow_flex",
                         "wrist_flex", "wrist_roll", "gripper"],
            },
            # X-VLA predicted action (first action of chunk)
            "action": {
                "dtype": "float32",
                "shape": (7,),
                "names": ["x", "y", "z", "roll", "pitch", "yaw", "gripper"],
            },
            # Full action chunk (all 30 predictions)
            "action_chunk": {
                "dtype": "float32",
                "shape": (30, 7),
                "names": None,
            },
        }

        # Create dataset in custom directory
        data_dir = Path(self.args.data_dir) / self.repo_id.replace("/", "_")
        self.dataset = LeRobotDataset.create(
            repo_id=self.repo_id,
            fps=5,  # ~5 FPS inference rate
            root=data_dir,
            robot_type="so101_follower",
            features=features,
            use_videos=False,  # Store as images for simplicity
        )

        print(f"  Dataset directory: {data_dir}", flush=True)
        print(f"  Features: {list(features.keys())}", flush=True)
        print(f"  Will upload to: https://huggingface.co/datasets/{self.repo_id}", flush=True)

    def add_frame_to_dataset(self, top_img: np.ndarray, wrist_img: np.ndarray,
                             state: np.ndarray, action_chunk: np.ndarray):
        """Add a single frame to the dataset."""
        if not self.recording or self.dataset is None:
            return

        frame = {
            "observation.images.top": Image.fromarray(top_img),
            "observation.images.wrist": Image.fromarray(wrist_img),
            "observation.state": state[:6].astype(np.float32),  # 6 joints
            "action": action_chunk[0].astype(np.float32),  # First action
            "action_chunk": action_chunk.astype(np.float32),  # Full chunk
            "task": self.instruction,
        }

        self.dataset.add_frame(frame)
        self.frame_count += 1

    def save_episode(self):
        """Save the recorded episode."""
        if not self.recording or self.dataset is None:
            return

        if self.frame_count == 0:
            print("No frames recorded, skipping save", flush=True)
            return

        print(f"Saving episode with {self.frame_count} frames...", flush=True)
        self.dataset.save_episode()
        print(f"  Episode saved to {self.dataset.root}", flush=True)
        print(f"  To push to HuggingFace: dataset.push_to_hub()", flush=True)

    def get_joint_positions_deg(self) -> np.ndarray:
        """Get current joint positions in degrees."""
        obs = self.robot.get_observation()

        joints_deg = np.array([
            obs["shoulder_pan.pos"],
            obs["shoulder_lift.pos"],
            obs["elbow_flex.pos"],
            obs["wrist_flex.pos"],
            obs["wrist_roll.pos"],
        ])

        return joints_deg

    def update_placo_joints(self, joints_deg: np.ndarray):
        """Update placo robot with current joint positions."""
        joints_rad = np.deg2rad(joints_deg)
        for i, joint_name in enumerate(JOINT_NAMES):
            self.placo_robot.set_joint(joint_name, joints_rad[i])
        self.placo_robot.update_kinematics()

    def get_frame_position(self, frame_name: str) -> np.ndarray:
        """Get position of a frame after updating kinematics."""
        T = self.placo_robot.get_T_world_frame(frame_name)
        return T[:3, 3]

    def get_all_frame_positions(self) -> list:
        """Get positions of all robot frames for visualization."""
        positions = []
        for frame_name in ROBOT_FRAMES:
            pos = self.get_frame_position(frame_name)
            positions.append(pos)
        return positions

    def get_robot_state(self) -> np.ndarray:
        """Get current robot joint state, padded to 8D for X-VLA."""
        obs = self.robot.get_observation()

        state_7d = np.array([
            obs["shoulder_pan.pos"],
            obs["shoulder_lift.pos"],
            obs["elbow_flex.pos"],
            obs["wrist_flex.pos"],
            obs["wrist_roll.pos"],
            obs["gripper.pos"],
            obs["gripper.pos"],
        ])

        state_8d = np.zeros(8, dtype=np.float32)
        state_8d[:7] = state_7d

        return state_8d

    def run_inference(self, top_img: np.ndarray, wrist_img: np.ndarray, state: np.ndarray) -> np.ndarray:
        """Run X-VLA inference, return action chunk [chunk_size, 7]."""

        top_pil = Image.fromarray(top_img).resize((224, 224), Image.BILINEAR)
        wrist_pil = Image.fromarray(wrist_img).resize((224, 224), Image.BILINEAR)

        top_tensor = torch.from_numpy(np.array(top_pil)).permute(2, 0, 1)
        wrist_tensor = torch.from_numpy(np.array(wrist_pil)).permute(2, 0, 1)

        obs = {
            "observation.images.image": top_tensor.unsqueeze(0).to(self.device),
            "observation.images.image2": wrist_tensor.unsqueeze(0).to(self.device),
            "observation.state": torch.from_numpy(state).float().unsqueeze(0).to(self.device),
            "task": [self.instruction],
        }

        preprocessed = self.preprocess(obs)
        self.policy.reset()

        with torch.no_grad():
            action_chunk_20d = self.policy.predict_action_chunk(preprocessed)
            # Shape: [batch=1, chunk_size=30, action_dim=20]

        # Don't postprocess - extract numpy directly (same as smoke_test)
        chunk_20d = action_chunk_20d.squeeze(0).cpu().numpy()  # [30, 20]

        # Verify we got 30 actions
        if chunk_20d.shape[0] != 30:
            print(f"[WARN] Expected 30 actions, got {chunk_20d.shape[0]}", flush=True)

        chunk_7d = convert_ee6d_to_7d(chunk_20d)

        return chunk_7d

    def log_coordinate_frame(self):
        """Log coordinate axes at robot base (once)."""
        axis_length = 0.1

        # X axis - red
        rr.log("/world/axes/x", rr.Arrows3D(
            origins=[[0, 0, 0]],
            vectors=[[axis_length, 0, 0]],
            colors=[[255, 0, 0]],
            radii=[0.003],
        ))
        # Y axis - green
        rr.log("/world/axes/y", rr.Arrows3D(
            origins=[[0, 0, 0]],
            vectors=[[0, axis_length, 0]],
            colors=[[0, 255, 0]],
            radii=[0.003],
        ))
        # Z axis - blue
        rr.log("/world/axes/z", rr.Arrows3D(
            origins=[[0, 0, 0]],
            vectors=[[0, 0, axis_length]],
            colors=[[0, 0, 255]],
            radii=[0.003],
        ))

        # Labels
        rr.log("/world/axes/x_label", rr.Points3D([[axis_length + 0.02, 0, 0]], radii=[0.001]))
        rr.log("/world/axes/y_label", rr.Points3D([[0, axis_length + 0.02, 0]], radii=[0.001]))
        rr.log("/world/axes/z_label", rr.Points3D([[0, 0, axis_length + 0.02]], radii=[0.001]))

    def log_robot_arm(self, frame_positions: list):
        """Log the robot arm as connected joints."""
        positions = np.array(frame_positions)

        # Log joint positions as spheres (white)
        rr.log("/world/robot/joints", rr.Points3D(
            positions,
            colors=[[200, 200, 200]] * len(positions),
            radii=[0.012] * len(positions),
        ))

        # Log links as lines connecting joints (gray)
        rr.log("/world/robot/links", rr.LineStrips3D(
            [positions],
            colors=[[150, 150, 150]],
            radii=[0.006],
        ))

        # Log end-effector (green, larger)
        ee_pos = positions[-1]
        rr.log("/world/robot/ee", rr.Points3D(
            [ee_pos],
            colors=[[0, 255, 0]],
            radii=[0.018],
        ))

    def log_action_chunk(self, action_chunk: np.ndarray, ee_pos: np.ndarray):
        """Log action chunk with labels and proper styling."""
        chunk_positions = action_chunk[:, :3]  # [30, 3]
        chunk_size = len(chunk_positions)

        # Create rainbow colors for the 30 positions
        colors = []
        for i in range(chunk_size):
            t = i / (chunk_size - 1) if chunk_size > 1 else 0
            # HSV to RGB (hue from 0 to 0.8 for red to violet)
            h = t * 0.8
            r, g, b = self._hsv_to_rgb(h, 1.0, 1.0)
            colors.append([int(r * 255), int(g * 255), int(b * 255)])

        # Log action chunk positions as BIG spheres
        rr.log("/world/action_chunk/points", rr.Points3D(
            chunk_positions,
            colors=colors,
            radii=[0.015] * chunk_size,  # Big spheres
        ))

        # Log connecting lines (thin)
        for i in range(chunk_size - 1):
            rr.log(f"/world/action_chunk/line_{i}", rr.LineStrips3D(
                [[chunk_positions[i], chunk_positions[i + 1]]],
                colors=[colors[i]],
                radii=[0.003],  # Thin lines
            ))

        # Log labels for key positions (every 5th + first + last)
        label_indices = [0, 5, 10, 15, 20, 25, 29] if chunk_size >= 30 else list(range(0, chunk_size, 5)) + [chunk_size - 1]
        label_indices = sorted(set(label_indices))

        for idx in label_indices:
            if idx < chunk_size:
                pos = chunk_positions[idx]
                # Offset label slightly above the point
                label_pos = pos + np.array([0, 0, 0.025])
                rr.log(f"/world/action_chunk/label_a{idx}", rr.TextDocument(
                    f"a{idx}",
                    media_type=rr.MediaType.TEXT,
                ))

        # Log line from current EE to first action chunk point (cyan, dashed effect)
        rr.log("/world/ee_to_a0", rr.LineStrips3D(
            [[ee_pos, chunk_positions[0]]],
            colors=[[0, 255, 255]],
            radii=[0.002],
        ))

    def _hsv_to_rgb(self, h, s, v):
        """Convert HSV to RGB (h in 0-1)."""
        import colorsys
        return colorsys.hsv_to_rgb(h, s, v)

    def log_to_rerun(self, top_img: np.ndarray, wrist_img: np.ndarray,
                     action_chunk: np.ndarray, frame_positions: list):
        """Log all data to Rerun."""

        # Log camera images
        rr.log("/cameras/top/image", rr.Image(top_img))
        rr.log("/cameras/wrist/image", rr.Image(wrist_img))

        # Log robot arm
        self.log_robot_arm(frame_positions)

        # Log action chunk
        ee_pos = np.array(frame_positions[-1])
        self.log_action_chunk(action_chunk, ee_pos)

    def run(self):
        """Main loop."""
        print("\n" + "=" * 60, flush=True)
        print("X-VLA LIVE VISUALIZATION", flush=True)
        print("=" * 60, flush=True)
        print("\nSetup:", flush=True)

        self.setup_robot()
        self.setup_kinematics()
        self.setup_cameras()
        self.setup_model()
        self.setup_recording()

        # Log coordinate frame once
        self.log_coordinate_frame()

        print("\n" + "-" * 60, flush=True)
        print("RUNNING - Move the robot manually!", flush=True)
        print(f"Task: '{self.instruction}'", flush=True)
        if self.recording:
            print(f"Recording: ENABLED -> {self.repo_id}", flush=True)
        print(flush=True)
        print("3D View shows:", flush=True)
        print("  - RGB axes at origin (X=red, Y=green, Z=blue)", flush=True)
        print("  - Robot arm (white joints, gray links)", flush=True)
        print("  - End-effector (large green sphere)", flush=True)
        print("  - Action chunk: 30 positions (a0-a29, rainbow)", flush=True)
        print("    Big spheres + thin connecting lines", flush=True)
        print(flush=True)
        print("Press Ctrl+C to exit", flush=True)
        print("-" * 60 + "\n", flush=True)

        loop_frame_count = 0
        start_time = time.time()

        try:
            while True:
                loop_start = time.time()

                # Capture images
                top_frame = self.top_camera.read()
                wrist_frame = self.wrist_camera.read()

                if top_frame is None or wrist_frame is None:
                    print("[WARN] Camera read failed", flush=True)
                    time.sleep(0.1)
                    continue

                # Get joint positions and update FK
                joints_deg = self.get_joint_positions_deg()
                self.update_placo_joints(joints_deg)

                # Get all frame positions for robot visualization
                frame_positions = self.get_all_frame_positions()
                ee_pos = frame_positions[-1]

                # Get robot state for model
                state = self.get_robot_state()

                # Run inference
                inference_start = time.time()
                action_chunk = self.run_inference(top_frame, wrist_frame, state)
                inference_time = time.time() - inference_start

                # Log to Rerun
                self.log_to_rerun(top_frame, wrist_frame, action_chunk, frame_positions)

                # Record to dataset (if enabled)
                self.add_frame_to_dataset(top_frame, wrist_frame, state, action_chunk)

                loop_frame_count += 1

                # Print status every 10 frames
                elapsed = time.time() - start_time
                if loop_frame_count % 10 == 0:
                    fps = loop_frame_count / elapsed
                    chunk_start = action_chunk[0, :3]
                    rec_status = f" | Rec: {self.frame_count}" if self.recording else ""
                    print(f"Frame {loop_frame_count:4d} | FPS: {fps:.1f} | "
                          f"Inf: {inference_time*1000:.0f}ms | "
                          f"EE: [{ee_pos[0]:.3f}, {ee_pos[1]:.3f}, {ee_pos[2]:.3f}] | "
                          f"a0: [{chunk_start[0]:.3f}, {chunk_start[1]:.3f}, {chunk_start[2]:.3f}]"
                          f"{rec_status}",
                          flush=True)

                # Target ~5 FPS
                loop_time = time.time() - loop_start
                sleep_time = max(0, 0.2 - loop_time)
                time.sleep(sleep_time)

        except KeyboardInterrupt:
            print("\n\nStopping...", flush=True)
        finally:
            self.cleanup()

    def cleanup(self):
        """Clean up resources."""
        print("Cleaning up...", flush=True)

        # Save recorded episode first
        self.save_episode()

        if self.top_camera:
            self.top_camera.disconnect()
        if self.wrist_camera:
            self.wrist_camera.disconnect()
        if self.robot:
            self.robot.disconnect()

        if self.viewer_pid:
            try:
                os.kill(self.viewer_pid, signal.SIGTERM)
                print(f"Killed Rerun viewer (PID {self.viewer_pid})", flush=True)
            except:
                pass
        else:
            try:
                subprocess.run(["pkill", "-f", "rerun"], capture_output=True)
            except:
                pass

        print("Cleanup complete", flush=True)


def main():
    global INSTRUCTION

    parser = argparse.ArgumentParser(description="Live X-VLA visualization")
    parser.add_argument("--instruction", type=str, default=INSTRUCTION,
                        help="Task instruction for the model")
    parser.add_argument("--record", action="store_true",
                        help="Enable recording to LeRobot dataset")
    parser.add_argument("--repo-id", type=str, default="thor/xvla-live-demo",
                        help="HuggingFace repo ID for the dataset (default: thor/xvla-live-demo)")
    parser.add_argument("--data-dir", type=str, default="./recordings",
                        help="Local directory to save dataset (default: ./recordings)")
    args = parser.parse_args()

    INSTRUCTION = args.instruction

    viz = LiveVisualizer(args)
    viz.run()


if __name__ == "__main__":
    main()
