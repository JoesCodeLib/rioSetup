# First VLA Training Guide: SO101 Cloth Folding with Rio

Complete step-by-step guide to train a Vision-Language-Action model on your SO101 robot to fold a cloth, using Rio for the entire pipeline.

---

## Hardware Setup (Confirmed)

- SO101 leader arm (teleoperation) + SO101 follower arm (robot)
- Intel RealSense D435 camera
- Ubuntu 22.04 Jammy Jellyfish
- 2 GPUs
- Already calibrated motors and got basic teleop working via Rio

---

**GPU requirement warning:** Pi0.5 LoRA fine-tuning needs **~22.5 GB VRAM minimum** on a single GPU. If your GPUs have less than that, you'll need to use both GPUs together (see the Multi-GPU section at the bottom). Run this to check your VRAM:

```bash
nvidia-smi
```

Look at the "Memory Total" column. If each GPU has 24GB+ (e.g., RTX 3090, RTX 4090, A5000), you're good with a single GPU. If each has less (e.g., RTX 3060 12GB), you'll need both GPUs via FSDP, or it may not fit at all.

---

## Phase 0: Understand What You're About to Do

The full pipeline looks like this:

```
[You teleop the robot folding cloth 30+ times]
        |
        v
   .vla files (Rio's recording format)
        |
        v
   LeRobot dataset (Parquet + metadata)
        |
        v
   OpenPI fine-tunes Pi0.5 on your data
        |
        v
   Checkpoint (trained model weights)
        |
        v
   Rio loads checkpoint, robot folds cloth autonomously
```

---

## Phase 1: Create Your Station Config (with Camera + Recorder)

The existing `so100_station.py` is bare -- it only defines the arm, no camera, no recorder. You need a full config.

### Step 1.1: Find your RealSense serial number

Plug in your D435 and run:

```bash
rs-enumerate-devices | grep "Serial Number"
```

You should see something like:

```
Serial Number  :  123456789012
```

Write down this serial number. You'll need it in the next step.

If `rs-enumerate-devices` is not found, install it:

```bash
sudo apt install librealsense2-utils
```

### Step 1.2: Create the station config file

Create a new file at `rio/examples/cfg/stations/so101_train_station.py`:

```python
from dataclasses import dataclass, field

from rio.cfg import Camera, NodeCfg
from rio.cfg.common import RecorderCfg, VisualizerCfg


@dataclass
class SO101TrainStation:
    # ── Follower arm (the robot that moves) ──
    arm: str = "SoArm"
    arm_cfg: NodeCfg | None = field(
        default_factory=lambda: NodeCfg(
            addr="127.0.0.1:5555",
            port="/dev/ttyACM0",  # <-- CHANGE if your follower is on a different port
            calibration_file="/home/YOUR_USERNAME/.cache/huggingface/lerobot/calibration/robots/so100_follower/follower_L.json",  # <-- CHANGE to your actual path
            robot_controller="joint_pos",
            robot_model="so100",
        )
    )

    gripper: str | None = None  # SO101 gripper is part of the arm joints

    # ── Camera ──
    cameras: dict[str, Camera] = field(
        default_factory=lambda: {
            "camera_1": Camera(
                addr="127.0.0.1:5130",
                cam_type="Realsense",
                serial="YOUR_SERIAL_HERE",  # <-- CHANGE to your D435 serial number
                model="D400",
                enable_depth=False,
                resolution=(480, 640),
            ),
        }
    )

    # ── Recorder (THIS is what was missing from the basic SO100Station) ──
    recorder: str | None = "Recorder"
    recorder_cfg: RecorderCfg = field(
        default_factory=lambda: RecorderCfg(
            path="data/cloth_folding/",
            video_codec="libx264",
            start_recording=False,  # We control start/stop manually via keyboard
        )
    )

    # ── Visualizer (optional but helpful -- shows live camera feed) ──
    visualizer: str | None = "Rerun"
    visualizer_cfg: VisualizerCfg = field(default_factory=VisualizerCfg)
```

**IMPORTANT: Replace these three values:**
1. `port` -- Check which port your follower is on: `ls /dev/ttyACM*`
2. `calibration_file` -- Your actual username and calibration file path
3. `serial` -- Your RealSense D435 serial number from Step 1.1

### Step 1.3: Create the data collection teleop script

Create a new file at `rio/examples/teleop_so101_record.py`:

```python
"""
SO101 teleoperation with keyboard-controlled recording.

Controls:
  - Leader arm: move the leader to control the follower
  - 'n' key:    Start recording a new episode
  - 's' key:    Save (stop) the current episode
  - Ctrl+C:     Exit (auto-saves any unsaved episode)

Workflow:
  1. Run this script
  2. Press Enter to start
  3. Position the cloth and robot
  4. Press 'n' to start recording
  5. Teleop the robot to fold the cloth
  6. Press 's' to save the episode
  7. Reset the cloth to its starting position
  8. Press 'n' again for the next episode
  9. Repeat 30+ times
  10. Ctrl+C to exit when done
"""
import multiprocessing as mp
from contextlib import nullcontext
from dataclasses import dataclass, field

import tyro
from loguru import logger
from rio_hw import time
from rio_hw.middleware import ServerManager

from examples.cfg.stations.so101_train_station import SO101TrainStation
from rio.cfg import NodeCfg
from rio.envs.env import make_env


def teleop_record(args, env, teleop, teleop_keyboard, visualizer):
    """Main teleoperation loop with keyboard-controlled recording."""

    if visualizer:
        visualizer.set_robot_model(
            "world/robot", robot_description=env.robot.urdf_path, variant=None
        )

    print("\n" + "=" * 60)
    print("  SO101 CLOTH FOLDING DATA COLLECTION")
    print("=" * 60)
    print("\n  Controls:")
    print("    'n'    = Start recording new episode")
    print("    's'    = Save (stop) current episode")
    print("    Ctrl+C = Exit\n")
    print("  Workflow:")
    print("    1. Position cloth, press 'n' to start recording")
    print("    2. Teleop the fold")
    print("    3. Press 's' to save")
    print("    4. Reset cloth, press 'n' again")
    print("=" * 60)
    input("\nPress Enter to start...")
    time.sleep(0.5)

    freq = args.freq
    dt = 1.0 / freq
    command_latency = dt / 2
    t_start = time.now()
    it = 0
    episode_count = 0
    env.set_start_time(t_start)
    env.set_instruction(args.instruction)
    key_pressed = None
    action = None

    try:
        while True:
            t_cycle_end = t_start + (it + 1) * dt
            t_sample = t_cycle_end - command_latency
            t_cmd_target = t_cycle_end + dt

            time.precise_wait(t_sample)

            # Get teleop state from leader arm
            teleop_state = teleop.get_state()
            teleop_joint_q = teleop_state["joint_q"]
            teleop_gripper_pos = teleop_state["gripper_position"]

            # Get keyboard input
            keyboard_state = teleop_keyboard.get_state()
            key_pressed = keyboard_state["alphanumeric_state"][0]

            # Handle recorder controls
            is_saving = False
            is_closed = True
            if env.recorder:
                recorder_state = env.recorder.get_state()
                is_saving = recorder_state.get("is_saving", False)
                is_closed = recorder_state.get("is_closed", True)

            if env.recorder and key_pressed is not None:
                key_char = chr(key_pressed)
                if key_char == "n" and is_closed:
                    episode_count += 1
                    env.recorder.new_trajectory(wait=False)
                    print(f"\n  >>> RECORDING Episode {episode_count}... (press 's' to save)")
                elif key_char == "s" and not is_saving and not is_closed:
                    env.recorder.save(wait=False)
                    print(f"  >>> SAVED Episode {episode_count}. Reset cloth, then press 'n'.")

            # Only control robot when NOT saving
            if not is_saving:
                if teleop_joint_q is not None and teleop_gripper_pos is not None:
                    action = env.build_action(teleop_joint_q, teleop_gripper_pos)
                    t_target = t_cmd_target + args.arm_latency
                    env.move(action, t_target)

                step = env.get_state(action=action)

                # Only record if recorder is active (not closed, not saving)
                if env.recorder and not is_closed and not is_saving:
                    env.recorder.record_step(step)

                if visualizer:
                    visualizer.log_env_state("env", step)

            time.precise_wait(t_cycle_end)
            it += 1

    except KeyboardInterrupt:
        pass
    finally:
        if env.recorder:
            env.recorder.save(wait=True)
        print(f"\n  Done! Recorded {episode_count} episodes total.")
        print(f"  Data saved to: data/cloth_folding/")


def main(args):
    args.action_space = "joint_pos"
    servers, clients, env = make_env(
        args,
        teleop_module="robots",
    )
    with ServerManager(args.mw, list(servers.values())):
        with (
            env,
            clients["teleop"]() as teleop,
            clients["teleop_keyboard"]() as teleop_keyboard,
            clients.get("visualizer", lambda: nullcontext())() as visualizer,
        ):
            try:
                teleop_record(args, env, teleop, teleop_keyboard, visualizer)
            except KeyboardInterrupt:
                pass


@dataclass
class Args(SO101TrainStation):
    arm_latency: float = 0.01
    gripper_latency: float = 0.01

    mw: str = "Thread"
    mp_method: str = "spawn"
    freq: int = 50

    # Leader arm for teleoperation
    teleop: str = "SoArm"
    teleop_cfg: NodeCfg = field(
        default_factory=lambda: NodeCfg(
            port="/dev/ttyACM1",  # <-- CHANGE if your leader is on a different port
            motors_enabled=False,
            robot_model="so100",
            robot_controller="joint_pos",
            calibration_file="/home/YOUR_USERNAME/.cache/huggingface/lerobot/calibration/robots/so100_follower/leader_R.json",  # <-- CHANGE
        )
    )

    # Keyboard for recording controls
    teleop_keyboard: str = "Keyboard"
    teleop_keyboard_cfg: NodeCfg = field(
        default_factory=lambda: NodeCfg(
            freq=50,
        )
    )

    gripper: str | None = None
    action_space: str = "JOINT_POS"

    instruction: str = "Pick up a corner of the cloth and fold it."


if __name__ == "__main__":
    args = tyro.cli(Args)
    print(args)
    mp.set_start_method(args.mp_method, force=True)
    main(args)
```

**IMPORTANT: Replace these values:**
1. `teleop_cfg` `port` -- Your leader arm's USB port (check `ls /dev/ttyACM*`)
2. `teleop_cfg` `calibration_file` -- Your leader arm's calibration file path
3. Same for `arm_cfg` in the station config if not already done

---

## Phase 2: Collect Training Data (30+ Episodes)

### Step 2.1: Install required dependencies

```bash
cd /path/to/rio
uv sync --all-extras
```

Also make sure the RealSense SDK is set up:

```bash
sudo chmod +x scripts/setup/realsense.sh
sudo ./scripts/setup/realsense.sh
```

### Step 2.2: Set up your physical workspace

Before collecting data, make your workspace consistent:
- Place the cloth in the **same general area** every time (doesn't need to be pixel-perfect, but roughly consistent)
- Position the D435 camera so it has a clear overhead or angled view of the cloth and the robot arm
- Mount the camera if possible -- it should NOT move between episodes
- Make sure lighting is consistent (no flickering, no dramatic shadows)

### Step 2.3: Run data collection

```bash
cd /path/to/rio
uv run -m examples.teleop_so101_record
```

**What you should see:**

```
SO101TrainStation(arm='SoArm', arm_cfg=NodeCfg(...), ...)

======================================================
  SO101 CLOTH FOLDING DATA COLLECTION
======================================================

  Controls:
    'n'    = Start recording new episode
    's'    = Save (stop) current episode
    Ctrl+C = Exit

  Workflow:
    1. Position cloth, press 'n' to start recording
    2. Teleop the fold
    3. Press 's' to save
    4. Reset cloth, press 'n' again
======================================================

Press Enter to start...
```

If you also have the Rerun visualizer enabled, a Rerun window will open showing the live camera feed and robot state.

### Step 2.4: Record episodes

The recording workflow for each episode:

1. **Position the cloth** in its unfolded starting position
2. **Press `n`** on your keyboard -- you'll see:
   ```
   >>> RECORDING Episode 1... (press 's' to save)
   ```
3. **Use the leader arm** to fold the cloth. Move smoothly and deliberately. Each episode should take roughly 5-15 seconds.
4. **Press `s`** to save -- you'll see:
   ```
   >>> SAVED Episode 1. Reset cloth, then press 'n'.
   ```
   Then in the logs:
   ```
   Recorder saving trajectory DO NOT INTERRUPT...
   Recorder saved trajectory to data/cloth_folding/traj_0001.vla
   ```
5. **Reset the cloth** to its unfolded position. Vary the starting position slightly each time (rotate it a little, shift it left/right). This teaches the model to generalize.
6. **Press `n`** to start the next episode
7. **Repeat 30+ times.** 30 is the minimum. 50 is better. 100 is great.

**Tips for good data:**
- Move smoothly, not jerkily
- Vary the cloth's starting position and orientation slightly each episode
- Keep a consistent folding strategy (always grab the same corner, fold in the same direction)
- If you mess up an episode, just press 's' to save it anyway and do another clean one later -- a few bad episodes won't hurt
- The entire collection session for 30 episodes should take about 20-40 minutes

### Step 2.5: Verify your data

When you're done (press Ctrl+C to exit), check that your data was saved:

```bash
ls data/cloth_folding/
```

You should see files like:

```
traj_0001.vla
traj_0002.vla
traj_0003.vla
...
traj_0030.vla
```

Each `.vla` file is one episode. You should have one per episode you recorded.

Optional -- replay an episode to visually verify it looks correct:

```bash
uv sync --all-extras --group rerun
uv run -m examples.replay_data --loader-cfg.path data/cloth_folding/traj_0001.vla
```

This opens a Rerun window showing the recorded camera feed and robot joint positions played back. Make sure it looks like a valid cloth-folding demonstration.

---

## Phase 3: Convert Data to LeRobot Format

OpenPI (the training framework) reads data in **LeRobot format**, not Rio's `.vla` format. You need to convert.

### Step 3.1: Install conversion dependencies

```bash
uv sync --all-extras --group openpi
```

### Step 3.2: Run the conversion

The existing `convert.py` script has a DROID feature mapping hardcoded that assumes 3 cameras and 7 joints. Your SO101 has 1 camera and 5 arm joints + 1 gripper. You need to use the generic converter with the correct mapping.

Create a small conversion script at `rio/examples/data/convert_so101.py`:

```python
"""Convert SO101 cloth folding data from robodm (.vla) to LeRobot format."""

import argparse
import shutil
from pathlib import Path

from loguru import logger


def main():
    parser = argparse.ArgumentParser(description="Convert SO101 data to LeRobot format")
    parser.add_argument("--input", "-i", type=str, default="data/cloth_folding/",
                        help="Path to directory containing .vla files")
    parser.add_argument("--repo-id", type=str, default="local/so101_cloth_folding",
                        help="LeRobot repo ID for the dataset")
    parser.add_argument("--fps", type=int, default=50, help="Recording frequency")
    parser.add_argument("--clean", action="store_true", help="Remove existing output first")
    args = parser.parse_args()

    from rio.data import LeRobotFormatter

    output_path = str(Path.home() / ".cache" / "huggingface" / "lerobot" / args.repo_id)

    if args.clean and Path(output_path).exists():
        logger.warning(f"Removing existing output directory: {output_path}")
        shutil.rmtree(output_path)

    # Feature mapping for SO101 with 1 camera
    # Maps robodm keys (left) to LeRobot keys (right)
    feature_mapping = {
        "observation/cameras/camera_1/rgb": "image",
        "observation/proprio": "state",
        "action": "actions",
        "instruction": "task",
    }

    formatter = LeRobotFormatter(
        robodm_path=args.input,
        output_path=output_path,
        repo_id=args.repo_id,
        fps=args.fps,
        robot_type="so101",
        task="Pick up a corner of the cloth and fold it.",
        verbose=True,
        feature_mapping=feature_mapping,
        feature_transforms=None,
        only_mapped_keys=True,
    )

    logger.info(f"Converting {args.input} to LeRobot format...")
    formatter.convert()
    logger.info(f"Done! Output at: {output_path}")


if __name__ == "__main__":
    main()
```

Run it:

```bash
cd /path/to/rio
python examples/data/convert_so101.py --input data/cloth_folding/ --repo-id local/so101_cloth_folding --clean
```

**What you should see:**

```
Converting data/cloth_folding/ to LeRobot format...
Processing traj_0001.vla (1/30)...
Processing traj_0002.vla (2/30)...
...
Processing traj_0030.vla (30/30)...
Done! Output at: /home/YOUR_USERNAME/.cache/huggingface/lerobot/local/so101_cloth_folding
```

### Step 3.3: Verify the converted dataset

```bash
ls ~/.cache/huggingface/lerobot/local/so101_cloth_folding/
```

You should see something like:

```
data/
meta/
info.json
stats.json (may or may not exist yet)
```

---

## Phase 4: Install OpenPI

OpenPI is the training framework. It does NOT come with Rio -- you clone it separately.

### Step 4.1: Run the setup script

```bash
cd /path/to/rio
bash scripts/setup/vla/pi0_setup.sh
```

**What you should see:**

```
Starting OpenPI installation...
================================
The directory 'third_party' will be created at: /path/to/rio/third_party
Do you want to proceed? (y/n):
```

Press `y`. It will:
1. Create `third_party/` directory
2. Clone the OpenPI repo from GitHub
3. Install OpenPI's dependencies via `uv`
4. Install the Rio-OpenPI integration

This takes a few minutes. When done, you should see the `third_party/openpi/` directory.

### Step 4.2: Verify OpenPI installation

```bash
cd third_party/openpi
uv run python -c "import openpi; print('OpenPI installed successfully')"
```

If you see `OpenPI installed successfully`, you're good.

---

## Phase 5: Configure Training

### Step 5.1: Add your training config to OpenPI

You need to edit the OpenPI training config file to tell it about your SO101 dataset.

Open this file:

```
third_party/openpi/src/openpi/training/config.py
```

This is a large Python file with many `TrainConfig(...)` entries. Find the list where all configs are defined (look for a section with multiple `TrainConfig` blocks) and add yours. Add the following config block inside that list:

```python
    TrainConfig(
        name="pi05_so101_cloth_folding",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            discrete_state_input=False,
        ),
        data=LeRobotLiberoDataConfig(
            repo_id="local/so101_cloth_folding",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "gs://openpi-assets/checkpoints/pi05_base/params"
        ),
        num_train_steps=20_000,
        batch_size=16,  # 16 is safer for memory; increase to 32 if your GPU handles it
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=5_000,
            peak_lr=5e-5,
            decay_steps=500_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
    ),
```

**Make sure:**
- The `repo_id` matches exactly what you used in the conversion step (`local/so101_cloth_folding`)
- The imports at the top of the file already include `LeRobotLiberoDataConfig`, `DataConfig`, `TrainConfig`, `weight_loaders`, `pi0_config`, and `_optimizer` -- just scroll up to verify

**Note about `LeRobotLiberoDataConfig` vs `LeRobotDROIDDataConfig`:** We use the Libero config because it's more generic and doesn't hardcode DROID-specific action dimensions (32-dim). Your SO101 has a much smaller action space and the Libero config handles that.

### Step 5.2: Compute normalization statistics

OpenPI needs to know the statistical distribution of your data (mean, std of joint positions, images, etc.) before training:

```bash
cd /path/to/rio/third_party/openpi
uv run scripts/compute_norm_stats.py --config-name pi05_so101_cloth_folding
```

**What you should see:**

```
Loading dataset local/so101_cloth_folding...
Computing statistics for 30 episodes...
...
Saving norm stats...
Done!
```

This reads through all your converted episodes and computes normalization values. It should take a minute or two.

---

## Phase 6: Train

This is where the actual model training happens.

### Step 6.1: Start training (Single GPU)

```bash
cd /path/to/rio/third_party/openpi

JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
    uv run scripts/train.py pi05_so101_cloth_folding \
    --exp-name=cloth_fold_v1 \
    --overwrite
```

**What the environment variables do:**
- `JAX_PLATFORMS=cuda` -- tells JAX to use your GPU
- `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9` -- allocates 90% of GPU memory to training (leave some for the OS)

### Step 6.2: What to expect during training

**First ~2 minutes:** The script will download the Pi0.5 base model weights from Google Cloud Storage. This is a one-time ~3-6 GB download. You'll see:

```
Downloading checkpoint from gs://openpi-assets/checkpoints/pi05_base/params...
```

**After download:** Training starts. You'll see output like:

```
Step 0: loss=2.345, lr=0.00000
Step 100: loss=1.876, lr=0.00001
Step 200: loss=1.543, lr=0.00002
...
```

The loss should generally trend downward over time. It won't be a smooth curve -- it will bounce around -- but the overall trend should be down.

**Training duration:** With 30 episodes and 20,000 steps on a single modern GPU (RTX 3090/4090):
- ~2-6 hours depending on GPU speed and batch size

**Checkpoints:** The training script automatically saves checkpoints periodically. You'll find them at:

```
third_party/openpi/checkpoints/pi05_so101_cloth_folding/cloth_fold_v1/
```

Inside you'll see folders like `step_0/`, `step_5000/`, `step_10000/`, etc., plus a `latest/` symlink.

### Step 6.3: Start training (Two GPUs -- FSDP)

If you want to use both of your GPUs:

```bash
cd /path/to/rio/third_party/openpi

JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
    uv run scripts/train.py pi05_so101_cloth_folding \
    --exp-name=cloth_fold_v1 \
    --fsdp-devices 2 \
    --overwrite
```

The only difference is `--fsdp-devices 2`.

**What FSDP does:** It splits (shards) the model parameters across both GPUs. This means:
- Each GPU holds half the model, so each needs less VRAM
- The batch is processed in parallel across both GPUs
- Training is faster (roughly 1.5-1.8x, not a full 2x due to communication overhead)

**When to use 2 GPUs:**
- If a single GPU runs out of memory (you'll see `OOM` or `ResourceExhausted` errors) -- use 2 GPUs
- If you want faster training -- use 2 GPUs
- If training already fits on 1 GPU and speed isn't an issue -- 1 GPU is simpler and works fine

**Important:** Both GPUs should be the same model (same VRAM). If you have mismatched GPUs (e.g., one RTX 3090 and one RTX 3060), FSDP will be bottlenecked by the smaller GPU.

### Step 6.4: Know when training is "done enough"

20,000 steps is a reasonable starting point. Signs that training went well:
- Loss decreased from its starting value (e.g., started at ~2.5, ended at ~0.5-1.0)
- You didn't see `NaN` losses (if you do, reduce learning rate or batch size)

You don't need to wait for perfect convergence. The model is already pre-trained -- you're just teaching it YOUR specific robot and task. Even 10,000 steps can produce reasonable results.

---

## Phase 7: Deploy the Trained Model

Now you get to see it actually work.

### Step 7.1: Create the deployment config

Create a new file at `rio/examples/cfg/so101_pi05_deploy.py`:

```python
"""Station config for deploying a trained Pi0.5 policy on SO101."""

try:
    import openpi.models.pi0_config as pi0_config
    import openpi.training.weight_loaders as weight_loaders
    from openpi.training.config import DataConfig, LeRobotLiberoDataConfig, TrainConfig
except ImportError as e:
    raise ImportError("Install openpi first: bash scripts/setup/vla/pi0_setup.sh") from e

from dataclasses import dataclass, field

import numpy as np
from rio.cfg import Camera, NodeCfg
from rio.cfg.common import VisualizerCfg


@dataclass
class StationCfg:
    # ── Observation transform ──
    # This maps Rio's observation format to what Pi0.5 expects
    def obs_transforms(obs, prompt=None):
        image = obs["camera_1"][..., ::-1]  # BGR -> RGB

        # Build state vector from joint positions + gripper
        joint_q = obs["proprio_joints"].astype(np.float64)
        gripper = obs["gripper_position"]

        return {
            "observation/image": image,
            "observation/state": np.concatenate([joint_q, [gripper]]),
            "prompt": prompt,
        }

    @dataclass
    class PolicyInterfaceConfig:
        instruction: str | None = None
        resolutions: list[tuple[int, int]] = None
        proprio_dim: int = 6  # 5 arm joints + 1 gripper
        action_dim: int = 6   # 5 arm joints + 1 gripper
        chunk_size: int = 10  # action_horizon from training config
        use_rtc: bool = False
        freq: int = 200
        max_buffer_size: int = 30
        chunk_request_threshold: float = 0.1
        camera_keys: list[str] = field(default_factory=lambda: ["camera_1"])

        def __post_init__(self):
            if self.resolutions is None:
                self.resolutions = [(480, 640)]

    @dataclass
    class PolicyConfig:
        # CHANGE THIS to your actual checkpoint path:
        policy_path: str = "third_party/openpi/checkpoints/pi05_so101_cloth_folding/cloth_fold_v1/latest"
        train_config: str | TrainConfig = field(
            default_factory=lambda: TrainConfig(
                name="pi05_so101_cloth_folding",
                model=pi0_config.Pi0Config(
                    pi05=True,
                    action_horizon=10,
                    discrete_state_input=False,
                ),
                data=LeRobotLiberoDataConfig(
                    repo_id="local/so101_cloth_folding",
                    base_config=DataConfig(prompt_from_task=True),
                    extra_delta_transform=False,
                ),
                weight_loader=weight_loaders.CheckpointWeightLoader(
                    "gs://openpi-assets/checkpoints/pi05_base/params"
                ),
            )
        )
        compile: bool = False
        device: str = "cuda:0"
        obs_transforms: callable = field(default_factory=lambda: StationCfg.obs_transforms)
        dummy_obs: dict[str, np.ndarray] = field(
            default_factory=lambda: {
                "camera_1": np.zeros((480, 640, 3), dtype=np.uint8),
                "proprio_joints": np.zeros((5,), dtype=np.float32),
                "gripper_position": 0.0,
            }
        )

    # ── Follower arm ──
    arm: str = "SoArm"
    arm_cfg: NodeCfg | None = field(
        default_factory=lambda: NodeCfg(
            addr="127.0.0.1:5555",
            port="/dev/ttyACM0",  # <-- CHANGE
            calibration_file="/home/YOUR_USERNAME/.cache/huggingface/lerobot/calibration/robots/so100_follower/follower_L.json",  # <-- CHANGE
            robot_controller="joint_pos",
            robot_model="so100",
        )
    )

    gripper: str | None = None

    # ── Camera ──
    cameras: dict[str, Camera] = field(
        default_factory=lambda: {
            "camera_1": Camera(
                addr="127.0.0.1:5130",
                cam_type="Realsense",
                serial="YOUR_SERIAL_HERE",  # <-- CHANGE
                model="D400",
                enable_depth=False,
                resolution=(480, 640),
            ),
        }
    )

    # ── Policy ──
    policy: str = "Pi0"
    policy_node_cfg: PolicyInterfaceConfig = field(
        default_factory=lambda: StationCfg.PolicyInterfaceConfig()
    )
    policy_cfg: PolicyConfig = field(
        default_factory=lambda: StationCfg.PolicyConfig()
    )

    # ── Visualizer ──
    visualizer: str | None = "Rerun"
    visualizer_cfg: VisualizerCfg = field(default_factory=VisualizerCfg)

    arm_latency: float = 0.01
    gripper_latency: float = 0.01

    action_space: str = "joint_pos"

    mw: str = "Thread"
    mp_method: str = "spawn"
    freq: int = 50

    instruction: str = "Pick up a corner of the cloth and fold it."

    def __post_init__(self):
        self.policy_node_cfg.instruction = self.instruction
        self.policy_node_cfg.camera_keys = list(self.cameras.keys())
        self.policy_node_cfg.resolutions = [cam.cfg["resolution"] for cam in self.cameras.values()]
```

**IMPORTANT: Replace the same 3 values** (port, calibration_file, serial) as before.

Also update `policy_path` if your checkpoint is in a different location. The default assumes the path structure from training.

### Step 7.2: Run the policy

```bash
cd /path/to/rio
uv run -m examples.policy_inference
```

But wait -- `policy_inference.py` imports from `examples.cfg.pi05` by default. You need to either:

**Option A:** Modify `policy_inference.py` line 13 to import your config:
```python
from .cfg.so101_pi05_deploy import StationCfg
```

**Option B:** Copy `policy_inference.py` and change the import (safer, doesn't modify existing code):

```bash
cp examples/policy_inference.py examples/policy_inference_so101.py
```

Then edit the import in the copy to point to your config.

Run it:

```bash
uv run -m examples.policy_inference_so101
```

**What you should see:**

```
Loading Pi0.5 checkpoint from third_party/openpi/checkpoints/...
Constructing policy...
Policy loaded on cuda:0
Press Enter to start policy inference loop...
```

1. Place the cloth in front of the robot
2. Press Enter
3. The robot should start moving autonomously to fold the cloth
4. The Rerun visualizer will show the camera feed and what the policy is "seeing"
5. Press Ctrl+C to stop at any time

**First run expectations:**
- The robot WILL move, but it might not fold perfectly on the first try
- Look for whether it's moving in the right general direction (reaching toward the cloth, attempting a folding motion)
- If it's doing completely random things, something went wrong in data collection or conversion
- If it's approximately right but not precise, that's normal -- more data or more training steps will help

---

## Troubleshooting

### "Out of Memory" during training
- Reduce `batch_size` from 16 to 8 (or even 4) in your training config
- Use `--fsdp-devices 2` to split across both GPUs
- Make sure no other processes are using the GPU (`nvidia-smi` to check)

### "ModuleNotFoundError: No module named 'openpi'"
- Make sure you ran `bash scripts/setup/vla/pi0_setup.sh`
- Make sure you're in the right directory when running commands

### Recording produces empty .vla files
- Check that the camera is streaming: `rs-enumerate-devices` should list your D435
- Check USB connection quality -- D435 needs USB 3.0
- Make sure `start_recording=False` in RecorderCfg (so it waits for your 'n' key press)

### Robot doesn't move during policy inference
- Check `action_space` matches between training and deployment configs
- Verify the checkpoint path is correct and points to a directory with model weights
- Check the policy's `instruction` matches what you used during data collection

### Loss goes to NaN during training
- Reduce learning rate (change `peak_lr` from `5e-5` to `1e-5`)
- Reduce batch size
- Check your data conversion -- corrupted data can cause NaN

### Feature mapping errors during conversion
The observation keys in your .vla files depend on how Rio records them. If you get key errors during conversion, run this to inspect what keys are in your data:

```python
import robodm
traj = robodm.Trajectory("data/cloth_folding/traj_0001.vla", mode="r")
print(traj.features)  # Shows all available feature keys
```

Then update the `feature_mapping` dict in your conversion script to match.

---

## Summary Checklist

- [ ] Created station config with camera + recorder
- [ ] Created teleop recording script with keyboard controls
- [ ] Collected 30+ episodes of cloth folding
- [ ] Verified .vla files exist in `data/cloth_folding/`
- [ ] Converted data to LeRobot format
- [ ] Installed OpenPI via setup script
- [ ] Added training config to OpenPI's `config.py`
- [ ] Computed normalization statistics
- [ ] Trained model (20,000 steps)
- [ ] Created deployment config
- [ ] Ran policy inference and watched the robot fold
