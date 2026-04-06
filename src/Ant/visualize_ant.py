"""
Visualize a trained SAC Ant-v5 model with controllable playback speed.
The camera tracks the ant so it never walks off screen.

Requirements:
    pip install stable-baselines3[extra] gymnasium[mujoco]

Usage:
    python visualize_ant.py                        # default model path
    python visualize_ant.py --model logs/best_model
    python visualize_ant.py --model logs/best_model --fps 15 --episodes 5
"""

import time
import argparse
import gymnasium as gym
from stable_baselines3 import SAC

# ── Defaults ──────────────────────────────────────────────────────────────────
DEFAULT_MODEL    = "./logs/best_model"
DEFAULT_FPS      = 30      # target frames per second (lower = slower)
DEFAULT_EPISODES = 3
ENV_ID           = "Ant-v5"

# ── Camera settings ───────────────────────────────────────────────────────────
CAM_DISTANCE = 6.0    # zoom level (metres)
CAM_AZIMUTH  = 135    # horizontal angle (degrees)
CAM_ELEVATION = -20   # vertical angle (degrees, negative = looking down)


def set_tracking_camera(env):
    """Point the MuJoCo free camera at the ant's root body every step."""
    mujoco_env = env.unwrapped
    renderer   = mujoco_env.mujoco_renderer

    # lookat = XYZ position of the ant's torso (first 3 obs values)
    torso_pos = mujoco_env.data.qpos[:3].copy()

    cam = renderer.viewer.cam          # mjvCamera
    cam.lookat[0] = torso_pos[0]
    cam.lookat[1] = torso_pos[1]
    cam.lookat[2] = torso_pos[2]
    cam.distance  = CAM_DISTANCE
    cam.azimuth   = CAM_AZIMUTH
    cam.elevation = CAM_ELEVATION


def run(model_path: str, fps: float, n_episodes: int):
    frame_duration = 1.0 / fps   # seconds to wait between steps

    print(f"Loading model from: {model_path}")
    model = SAC.load(model_path)

    env = gym.make(ENV_ID, render_mode="human")
    print(f"Running {n_episodes} episode(s) at {fps} FPS  "
          f"(step every {frame_duration*1000:.0f} ms)\n")

    for ep in range(n_episodes):
        obs, _ = env.reset()
        total_reward = 0.0
        steps = 0

        while True:
            t0 = time.perf_counter()

            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            steps += 1

            # ── Track the ant with the camera ─────────────────────────────────
            set_tracking_camera(env)

            # ── FPS cap: sleep for whatever time is left in the frame ─────────
            elapsed = time.perf_counter() - t0
            sleep_for = frame_duration - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)

            if terminated or truncated:
                break

        print(f"  Episode {ep + 1}: {steps} steps, total reward = {total_reward:.1f}")

    env.close()
    print("\nDone.")


def main():
    parser = argparse.ArgumentParser(description="Visualize a trained SAC Ant-v5 model.")
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        help=f"Path to saved model (without .zip). Default: {DEFAULT_MODEL}",
    )
    parser.add_argument(
        "--fps", type=float, default=DEFAULT_FPS,
        help=f"Target playback FPS. Lower = slower. Default: {DEFAULT_FPS}",
    )
    parser.add_argument(
        "--episodes", type=int, default=DEFAULT_EPISODES,
        help=f"Number of episodes to run. Default: {DEFAULT_EPISODES}",
    )
    args = parser.parse_args()
    run(model_path=args.model, fps=args.fps, n_episodes=args.episodes)


if __name__ == "__main__":
    main()
