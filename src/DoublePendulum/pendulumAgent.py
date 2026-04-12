"""
SAC training on the InvertedDoublePendulum-v5 environment (MuJoCo).
- Live TensorBoard logging via SB3's built-in tensorboard_log parameter
- Matplotlib reward-curve PNGs saved after training

Requirements:
    pip install stable-baselines3[extra] gymnasium[mujoco] matplotlib tensorboard

Run training:
    python train_pendulum_sac.py

Monitor live in TensorBoard (separate terminal):
    tensorboard --logdir ./logs/tensorboard/
"""

import os
import matplotlib
import sys

matplotlib.use("Agg")  # headless – no display needed during training

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.evaluation import evaluate_policy

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from GraphPlotting.graphPlotting import save_reward_plot_without_callback

# ── Directories ───────────────────────────────────────────────────────────────
LOG_DIR      = "./logs"
TB_LOG_DIR   = os.path.join(LOG_DIR, "tensorboard")
EVAL_LOG_DIR = os.path.join(LOG_DIR, "eval")
PLOT_DIR     = os.path.join(LOG_DIR, "plots")
MODEL_PATH   = os.path.join(LOG_DIR, "inverted_double_pendulum_sac_model")

for d in [TB_LOG_DIR, EVAL_LOG_DIR, PLOT_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Hyper-parameters ──────────────────────────────────────────────────────────
TOTAL_TIMESTEPS = 500_000     # InvertedDoublePendulum converges faster than Ant
EVAL_FREQ       = 10_000      # evaluate every N env steps
N_EVAL_EPISODES = 5           # episodes per evaluation
LOG_INTERVAL    = 4           # how often SB3 logs to stdout (in episodes)
ENV_ID          = "InvertedDoublePendulum-v5"


# ─────────────────────────────────────────────────────────────────────────────
# Environment factories
# ─────────────────────────────────────────────────────────────────────────────
def make_train_env():
    env = gym.make(ENV_ID)
    env = Monitor(env)      # records episode stats (reward, length)
    return env


def make_eval_env():
    env = gym.make(ENV_ID)
    env = Monitor(env)
    return env


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print(f"Training SAC on {ENV_ID} for {TOTAL_TIMESTEPS:,} timesteps ...")
    print(f"TensorBoard: tensorboard --logdir {TB_LOG_DIR}\n")

    # ── Environments ──────────────────────────────────────────────────────────
    train_env = DummyVecEnv([make_train_env])
    eval_env  = DummyVecEnv([make_eval_env])

    # ── Model ─────────────────────────────────────────────────────────────────
    # tensorboard_log points SB3 to write TensorBoard events automatically;
    # no custom writer or callbacks needed for basic logging.
    model = SAC(
        "MlpPolicy",
        train_env,
        verbose=1,
        learning_rate=3e-4,
        buffer_size=200_000,      # smaller buffer is fine for this simpler env
        learning_starts=10_000,   # shorter warm-up than Ant
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
        ent_coef="auto",
        target_entropy="auto",
        tensorboard_log=TB_LOG_DIR,   # ← SB3 handles all TB logging here
    )

    # ── Training (no callbacks required for TB logging) ───────────────────────
    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        log_interval=LOG_INTERVAL,
        progress_bar=True,
        tb_log_name="SAC_InvertedDoublePendulum",  # subfolder name inside TB_LOG_DIR
    )

    model.save(MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}.zip")

    # ── Post-training matplotlib plot ─────────────────────────────────────────
    save_reward_plot_without_callback(train_env, ENV_ID, PLOT_DIR)

    # ── Final evaluation ──────────────────────────────────────────────────────
    print("\nEvaluating final model ...")
    mean_reward, std_reward = evaluate_policy(
        model, eval_env,
        n_eval_episodes=N_EVAL_EPISODES,
        deterministic=True,
    )
    print(f"Mean reward: {mean_reward:.2f} ± {std_reward:.2f}")

    train_env.close()
    eval_env.close()

    # ── Visual demo ───────────────────────────────────────────────────────────
    run_demo(model_path=MODEL_PATH)


# ─────────────────────────────────────────────────────────────────────────────
# Demo: render a few episodes with the trained model
# ─────────────────────────────────────────────────────────────────────────────
def run_demo(model_path: str, n_episodes: int = 3):
    if not os.path.exists(model_path + ".zip"):
        print("Model not found – skipping demo.")
        return

    print(f"\nRunning {n_episodes} demo episodes ...")
    model = SAC.load(model_path)
    env   = gym.make(ENV_ID, render_mode="human")

    for ep in range(n_episodes):
        obs, _ = env.reset()
        total_reward = 0.0
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            if terminated or truncated:
                break
        print(f"  Episode {ep + 1}: total reward = {total_reward:.1f}")

    env.close()


if __name__ == "__main__":
    main()