"""
SAC + HER training on the Pusher-v5 environment (MuJoCo) with vectorized environments.
- N_ENVS parallel environments for data collection
- HER (Hindsight Experience Replay) for goal-conditioned learning
- TensorBoard logs cleared before each run
- Live TensorBoard logging via torch.utils.tensorboard (no TensorFlow needed)
- Matplotlib reward-curve PNGs saved after training

Requirements:
    pip install stable-baselines3[extra] gymnasium[mujoco] matplotlib tensorboard

Run training:
    python train_pusher_sac.py

Monitor live in TensorBoard (separate terminal):
    tensorboard --logdir ./logs/tensorboard/

Reward-curve PNGs are also saved to ./logs/plots/ after training completes.
"""

import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless – no display needed during training
import matplotlib.pyplot as plt
import gymnasium as gym
from gymnasium import spaces
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from torch.utils.tensorboard import SummaryWriter

from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecMonitor
from stable_baselines3.her.her_replay_buffer import HerReplayBuffer
from GraphPlotting.graphPlotting import TensorBoardEvalCallback, TrainRewardCallback, save_reward_plots
from pusherRewardWrapper import PusherGoalWrapper


# ── Directories ───────────────────────────────────────────────────────────────
LOG_DIR      = "./logs"
TB_LOG_DIR   = os.path.join(LOG_DIR, "tensorboard")
EVAL_LOG_DIR = os.path.join(LOG_DIR, "eval")
PLOT_DIR     = os.path.join(LOG_DIR, "plots")
MODEL_PATH   = os.path.join(LOG_DIR, "pusher_sac_her_model")
GOAL_THRESHOLD = 0.05
SPARSE_BONUS   = 0.0


# ── Clear TensorBoard logs before each run ────────────────────────────────────
if os.path.exists(TB_LOG_DIR):
    shutil.rmtree(TB_LOG_DIR)
    print(f"Cleared old TensorBoard logs at {TB_LOG_DIR}")

for d in [TB_LOG_DIR, EVAL_LOG_DIR, PLOT_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Hyper-parameters ──────────────────────────────────────────────────────────
ENV_ID          = "Pusher-v5"
N_ENVS          = 8
TOTAL_TIMESTEPS = 800_000
EVAL_FREQ       = 10_000
N_EVAL_EPISODES = 10
LOG_INTERVAL    = 4

# ── SAC hyper-parameters ──────────────────────────────────────────────────────
LEARNING_RATE   = 3e-4
# FIX 2: Buffer raised from 10_000 to 1_000_000.
# The original 10_000 meant ~50 full overwrites over 500k steps across 4 envs,
# destroying episodes before HER could resample their goals. A buffer of 1M
# comfortably holds complete episodes throughout training.
BUFFER_SIZE     = 1_000_000
LEARNING_STARTS = 50000
BATCH_SIZE      = 256
TAU             = 0.005
GAMMA           = 0.99
TRAIN_FREQ      = 1
GRADIENT_STEPS  = N_ENVS

# ── HER hyper-parameters ──────────────────────────────────────────────────────
HER_N_SAMPLED_GOAL = 4
HER_GOAL_STRATEGY  = "future"

# ─────────────────────────────────────────────────────────────────────────────
# Environment factories
# ─────────────────────────────────────────────────────────────────────────────
def make_train_env(rank: int = 0, seed: int = 0):
    def _init():
        env = gym.make(ENV_ID)
        env = PusherGoalWrapper(env)   # FIX 1: no shaping_coef arg needed
        env.reset(seed=seed + rank)
        return env
    return _init


def make_eval_env(seed: int = 42):
    def _init():
        env = gym.make(ENV_ID)
        env = PusherGoalWrapper(env)   # FIX 1: no shaping_coef arg needed
        env = Monitor(env)
        env.reset(seed=seed)
        return env
    return _init


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print(f"Training SAC+HER on {ENV_ID} for {TOTAL_TIMESTEPS:,} timesteps "
          f"using {N_ENVS} parallel environments ...")
    print(f"TensorBoard: tensorboard --logdir {TB_LOG_DIR}\n")

    writer = SummaryWriter(log_dir=TB_LOG_DIR)

    train_env = SubprocVecEnv(
        [make_train_env(rank=i, seed=0) for i in range(N_ENVS)],
        start_method="fork",
    )
    train_env = VecMonitor(train_env)

    eval_env = DummyVecEnv([make_eval_env(seed=42)])
    eval_env = VecMonitor(eval_env)

    train_cb = TrainRewardCallback(writer=writer, verbose=0)

    eval_cb = TensorBoardEvalCallback(
        eval_env,
        writer=writer,
        best_model_save_path=LOG_DIR,
        log_path=EVAL_LOG_DIR,
        eval_freq=max(EVAL_FREQ // N_ENVS, 1),
        n_eval_episodes=N_EVAL_EPISODES,
        deterministic=True,
        render=False,
        verbose=1,
    )

    model = SAC(
        "MultiInputPolicy",
        train_env,
        verbose=1,
        learning_rate=LEARNING_RATE,
        buffer_size=BUFFER_SIZE,        # FIX 2: 1_000_000 (was 10_000)
        learning_starts=LEARNING_STARTS,
        batch_size=BATCH_SIZE,
        tau=TAU,
        gamma=GAMMA,
        train_freq=1,
        gradient_steps=GRADIENT_STEPS,
        ent_coef="auto",
        target_entropy="auto",
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs=dict(
            n_sampled_goal=HER_N_SAMPLED_GOAL,
            goal_selection_strategy=HER_GOAL_STRATEGY,
        ),
        tensorboard_log=TB_LOG_DIR,
    )

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=[train_cb, eval_cb],
        log_interval=LOG_INTERVAL,
        progress_bar=True,
        tb_log_name="SAC_HER_Pusher",
        reset_num_timesteps=True,
    )

    writer.close()
    model.save(MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}.zip")

    save_reward_plots(train_cb, eval_cb, ENV_ID, PLOT_DIR)

    run_demo(best_model_path=os.path.join(LOG_DIR, "best_model"))

    train_env.close()
    eval_env.close()


# ─────────────────────────────────────────────────────────────────────────────
# Demo
# ─────────────────────────────────────────────────────────────────────────────
def run_demo(best_model_path: str, n_episodes: int = 3):
    if not os.path.exists(best_model_path + ".zip"):
        print("Best model not found - skipping demo.")
        return

    print(f"\nRunning {n_episodes} demo episodes with best model ...")
    model = SAC.load(best_model_path)
    env   = gym.make(ENV_ID, render_mode="human")
    env   = PusherGoalWrapper(env)   # FIX 1: no shaping_coef arg needed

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