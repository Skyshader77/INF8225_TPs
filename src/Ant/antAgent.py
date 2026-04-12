"""
SAC training on the Ant-v5 environment (MuJoCo).
- Live TensorBoard logging via torch.utils.tensorboard (no TensorFlow needed)
- Matplotlib reward-curve PNGs saved after training

Requirements:
    pip install stable-baselines3[extra] gymnasium[mujoco] matplotlib tensorboard

Run training:
    python train_ant_sac.py

Monitor live in TensorBoard (separate terminal):
    tensorboard --logdir ./logs/tensorboard/

Reward-curve PNGs are also saved to ./logs/plots/ after training completes.
"""

import os
import sys
import matplotlib

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from GraphPlotting.graphPlotting import TensorBoardEvalCallback, TrainRewardCallback, save_reward_plots
matplotlib.use("Agg")  # headless – no display needed during training

import gymnasium as gym

from stable_baselines3 import SAC

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from torch.utils.tensorboard import SummaryWriter



# ── Directories ───────────────────────────────────────────────────────────────
LOG_DIR      = "./logs"
TB_LOG_DIR   = os.path.join(LOG_DIR, "tensorboard")
EVAL_LOG_DIR = os.path.join(LOG_DIR, "eval")
PLOT_DIR     = os.path.join(LOG_DIR, "plots")
MODEL_PATH   = os.path.join(LOG_DIR, "ant_sac_model")

for d in [TB_LOG_DIR, EVAL_LOG_DIR, PLOT_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Hyper-parameters ──────────────────────────────────────────────────────────
TOTAL_TIMESTEPS = 1_000_000   # increase for better performance (e.g. 1_000_000)
EVAL_FREQ       = 10_000    # evaluate every N env steps
N_EVAL_EPISODES = 5         # episodes per evaluation
LOG_INTERVAL    = 4         # how often SB3 logs to stdout (in episodes)
ENV_ID          = "Ant-v5"



# ─────────────────────────────────────────────────────────────────────────────
# Environment factories
# ─────────────────────────────────────────────────────────────────────────────
def make_train_env():
    env = gym.make(ENV_ID)  # no render_mode during training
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

    # ── Shared TensorBoard writer ──────────────────────────────────────────────
    writer = SummaryWriter(log_dir=TB_LOG_DIR)

    # ── Environments ──────────────────────────────────────────────────────────
    train_env = DummyVecEnv([make_train_env])
    eval_env  = DummyVecEnv([make_eval_env])

    # ── Callbacks ─────────────────────────────────────────────────────────────
    train_cb = TrainRewardCallback(writer=writer, verbose=0)

    eval_cb = TensorBoardEvalCallback(
        eval_env,
        writer=writer,
        best_model_save_path=LOG_DIR,
        log_path=EVAL_LOG_DIR,
        eval_freq=EVAL_FREQ,
        n_eval_episodes=N_EVAL_EPISODES,
        deterministic=True,
        render=False,
        verbose=1,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model = SAC(
        "MlpPolicy",
        train_env,
        verbose=1,
        learning_rate=3e-4,
        buffer_size=1_000_000,
        learning_starts=25_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
        ent_coef="auto",
        target_entropy="auto",
    )

    # ── Training ──────────────────────────────────────────────────────────────
    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=[train_cb, eval_cb],
        log_interval=LOG_INTERVAL,
        progress_bar=True,
    )

    writer.close()
    model.save(MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}.zip")

    # ── Post-training matplotlib plots ────────────────────────────────────────
    save_reward_plots(train_cb, eval_cb, ENV_ID, PLOT_DIR)

    # ── Visual demo with the best saved model ─────────────────────────────────
    run_demo(best_model_path=os.path.join(LOG_DIR, "best_model"))

    train_env.close()
    eval_env.close()

# ─────────────────────────────────────────────────────────────────────────────
# Demo: render a few episodes with the best model
# ─────────────────────────────────────────────────────────────────────────────
def run_demo(best_model_path: str, n_episodes: int = 3):
    if not os.path.exists(best_model_path + ".zip"):
        print("Best model not found - skipping demo.")
        return

    print(f"\nRunning {n_episodes} demo episodes with best model ...")
    model = SAC.load(best_model_path)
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