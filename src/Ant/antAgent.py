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
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless – no display needed during training
import matplotlib.pyplot as plt
import gymnasium as gym

from torch.utils.tensorboard import SummaryWriter

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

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
# Callback: records training rewards and writes them live to TensorBoard
# ─────────────────────────────────────────────────────────────────────────────
class TrainRewardCallback(BaseCallback):
    """
    Writes per-episode training reward to TensorBoard in real time,
    and accumulates data for the post-training matplotlib plot.
    """

    def __init__(self, writer: SummaryWriter, verbose: int = 0):
        super().__init__(verbose)
        self._writer = writer
        self.episode_rewards: list[float] = []
        self.episode_timesteps: list[int] = []
        self._recent: list[float] = []   # for rolling mean

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                ep_rew = float(info["episode"]["r"])
                ts     = self.num_timesteps

                self.episode_rewards.append(ep_rew)
                self.episode_timesteps.append(ts)
                self._recent.append(ep_rew)

                self._writer.add_scalar("reward/train_episode", ep_rew, ts)

                if len(self._recent) >= 10:
                    self._writer.add_scalar(
                        "reward/train_rolling_mean_10ep",
                        np.mean(self._recent[-10:]),
                        ts,
                    )
                self._writer.flush()
        return True


# ─────────────────────────────────────────────────────────────────────────────
# EvalCallback subclass: records eval results and writes them to TensorBoard
# ─────────────────────────────────────────────────────────────────────────────
class TensorBoardEvalCallback(EvalCallback):
    """
    Extends EvalCallback to write eval mean/std reward to TensorBoard
    after each evaluation checkpoint.
    """

    def __init__(self, *args, writer: SummaryWriter, **kwargs):
        super().__init__(*args, **kwargs)
        self._writer = writer
        self.eval_timesteps: list[int]      = []
        self.eval_mean_rewards: list[float] = []
        self.eval_std_rewards: list[float]  = []

    def _on_step(self) -> bool:
        result = super()._on_step()
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            if self.evaluations_results:
                ep_rewards = self.evaluations_results[-1]
                mean_rew   = float(np.mean(ep_rewards))
                std_rew    = float(np.std(ep_rewards))
                ts         = self.num_timesteps

                self.eval_timesteps.append(ts)
                self.eval_mean_rewards.append(mean_rew)
                self.eval_std_rewards.append(std_rew)

                self._writer.add_scalar("reward/eval_mean", mean_rew, ts)
                self._writer.add_scalar("reward/eval_std",  std_rew,  ts)
                self._writer.flush()
        return result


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
    save_reward_plots(train_cb, eval_cb)

    # ── Visual demo with the best saved model ─────────────────────────────────
    run_demo(best_model_path=os.path.join(LOG_DIR, "best_model"))

    train_env.close()
    eval_env.close()


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────
def save_reward_plots(train_cb: TrainRewardCallback, eval_cb: TensorBoardEvalCallback):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"SAC on {ENV_ID}", fontsize=14, fontweight="bold")

    # ── Left: training reward per episode ─────────────────────────────────────
    ax = axes[0]
    rewards = train_cb.episode_rewards
    if rewards:
        episodes = np.arange(1, len(rewards) + 1)
        ax.plot(episodes, rewards, alpha=0.3, color="steelblue", label="episode reward")

        window = min(20, len(rewards))
        if window > 1:
            rolling = np.convolve(rewards, np.ones(window) / window, mode="valid")
            ax.plot(
                np.arange(window, len(rewards) + 1),
                rolling,
                color="navy",
                linewidth=2,
                label=f"rolling mean ({window} ep)",
            )
        ax.set_title("Training Reward")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Total Reward")
        ax.legend()
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No training data", ha="center", va="center",
                transform=ax.transAxes)

    # ── Right: evaluation reward at each checkpoint ───────────────────────────
    ax = axes[1]
    if eval_cb.eval_timesteps:
        ts    = np.array(eval_cb.eval_timesteps)
        means = np.array(eval_cb.eval_mean_rewards)
        stds  = np.array(eval_cb.eval_std_rewards)

        ax.plot(ts, means, color="darkorange", linewidth=2, label="eval mean reward")
        ax.fill_between(ts, means - stds, means + stds, alpha=0.2, color="darkorange",
                        label="+/- 1 std")
        ax.set_title("Evaluation Reward")
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Mean Reward +/- Std")
        ax.legend()
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No eval data", ha="center", va="center",
                transform=ax.transAxes)

    plt.tight_layout()
    out_path = os.path.join(PLOT_DIR, "reward_curves.png")
    plt.savefig(out_path, dpi=150)
    print(f"Reward curve plot saved to {out_path}")
    plt.close()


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