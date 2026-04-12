from torch.utils.tensorboard import SummaryWriter
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
import numpy as np
import os
import matplotlib.pyplot as plt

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
# Plotting
# ─────────────────────────────────────────────────────────────────────────────
def save_reward_plots(train_cb: TrainRewardCallback, eval_cb: TensorBoardEvalCallback, env_id:str, plot_dir:str):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"SAC on {env_id}", fontsize=14, fontweight="bold")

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
    out_path = os.path.join(plot_dir, "reward_curves.png")
    plt.savefig(out_path, dpi=150)
    print(f"Reward curve plot saved to {out_path}")
    plt.close()


def save_reward_plot_without_callback(train_env: DummyVecEnv, env_id: str, plot_dir: str):
    """Extract episode rewards logged by Monitor and save a smoothed curve."""
    monitor: Monitor = train_env.envs[0]
    rewards = monitor.get_episode_rewards()

    if not rewards:
        print("No episode rewards recorded – skipping plot.")
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    episodes = np.arange(1, len(rewards) + 1)
    ax.plot(episodes, rewards, alpha=0.3, color="steelblue", label="Episode reward")

    # Smoothed rolling mean (window = 5% of episodes, min 10)
    window = max(10, len(rewards) // 20)
    if len(rewards) >= window:
        kernel  = np.ones(window) / window
        smooth  = np.convolve(rewards, kernel, mode="valid")
        ax.plot(
            episodes[window - 1:], smooth,
            color="steelblue", linewidth=2,
            label=f"Rolling mean (w={window})",
        )

    ax.set_title(f"{env_id} – SAC Training Reward")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    path = os.path.join(plot_dir, "training_reward_curve.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Reward curve saved to {path}")