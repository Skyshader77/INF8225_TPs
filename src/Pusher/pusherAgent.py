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

# ── Directories ───────────────────────────────────────────────────────────────
LOG_DIR      = "./logs"
TB_LOG_DIR   = os.path.join(LOG_DIR, "tensorboard")
EVAL_LOG_DIR = os.path.join(LOG_DIR, "eval")
PLOT_DIR     = os.path.join(LOG_DIR, "plots")
MODEL_PATH   = os.path.join(LOG_DIR, "pusher_sac_her_model")

# ── Clear TensorBoard logs before each run ────────────────────────────────────
# This ensures old runs don't pollute the live dashboard.
if os.path.exists(TB_LOG_DIR):
    shutil.rmtree(TB_LOG_DIR)
    print(f"Cleared old TensorBoard logs at {TB_LOG_DIR}")

for d in [TB_LOG_DIR, EVAL_LOG_DIR, PLOT_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Hyper-parameters ──────────────────────────────────────────────────────────
ENV_ID          = "Pusher-v5"
N_ENVS          = 4           # parallel envs for data collection
                               # NOTE: HER with SubprocVecEnv requires SB3 >= 1.6
                               # HER replays are computed per-episode in the buffer.

TOTAL_TIMESTEPS = 500_000     # total env steps across ALL workers combined
EVAL_FREQ       = 10_000      # evaluate every N *total* env steps
N_EVAL_EPISODES = 10          # more episodes → stabler eval estimate
LOG_INTERVAL    = 4

# ── SAC hyper-parameters ──────────────────────────────────────────────────────
LEARNING_RATE   = 3e-4
BUFFER_SIZE     = 10_000
LEARNING_STARTS = 1000
BATCH_SIZE      = 256
TAU             = 0.005
GAMMA           = 0.99
TRAIN_FREQ      = 1
GRADIENT_STEPS  = N_ENVS          # 1 gradient step per new transition collected

# ── HER hyper-parameters ──────────────────────────────────────────────────────
# "future" strategy: substitute goals with observations seen later in the same
# episode. Works well for sparse/dense reward tasks alike.
HER_N_SAMPLED_GOAL = 4            # how many HER transitions per real transition
HER_GOAL_STRATEGY  = "future"     # "future" | "final" | "episode" | "random"


# ─────────────────────────────────────────────────────────────────────────────
# Goal-conditioned Pusher wrapper (required by HER)
# HER expects a Dict observation space with keys:
#   "observation"  – the raw env obs
#   "achieved_goal" – what the agent actually achieved this step
#   "desired_goal"  – what the agent should achieve
# ─────────────────────────────────────────────────────────────────────────────
class PusherGoalWrapper(gym.Wrapper):
    """
    Converts Pusher-v5 into a GoalEnv-compatible environment for HER.

    Goal definition
    ---------------
    achieved_goal : object xyz (3-D)
    desired_goal  : target xyz (3-D)
    reward        : dense – negative distance (so closer ≡ higher reward),
                    exactly what compute_reward returns.

    Pusher-v5 observation layout
    ----------------------------
    [0:7]   joint qpos
    [7:14]  joint qvel
    [14:17] fingertip xyz
    [17:20] object xyz   ← achieved goal
    [20:23] target xyz   ← desired goal
    """

    OBJ_SLICE    = slice(17, 20)
    TARGET_SLICE = slice(20, 23)

    def __init__(self, env, shaping_coef: float = 2.0, gamma: float = 0.99):
        super().__init__(env)
        self._shaping_coef = shaping_coef
        self._gamma        = gamma
        self._prev_dist    = None

        raw_obs_dim = env.observation_space.shape[0]
        goal_dim    = 3  # xyz

        obs_low  = env.observation_space.low
        obs_high = env.observation_space.high
        goal_low  = np.full(goal_dim, -np.inf, dtype=np.float32)
        goal_high = np.full(goal_dim,  np.inf, dtype=np.float32)

        self.observation_space = spaces.Dict({
            "observation":   spaces.Box(obs_low,  obs_high, dtype=np.float32),
            "achieved_goal": spaces.Box(goal_low, goal_high, dtype=np.float32),
            "desired_goal":  spaces.Box(goal_low, goal_high, dtype=np.float32),
        })

    # ------------------------------------------------------------------
    def _split_obs(self, flat_obs: np.ndarray):
        achieved = flat_obs[self.OBJ_SLICE].astype(np.float32)
        desired  = flat_obs[self.TARGET_SLICE].astype(np.float32)
        return flat_obs.astype(np.float32), achieved, desired

    def _dict_obs(self, flat_obs):
        obs, achieved, desired = self._split_obs(flat_obs)
        return {"observation": obs, "achieved_goal": achieved, "desired_goal": desired}

    # ------------------------------------------------------------------
    def reset(self, **kwargs):
        flat_obs, info = self.env.reset(**kwargs)
        _, achieved, _ = self._split_obs(flat_obs)
        self._prev_dist = None          # reset shaping state
        return self._dict_obs(flat_obs), info

    def step(self, action):
        flat_obs, base_reward, terminated, truncated, info = self.env.step(action)
        obs, achieved, desired = self._split_obs(flat_obs)

        # Potential-based shaping on top of the base reward
        curr_dist = float(np.linalg.norm(achieved - desired))
        if self._prev_dist is None:
            shaping = 0.0
        else:
            shaping = self._shaping_coef * (
                self._gamma * (-curr_dist) - (-self._prev_dist)
            )
        self._prev_dist = curr_dist
        info["shaping_bonus"] = shaping

        dict_obs = {"observation": obs, "achieved_goal": achieved, "desired_goal": desired}
        return dict_obs, base_reward + shaping, terminated, truncated, info

    # ------------------------------------------------------------------
    def compute_reward(
        self,
        achieved_goal: np.ndarray,
        desired_goal:  np.ndarray,
        info:          dict,
    ) -> np.ndarray:
        """
        Called by HerReplayBuffer when relabelling goals.
        Returns dense reward: negative L2 distance (higher = closer to goal).
        Must handle batched inputs (2-D arrays).
        """
        dist = np.linalg.norm(achieved_goal - desired_goal, axis=-1)
        return -dist  # dense; no shaping applied to HER relabelled transitions


# ─────────────────────────────────────────────────────────────────────────────
# Environment factories
# ─────────────────────────────────────────────────────────────────────────────
def make_train_env(rank: int = 0, seed: int = 0):
    def _init():
        env = gym.make(ENV_ID)
        env = PusherGoalWrapper(env, shaping_coef=2.0)
        env.reset(seed=seed + rank)
        return env
    return _init


def make_eval_env(seed: int = 42):
    def _init():
        env = gym.make(ENV_ID)
        env = PusherGoalWrapper(env, shaping_coef=2.0)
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

    # ── Shared TensorBoard writer ──────────────────────────────────────────────
    writer = SummaryWriter(log_dir=TB_LOG_DIR)

    # ── Vectorized training env ────────────────────────────────────────────────
    train_env = SubprocVecEnv(
        [make_train_env(rank=i, seed=0) for i in range(N_ENVS)],
        start_method="fork",   # use "spawn" on Windows/macOS
    )
    train_env = VecMonitor(train_env)

    # ── Single eval env ────────────────────────────────────────────────────────
    eval_env = DummyVecEnv([make_eval_env(seed=42)])
    eval_env = VecMonitor(eval_env)

    # ── Callbacks ─────────────────────────────────────────────────────────────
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

    # ── Model with HER replay buffer ───────────────────────────────────────────
    # tensorboard_log=TB_LOG_DIR tells SB3's internal logger where to write;
    # tb_log_name in model.learn() sets the run subdirectory name.
    # Our manual SummaryWriter above handles custom scalar logging in callbacks.
    model = SAC(
        "MultiInputPolicy",        # required for Dict observation spaces
        train_env,
        verbose=1,
        learning_rate=LEARNING_RATE,
        buffer_size=BUFFER_SIZE,
        learning_starts=LEARNING_STARTS,
        batch_size=BATCH_SIZE,
        tau=TAU,
        gamma=GAMMA,
        train_freq=1,
        gradient_steps=GRADIENT_STEPS,
        ent_coef="auto",
        target_entropy="auto",
        # ── HER configuration ────────────────────────────────────────────────
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs=dict(
            n_sampled_goal=HER_N_SAMPLED_GOAL,
            goal_selection_strategy=HER_GOAL_STRATEGY,
        ),
        # ── TensorBoard logging (SB3 built-in graphs) ────────────────────────
        tensorboard_log=TB_LOG_DIR,   # SB3 writes train/loss, entropy, etc. here
    )

    # ── Training ──────────────────────────────────────────────────────────────
    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=[train_cb, eval_cb],
        log_interval=LOG_INTERVAL,
        progress_bar=True,
        tb_log_name="SAC_HER_Pusher",   # subdirectory under TB_LOG_DIR
        reset_num_timesteps=True,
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
    env   = PusherGoalWrapper(env, shaping_coef=2.0)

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