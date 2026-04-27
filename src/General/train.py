import os
import sys
import time
import matplotlib
matplotlib.use("Agg")

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from GraphPlotting.graphPlotting import TensorBoardEvalCallback, TrainRewardCallback, save_reward_plots

import gymnasium as gym

from stable_baselines3 import SAC

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.vec_env import VecNormalize
from torch.utils.tensorboard import SummaryWriter

import argparse
import yaml

def handle_args():
    parser = argparse.ArgumentParser(description="Training script for SAC with Mujoco")

    parser.add_argument("--config", type=str, required=True, help="YAML config file (defaults to config.yaml)")
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    return config

def setup_folders(log_dir: str):
    TB_LOG_DIR   = os.path.join(log_dir, "tensorboard")
    EVAL_LOG_DIR = os.path.join(log_dir, "eval")
    PLOT_DIR     = os.path.join(log_dir, "plots")
    MODEL_PATH   = os.path.join(log_dir, "model")

    for d in [TB_LOG_DIR, EVAL_LOG_DIR, PLOT_DIR]:
        os.makedirs(d, exist_ok=True)

    return TB_LOG_DIR, EVAL_LOG_DIR, PLOT_DIR, MODEL_PATH

# ─────────────────────────────────────────────────────────────────────────────
# Environment factories
# ─────────────────────────────────────────────────────────────────────────────
def make_train_env(env_name: str):
    def _init():
        env = gym.make(env_name)  # no render_mode during training
        env = Monitor(env)      # records episode stats (reward, length)
        return env
    return _init


def make_eval_env(env_name: str):
    def _init():
        env = gym.make(env_name)
        env = Monitor(env)
        return env
    return _init


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    config = handle_args()
    tb_dir, eval_dir, plot_dir, model_path = setup_folders(config['log_dir'])

    print(f"Training SAC on {config['env']} for {config['total_timesteps']:,} timesteps ...")
    print(f"TensorBoard: tensorboard --logdir {tb_dir}\n")

    # ── Shared TensorBoard writer ──────────────────────────────────────────────
    writer = SummaryWriter(log_dir=tb_dir)

    # ── Environments ──────────────────────────────────────────────────────────
    train_env = SubprocVecEnv(
        [make_train_env(config['env']) for _ in range (config['n_envs'])],
        start_method="forkserver",
    )
    if config['normalize']:
        train_env = VecNormalize(train_env, norm_obs=True, norm_reward=False, clip_obs=10.0)

    eval_env  = DummyVecEnv([make_eval_env(config['env'])])
    if config['normalize']:
        eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0, training=False)

    # ── Callbacks ─────────────────────────────────────────────────────────────
    train_cb = TrainRewardCallback(writer=writer, verbose=0)

    eval_cb = TensorBoardEvalCallback(
        eval_env,
        writer=writer,
        best_model_save_path=config['log_dir'],
        log_path=eval_dir,
        eval_freq=config['eval_freq'],
        n_eval_episodes=config['n_eval_episodes'],
        deterministic=True,
        render=False,
        verbose=1,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    if config['retrain']:
        print(f"Retraining from {model_path}")
        if config['normalize']:
            train_env = VecNormalize.load(os.path.join(config['log_dir'], 'vecnormalize.pkl'), train_env)
        model = SAC.load(model_path, env=train_env)
    else:
        print(f'Training from scratch')
        model = SAC(
            "MlpPolicy",
            train_env,
            verbose=1,
            learning_rate=config['lr'],
            buffer_size=1_000_000,
            learning_starts=config['learning_start'],
            batch_size=256,
            tau=0.005,
            gamma=0.99,
            train_freq=(config['n_envs'], "step"),
            gradient_steps=config['n_envs'],
            ent_coef="auto",
            target_entropy="auto",
            policy_kwargs=dict(net_arch=[config['model_dim'],config['model_dim']]),
        )

    # ── Training ──────────────────────────────────────────────────────────────
    model.learn(
        total_timesteps=config['total_timesteps'],
        callback=[train_cb, eval_cb],
        log_interval=config['log_interval'],
        progress_bar=True,
    )

    writer.close()
    model.save(model_path)
    if config['normalize']:
        train_env.save(os.path.join(config['log_dir'], 'vecnormalize.pkl'))
    print(f"\nModel saved to {model_path}.zip")

    # ── Post-training matplotlib plots ────────────────────────────────────────
    save_reward_plots(train_cb, eval_cb, config['env'], plot_dir)

    # ── Visual demo with the trained model ─────────────────────────────────
    run_demo(model_path, config['env'], config['log_dir'], config['normalize'])

    train_env.close()
    eval_env.close()

# ─────────────────────────────────────────────────────────────────────────────
# Demo: render a few episodes with the trained model
# ─────────────────────────────────────────────────────────────────────────────
def run_demo(model_path: str, env_name: str, log_dir: str, normalize: bool, n_episodes: int = 3):
    if not os.path.exists(model_path + ".zip"):
        print("Model not found - skipping demo.")
        return

    print(f"\nRunning {n_episodes} demo episodes with best model ...")
    model = SAC.load(model_path)
    env   = DummyVecEnv([lambda: gym.make(env_name, render_mode="human")])
    if normalize:
        env   = VecNormalize.load(os.path.join(log_dir, 'vecnormalize.pkl'), env)
        env.training = False
        env.norm_reward = False

    for ep in range(n_episodes):
        obs = env.reset()
        total_reward = 0.0
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, _ = env.step(action)
            total_reward += reward[0]
            if done[0]:
                break
            time.sleep(0.01)
        print(f"  Episode {ep + 1}: total reward = {total_reward:.1f}")

    env.close()


if __name__ == "__main__":
    main()
