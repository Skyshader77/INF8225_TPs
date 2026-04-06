import yaml
import argparse
import gymnasium as gym
import time

from src.sac_agent import SACAgent

parser = argparse.ArgumentParser(description="Visualization script for SAC with Mujoco")

parser.add_argument("--config", type=str, help="YAML config file (defaults to config.yaml)")
args = parser.parse_args()

config_path = 'config.yaml'
if args.config:
    config_path = args.config

with open(config_path, 'r') as f:
    config = yaml.safe_load(f)

algo = SACAgent(config['model_name'])
algo.eval() # turns off training

env = gym.make(config['env'], render_mode="human")


for episode in range(config['visualize_episodes']):
    obs, _ = env.reset()
    episode_reward = 0
    done = False

    while not done:
        #action = algo.select_action(obs, deterministic=True)
        action = env.action_space.sample()

        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        episode_reward += reward

        time.sleep(0.01)

    print(f"Episode {episode} | Reward: {episode_reward:.1f}")

env.close()

