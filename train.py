import yaml
import argparse
import gymnasium as gym
import numpy as np

from src.sac_agent import SACAgent

parser = argparse.ArgumentParser(description="Training script for SAC with Mujoco")

parser.add_argument("--config", type=str, help="YAML config file (defaults to config.yaml)")
args = parser.parse_args()

config_path = 'config.yaml'
if args.config:
    config_path = args.config

with open(config_path, 'r') as f:
    config = yaml.safe_load(f)

env = gym.make(config['env'])

algo = SACAgent()

observation_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]
print(f"Obs: {observation_dim}, Act: {action_dim}")

for episode in range(config['train_episodes']):
    obs, info = env.reset()
    episode_reward = 0
    done = False

    while not done:
        action = algo.select_action(obs)

        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        algo.store(obs, action, reward, next_obs, done)
        algo.update()

        obs = next_obs
        episode_reward += reward

    if episode % config['log_frequency'] == 0:
        print(f"Episode {episode} | Reward: {episode_reward:.1f}")

env.close()

if config['save']:
    algo.save(config['model_name'])

