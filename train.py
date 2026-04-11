import yaml
import argparse
import gymnasium as gym
import numpy as np
from pathlib import Path

from src.sac_agent import SACAgent
from src.logger import Logger

parser = argparse.ArgumentParser(description="Training script for SAC with Mujoco")

parser.add_argument("--config", type=str, help="YAML config file (defaults to config.yaml)")
args = parser.parse_args()

config_path = 'config.yaml'
if args.config:
    config_path = args.config

with open(config_path, 'r') as f:
    config = yaml.safe_load(f)

env = gym.make_vec(config['env'], num_envs=config['num_envs'], vectorization_mode='async')

observation_dim = env.observation_space.shape[1]
action_dim = env.action_space.shape[1]
print(f"Obs: {observation_dim}, Act: {action_dim}")

logger = Logger(f'runs/{config['model_name']}')
algo = SACAgent(observation_dim, action_dim, 
                config['hidden_size'],
                config['lr'],
                config['buffer_capacity'],
                config['gamma'],
                config['tau'],
                config['alpha'],
                config['min_alpha'],
                config['auto_entropy'],
                config['device'],
            )

if config['resume_training'] and Path(f'models/{config['model_name']}.pt').is_file():
    algo.load(f'models/{config['model_name']}.pt')

step = 0


obs, info = env.reset()
episode_rewards = np.zeros(config['num_envs'])
episode_lengths = np.zeros(config['num_envs'], dtype=int)
episode = 0

for step in range(config['train_steps']):
    actions = algo.select_action(obs)
    next_obs, rewards, terminated, truncated, info = env.step(actions)

    for i in range(config['num_envs']):
        algo.store(obs[i], actions[i], rewards[i], next_obs[i], terminated[i])

    obs = next_obs
    episode_rewards += rewards
    episode_lengths += 1

    for i in range(config['num_envs']):
        if terminated[i] or truncated[i]:
            logger.log_episode(episode_rewards[i], episode_lengths[i], episode)
            if episode % config['console_log_frequency'] == 0:
                print(f"Episode {episode} / {(100.0 * step / config['train_steps']):.1f}% | Reward: {episode_rewards[i]:.1f}")
            episode_rewards[i] = 0.0
            episode_lengths[i] = 0
            episode += 1

    if len(algo.replay_buffer) >= config['batch_size']:
        losses = algo.update(batch_size=config['batch_size'])
        logger.log_update(losses, step)


env.close()

if config['save']:
    algo.save(f'models/{config['model_name']}.pt')

