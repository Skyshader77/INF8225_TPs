import yaml
import argparse
import gymnasium as gym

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

env = gym.make(config['env'])

observation_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]
print(f"Obs: {observation_dim}, Act: {action_dim}")

logger = Logger(f'runs/{config['model_name']}')
algo = SACAgent(observation_dim, action_dim, 
                config['hidden_size'],
                config['lr'],
                config['buffer_capacity'],
                config['gamma'],
                config['tau'],
                config['alpha'],
                config['auto_entropy'],
                config['device'],
            )

step = 0

for episode in range(config['train_episodes']):
    obs, info = env.reset()
    episode_reward = 0
    episode_length = 0
    done = False

    while not done:
        action = algo.select_action(obs)

        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        algo.store(obs, action, reward, next_obs, terminated)
        if len(algo.replay_buffer) >= config['batch_size']:
            losses = algo.update(batch_size=config['batch_size'])
            logger.log_update(losses, step)
            step += 1

        obs = next_obs
        episode_reward += reward
        episode_length += 1

        if done:
            logger.log_episode(episode_reward, episode_length, episode)

    if episode % config['console_log_frequency'] == 0:
        print(f"Episode {episode} | Reward: {episode_reward:.1f}")

env.close()

if config['save']:
    algo.save(f'models/{config['model_name']}.pt')

