import gymnasium as gym
import numpy as np

from src.sac_agent import SACAgent

GYM_ENV = 'HalfCheetah-v5'
NUM_EPISODES = 0 #10_000
LOG_FREQ = 100
SAVE = False
MODEL_PATH = 'todo'

env = gym.make(GYM_ENV)

algo = SACAgent()

observation_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]
print(f"Obs: {observation_dim}, Act: {action_dim}")

for episode in range(NUM_EPISODES):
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

    if episode % LOG_FREQ == 0:
        print(f"Episode {episode} | Reward: {episode_reward:.1f}")

env.close()

if SAVE:
    algo.save(MODEL_PATH)

