import gymnasium as gym
import time

from src.sac_agent import SACAgent

MODEL_PATH = 'todo'
GYM_ENV = 'HalfCheetah-v5'
NUM_EPISODES = 0 #5
LOG_FREQ = 100

algo = SACAgent(MODEL_PATH)
algo.eval() # turns off training

env = gym.make(GYM_ENV, render_mode="human")


for episode in range(NUM_EPISODES):
    obs, _ = env.reset()
    episode_reward = 0
    done = False

    while not done:
        action = algo.select_action(obs, deterministic=True)

        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        episode_reward += reward

        time.sleep(0.01)

    print(f"Episode {episode} | Reward: {episode_reward:.1f}")

env.close()

